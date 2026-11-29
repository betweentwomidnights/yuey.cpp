// Row-blocked AR attention against the dense graphs it replaces.
//
// 1. AttentionChunks on random q/k/v with a left-padded prefix, against
//    dense_attention with the trainer's dense mask: forward output and the
//    gradients of q, k and v, for several block sizes, on every backend
//    device (or the one named in argv[1]).
// 2. With YUE2_AR_TEST_MODEL set to a YuE2 GGUF, the whole ArTrainer on a
//    small shorter-than-capacity example, dense against blocked: teacher
//    distribution, loss terms and every adapter gradient, then two updates.
#include "attention_chunks.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "yue2/ar_training.h"
#include "yue2/generation.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {
using V = std::vector<float>;
constexpr int D = 16, HEADS = 4, KV = 2;
constexpr uint32_t N = 37, PAD = 5;

double relative(const V &a, const V &b) {
    assert(a.size() == b.size());
    double diff = 0, norm = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        assert(std::isfinite(a[i]) && std::isfinite(b[i]));
        diff += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
        norm += double(a[i]) * a[i];
    }
    return std::sqrt(diff / std::max(norm, 1e-30));
}
V get(ggml_tensor *t) {
    V v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
    return v;
}
void put(ggml_tensor *t, const V &v) {
    assert(ggml_nelements(t) == int64_t(v.size()));
    ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
}

// As the trainer: every matrix product accumulates in F32.
void f32_products(ggml_cgraph *graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i)
        if (ggml_graph_node(graph, i)->op == GGML_OP_MUL_MAT)
            ggml_mul_mat_set_prec(ggml_graph_node(graph, i), GGML_PREC_F32);
}

// The first node `backend` can't run, or null. CI's macOS runner is a
// paravirtual Metal device without simdgroup matrix products, which can't
// run these F32 products; the trainer runs on Windows and Linux only.
const ggml_tensor *unsupported(ggml_backend_t backend, ggml_cgraph *graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto *node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_NONE && !ggml_backend_supports_op(backend, node))
            return node;
    }
    return nullptr;
}

void report_skip(ggml_backend_t backend, const ggml_tensor *node) {
    std::printf("  skipped on %s: it can't run %s\n", ggml_backend_name(backend), ggml_op_desc(node));
}

struct Data {
    V q, k, v, g;
};
Data random_inputs() {
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0, 1);
    Data d;
    for (auto *values : {&d.q, &d.k, &d.v}) {
        values->resize(size_t(D) * (values == &d.q ? HEADS : KV) * N);
        for (auto &x : *values)
            x = normal(rng) * 2;
    }
    d.g.resize(size_t(D) * HEADS * N);
    for (auto &x : d.g)
        x = normal(rng);
    return d;
}

struct Result {
    V out, dq, dk, dv;
};

std::optional<Result> dense(ggml_backend_t backend, const Data &d) {
    auto *ctx = ggml_init({64 * 1024 * 1024, nullptr, true});
    assert(ctx);
    auto leaf = [&](int64_t a, int64_t b, int64_t c, bool param) {
        auto *t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a, b, c);
        ggml_set_input(t);
        if (param)
            ggml_set_param(t);
        return t;
    };
    auto *q = leaf(D, HEADS, N, true), *k = leaf(D, KV, N, true), *v = leaf(D, KV, N, true);
    auto *mask = leaf(N, N, 1, false), *g = leaf(D * HEADS, N, 1, false);
    auto *out = yue2::detail::dense_attention(ctx, q, k, v, ggml_reshape_2d(ctx, mask, N, N));
    ggml_set_output(out);
    auto *loss = ggml_sum(ctx, ggml_mul(ctx, out, ggml_reshape_2d(ctx, g, D * HEADS, N)));
    ggml_set_loss(loss);
    auto *graph = ggml_new_graph_custom(ctx, 1024, true);
    ggml_build_forward_expand(graph, loss);
    ggml_build_backward_expand(ctx, graph, nullptr);
    // Gradients through permute are strided views: read contiguous copies.
    ggml_tensor *grads[3], *params[3] = {q, k, v};
    for (int i = 0; i < 3; ++i) {
        grads[i] = ggml_cont(ctx, ggml_graph_get_grad(graph, params[i]));
        ggml_set_output(grads[i]);
        ggml_build_forward_expand(graph, grads[i]);
    }
    f32_products(graph);
    if (const auto *node = unsupported(backend, graph)) {
        report_skip(backend, node);
        ggml_free(ctx);
        return std::nullopt;
    }
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    auto *alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(ggml_gallocr_alloc_graph(alloc, graph));
    put(q, d.q);
    put(k, d.k);
    put(v, d.v);
    put(g, d.g);
    V m(size_t(N) * N, 0);
    for (uint32_t i = 0; i < N; ++i)
        for (uint32_t j = 0; j < N; ++j)
            if (j > i || (i >= PAD && j < PAD))
                m[size_t(i) * N + j] = -std::numeric_limits<float>::infinity();
    put(mask, m);
    ggml_graph_reset(graph);
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    Result r{get(out), get(grads[0]), get(grads[1]), get(grads[2])};
    ggml_gallocr_free(alloc);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return r;
}

std::optional<Result> chunked(ggml_backend_t backend, const Data &d, uint32_t rows) {
    auto *ctx = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
    assert(ctx);
    auto leaf = [&](int64_t a, int64_t b, int64_t c) {
        auto *t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a, b, c);
        ggml_set_input(t);
        return t;
    };
    yue2::detail::AttentionChunks::Tensors t{};
    t.q = leaf(D, HEADS, N);
    t.k = leaf(D, KV, N);
    t.v = leaf(D, KV, N);
    t.out = leaf(D * HEADS, N, 1);
    t.dout = leaf(D * HEADS, N, 1);
    t.dq = leaf(D, HEADS, N);
    t.dk = leaf(D, KV, N);
    t.dv = leaf(D, KV, N);
    t.key_penalty = leaf(N, 1, 1);
    t.row_real = leaf(N, 1, 1);
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    put(t.q, d.q);
    put(t.k, d.k);
    put(t.v, d.v);
    put(t.dout, d.g);
    V penalty, real;
    yue2::detail::attention_padding(N, PAD, penalty, real);
    put(t.key_penalty, penalty);
    put(t.row_real, real);
    // Stale gradients must not leak into the result.
    for (auto *g : {t.dq, t.dk, t.dv})
        put(g, V(ggml_nelements(g), 1e3F));
    std::optional<Result> r;
    {
        yue2::detail::AttentionChunks attention(t, rows);
        assert(attention.size() == (N + rows - 1) / rows);
        const ggml_tensor *missing = nullptr;
        for (auto *g : attention.graphs()) {
            f32_products(g);
            missing = missing ? missing : unsupported(backend, g);
        }
        if (missing) {
            report_skip(backend, missing);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            return std::nullopt;
        }
        // One shared workspace, as the trainer uses it.
        auto *alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        for (auto *g : attention.graphs())
            assert(ggml_gallocr_reserve(alloc, g));
        std::map<ggml_cgraph *, bool> placed;
        auto run = [&](ggml_cgraph *g, bool backward) {
            if (!placed[g]) {
                assert(ggml_gallocr_reserve(alloc, g));
                placed[g] = true;
            }
            assert(ggml_gallocr_alloc_graph(alloc, g));
            if (backward)
                ggml_graph_reset(g);
            assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        };
        // Twice, as every layer reuses the graphs.
        for (int pass = 0; pass < 2; ++pass) {
            attention.forward(run);
            attention.backward(run);
        }
        r = Result{get(t.out), get(t.dq), get(t.dk), get(t.dv)};
        ggml_gallocr_free(alloc);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return r;
}

// Errors against the dense graph on the CPU, which accumulates in F32. A GPU
// backend's own dense graph deviates from it by its rounding (Vulkan's F32
// products are not exact F32); the blocks may deviate by little more.
void attention_blocks(ggml_backend_t backend, const Data &data, const Result &cpu) {
    auto errors = [&](const Result &r) {
        return std::vector<double>{relative(cpu.out, r.out), relative(cpu.dq, r.dq),
                                   relative(cpu.dk, r.dk), relative(cpu.dv, r.dv)};
    };
    const auto reference = dense(backend, data);
    if (!reference)
        return;
    const auto own = errors(*reference);
    std::printf("  dense    : out %.2e dq %.2e dk %.2e dv %.2e\n", own[0], own[1], own[2], own[3]);
    for (uint32_t rows : {1U, 8U, 16U, N}) {
        const auto blocks = chunked(backend, data, rows);
        if (!blocks)
            return;
        const auto e = errors(*blocks);
        std::printf("  rows %4u: out %.2e dq %.2e dk %.2e dv %.2e\n", rows, e[0], e[1], e[2], e[3]);
        for (size_t i = 0; i < e.size(); ++i)
            assert(e[i] < 1e-5 + 2 * own[i]);
    }
}

// ---- Trainer level (needs a model) ----
struct Run {
    yue2::ArTrainingResult before, after1, after2;
    V teacher;
    float teacher_entropy = 0;
    std::map<std::string, V> gradients;
};

Run train(const std::string &model, bool dense, const std::filesystem::path &dir, uint32_t frames,
          uint32_t attention_rows = 24) {
    constexpr uint32_t prefix_capacity = 40;
    yue2::ArTrainingOptions options;
    options.rank = 4;
    options.dora = true;
    options.kl_weight = 0.2F;
    options.learning_rate = 1e-3F;
    options.run_identity = "ar-attention-test";
    options.dense_attention = dense;
    options.attention_rows = attention_rows;
    options.logit_rows = 24;
    options.layer_rows = 48;
    if (const char *device = std::getenv("YUE2_AR_TEST_DEVICE"))
        options.device = device;
    yue2::ArTrainer trainer(model, prefix_capacity, frames, false, options);
    std::mt19937 rng(7);
    yue2::ArTrainingSample sample;
    // Shorter than both capacities: left-padded prefix, padded frames.
    for (int i = 0; i < 30; ++i)
        sample.prefix.push_back(int32_t(rng() % 30000) + 100);
    sample.prefix.push_back(yue2::kMusicStartToken);
    for (int i = 0; i < 70; ++i)
        sample.codes.push_back(int32_t(rng() % yue2::kCodecSize));
    Run run;
    trainer.prepare_teacher(sample);
    run.teacher = sample.teacher_probabilities;
    run.teacher_entropy = sample.teacher_entropy;
    // Gradients at B = 0 (A factors have none yet; B and magnitude gradients
    // depend on the whole backward pass), then two updates.
    run.before = trainer.step(sample, false);
    const auto path = dir / ((dense ? "ar-attention-dense-" : "ar-attention-blocked-") +
                             std::to_string(frames) + "-" + std::to_string(attention_rows) + ".gguf");
    std::filesystem::remove(path);
    trainer.save_diagnostics(path.string());
    run.after1 = trainer.step(sample, true);
    run.after2 = trainer.step(sample, true);
    ggml_context *data = nullptr;
    auto *file = gguf_init_from_file(path.string().c_str(), {false, &data});
    assert(file && data);
    for (int64_t i = 0; i < gguf_get_n_tensors(file); ++i) {
        const std::string name = gguf_get_tensor_name(file, i);
        auto *t = ggml_get_tensor(data, name.c_str());
        const auto *values = static_cast<const float *>(t->data);
        if (name.size() > 5 && name.compare(name.size() - 5, 5, ".grad") == 0 || name == "logits")
            run.gradients[name] = V(values, values + ggml_nelements(t));
    }
    gguf_free(file);
    ggml_free(data);
    std::filesystem::remove(path);
    return run;
}

void compare(const Run &a, const Run &b, const char *what, bool same_shape) {
    const bool report = std::getenv("YUE2_AR_TEST_REPORT") != nullptr;
    std::printf(" %s\n", what);
    auto scalar = [&](const char *name, double x, double y, double tolerance, double absolute = 0) {
        std::printf("  %-22s %.8g / %.8g (rel %.2e)\n", name, x, y,
                    std::abs(x - y) / std::max(std::abs(x), 1e-12));
        assert(report || std::abs(x - y) <= absolute + tolerance * std::abs(x));
    };
    if (same_shape) {
        std::printf("  teacher rows rel %.2e\n", relative(a.teacher, b.teacher));
        assert(report || relative(a.teacher, b.teacher) < 1e-4);
    }
    if (same_shape)
        scalar("teacher entropy", a.teacher_entropy, b.teacher_entropy, 1e-4);
    for (auto pair : {std::make_pair("step 0, no update", &Run::before), std::make_pair("step 1", &Run::after1),
                      std::make_pair("step 2", &Run::after2)}) {
        const auto &x = a.*pair.second, &y = b.*pair.second;
        std::printf("  %s\n", pair.first);
        scalar("loss", x.loss, y.loss, 1e-4);
        scalar("cross entropy", x.cross_entropy, y.cross_entropy, 1e-4);
        scalar("teacher kl", x.teacher_kl, y.teacher_kl, 1e-2, 1e-5);
        // After an update AdamW (about sign(g) * lr per element at first)
        // turns rounding in small gradients into different steps: looser.
        const bool updated = pair.second == &Run::after2;
        scalar("gradient norm", x.gradient_norm, y.gradient_norm, updated && !same_shape ? 5e-2 : 1e-3);
    }
    double worst = 0;
    std::string worst_name;
    size_t count = 0;
    double difference = 0, total = 0;
    for (const auto &entry : a.gradients) {
        if (entry.first == "logits" && !same_shape)
            continue;
        const auto e = relative(entry.second, b.gradients.at(entry.first));
        ++count;
        for (size_t i = 0; entry.first != "logits" && i < entry.second.size(); ++i) {
            const double d = double(entry.second[i]) - b.gradients.at(entry.first)[i];
            difference += d * d;
            total += double(entry.second[i]) * entry.second[i];
        }
        if (report && e > 1e-3)
            std::printf("    %-48s rel %.2e\n", entry.first.c_str(), e);
        if (e > worst) {
            worst = e;
            worst_name = entry.first;
        }
    }
    const double global = std::sqrt(difference / std::max(total, 1e-30));
    std::printf("  %zu tensors: all gradients together rel %.2e, worst tensor %.2e (%s)\n", count,
                global, worst, worst_name.c_str());
    // The CPU agrees to a few 1e-6 either way; CUDA to a few 1e-5 (cuBLAS
    // picks other kernels for other widths). Vulkan products round by
    // about 1e-3 and differently for different matrix widths, so the padded
    // and exact-length runs (different widths) get the looser bound.
    assert(count > 100 && (report || (global < (same_shape ? 3e-4 : 5e-3) && worst < 2e-2)));
}

void trainer_equivalence(const std::string &model) {
    const auto dir = std::filesystem::temp_directory_path();
    // The example has 70 frames: 90 pads it, as a whole-song batch would.
    const auto dense = train(model, true, dir, 90);
    const auto blocked = train(model, false, dir, 90);
    compare(dense, blocked, "dense against blocked (90 frames, 20 padding)", true);
    // Automatic rows: one attention block, so the dense layer graphs with
    // blocked logits and the shared workspace.
    compare(dense, train(model, false, dir, 90, 0), "dense against blocked logits only", true);
    const auto exact = train(model, false, dir, 70);
    // The teacher distribution has different row counts; its entropy is
    // averaged over all rows, so only the trained quantities are compared.
    compare(exact, blocked, "70 frames exactly against 70 padded to 90", false);
}
} // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // Compare true F32 products: CUDA uses TF32 unless told not to.
#ifdef _WIN32
    _putenv_s("GGML_CUDA_TF32", "0");
#else
    setenv("GGML_CUDA_TF32", "0", 1);
#endif
    ggml_backend_load_all();
    std::vector<std::string> names;
    if (argc > 1) {
        names.push_back(argv[1]);
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto *dev = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_GPU ||
                type == GGML_BACKEND_DEVICE_TYPE_IGPU)
                names.push_back(ggml_backend_dev_name(dev));
        }
    }
    const auto data = random_inputs();
    Result cpu;
    {
        auto *backend = ggml_backend_init_by_name("CPU", nullptr);
        assert(backend);
        const auto reference = dense(backend, data);
        assert(reference);
        cpu = *reference;
        ggml_backend_free(backend);
    }
    for (const auto &name : names) {
        auto *backend = ggml_backend_init_by_name(name.c_str(), nullptr);
        assert(backend);
        std::printf("attention blocks on %s\n", name.c_str());
        attention_blocks(backend, data, cpu);
        ggml_backend_free(backend);
    }
    if (const char *model = std::getenv("YUE2_AR_TEST_MODEL")) {
        std::printf("trainer, dense against blocked: %s\n", model);
        trainer_equivalence(model);
    } else {
        std::printf("trainer comparison skipped: set YUE2_AR_TEST_MODEL to a YuE2 GGUF\n");
    }
    std::printf("ok\n");
    return 0;
}
