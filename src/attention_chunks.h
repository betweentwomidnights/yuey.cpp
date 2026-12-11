#pragma once
// Causal self-attention for the AR trainer, dense or split by query rows.
//
// Dense attention holds [n, n, heads] F32 scores, their softmax and both
// gradients at once, which is what made whole-song AR examples need tens of
// GiB. AttentionChunks runs the same arithmetic one block of query rows at a
// time: rows [first, first + rows) attend to keys [0, first + rows), and the
// backward pass recomputes each block and accumulates dK/dV. Peak memory is
// then O(rows * n) instead of O(n^2). GGML has no GPU flash-attention
// backward, so this uses only ops CUDA and Vulkan both differentiate.
#include "ggml-backend.h"
#include "ggml.h"
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace yue2::detail {

// Additive penalty at padding keys. Finite, so a padding row that multiplies
// it by zero stays finite; exp() of it underflows to exactly 0 like -inf.
constexpr float kAttentionPenalty = -1e30F;

// q [D, heads, n] after RoPE; k, v [D, kv_heads, n]; mask [n, n] additive.
// Returns [D * heads, n]. This is the trainer's original dense graph.
inline ggml_tensor *dense_attention(ggml_context *ctx, ggml_tensor *q, ggml_tensor *k,
                                    ggml_tensor *v, ggml_tensor *mask) {
    const auto d = q->ne[0], heads = q->ne[1], n = q->ne[2];
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
    auto *scores =
        ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), mask, 1 / std::sqrt(float(d)), 0);
    auto *attended = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), scores);
    return ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, attended, 0, 2, 1, 3)),
                           d * heads, n);
}

// Query rows [first, first + rows): q [D, heads, rows], k and v
// [D, kv_heads, first + rows]. key_penalty [first + rows, 1] holds
// kAttentionPenalty at masked padding keys, row_real [1, rows] 1 at rows that
// mask them (0 at padding rows). A shifted upper triangle masks future keys.
inline ggml_tensor *attention_rows(ggml_context *ctx, ggml_tensor *q, ggml_tensor *k,
                                   ggml_tensor *v, ggml_tensor *key_penalty,
                                   ggml_tensor *row_real, int64_t first) {
    const auto d = q->ne[0], heads = q->ne[1], rows = q->ne[2], keys = k->ne[2];
    if (keys != first + rows || v->ne[2] != keys || key_penalty->ne[0] != keys ||
        row_real->ne[1] != rows)
        throw std::invalid_argument("attention row block shape mismatch");
    auto *padding = ggml_mul(ctx, ggml_repeat_4d(ctx, key_penalty, keys, rows, 1, 1), row_real);
    auto *future = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rows, rows);
    future = ggml_tri(ctx, ggml_fill_inplace(ctx, future, -INFINITY), GGML_TRI_TYPE_UPPER);
    // Columns before this block are visible to all its query rows.
    if (first > 0) {
        future = ggml_pad_ext(ctx, future, int(first), 0, 0, 0, 0, 0, 0, 0);
    }
    auto *mask = ggml_add(ctx, padding, future);
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
    auto *scores =
        ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), mask, 1 / std::sqrt(float(d)), 0);
    auto *attended = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), scores);
    return ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, attended, 0, 2, 1, 3)),
                           d * heads, rows);
}

// Rows per block when total rows are split into blocks of at most rows: the
// same number of blocks, evened out so the last is not a small remainder.
// (A product of 16 or fewer columns takes ggml-cuda's TF32 kernel even when
// F32 is asked for; even blocks of more rows stay in F32 like dense ones.)
inline uint32_t balanced_rows(uint32_t total, uint32_t rows) {
    if (total < 1 || rows < 1)
        throw std::invalid_argument("empty row blocks");
    rows = std::min(rows, total);
    const auto blocks = (total + rows - 1) / rows;
    return (total + blocks - 1) / blocks;
}

// The host-side inputs for a left-padded sequence of n positions whose first
// pad positions are padding: real rows ignore padding keys.
inline void attention_padding(uint32_t n, uint32_t pad, std::vector<float> &key_penalty,
                              std::vector<float> &row_real) {
    key_penalty.assign(n, 0);
    row_real.assign(n, 1);
    for (uint32_t i = 0; i < pad && i < n; ++i) {
        key_penalty[i] = kAttentionPenalty;
        row_real[i] = 0;
    }
}

// A leaf tensor over part of an allocated one, so a graph can take it as a
// parameter and get a gradient of just that part (a view's gradient would be
// accumulated into a zeroed copy of the whole tensor).
inline ggml_tensor *alias(ggml_context *ctx, ggml_tensor *base, int64_t ne0, int64_t ne1,
                          int64_t ne2, size_t offset) {
    auto *t = ggml_new_tensor_3d(ctx, base->type, ne0, ne1, ne2);
    if (!base->buffer || offset + ggml_nbytes(t) > ggml_nbytes(base) ||
        ggml_backend_tensor_alloc(base->buffer, t, static_cast<char *>(base->data) + offset) !=
            GGML_STATUS_SUCCESS)
        throw std::runtime_error("cannot alias attention tensor");
    ggml_set_input(t);
    return t;
}

// Graphs for every query block of one attention. They hold no weights, so
// every layer reuses them on the same buffers.
//   q [D, heads, n], k, v [D, kv_heads, n]: inputs, written by the caller.
//   out [D * heads, n]: forward() writes the attention output here.
//   dout [D * heads, n]: the loss gradient of out, written by the caller.
//   dq, dk, dv: backward() writes the gradients of q, k and v.
//   key_penalty [n], row_real [n]: from attention_padding().
// All must be allocated contiguous F32 tensors.
class AttentionChunks {
  public:
    struct Tensors {
        ggml_tensor *q, *k, *v, *out, *dout, *dq, *dk, *dv, *key_penalty, *row_real;
    };
    AttentionChunks(const Tensors &t, uint32_t rows, size_t graph_size = 512)
        : t_(t), aliases_(nullptr, ggml_free) {
        const auto n = t.q->ne[2];
        if (rows < 1 || t.k->ne[2] != n || t.v->ne[2] != n || t.out->ne[1] != n)
            throw std::invalid_argument("attention chunk shape mismatch");
        rows = balanced_rows(uint32_t(n), rows);
        const auto blocks = (n + rows - 1) / rows;
        aliases_.reset(ggml_init({size_t(3 * blocks + 1) * ggml_tensor_overhead(), nullptr, true}));
        if (!aliases_)
            throw std::runtime_error("attention alias context allocation failed");
        for (int64_t first = 0; first < n; first += rows) {
            const auto count = std::min<int64_t>(rows, n - first);
            build(first, count, graph_size);
        }
    }
    AttentionChunks(const AttentionChunks &) = delete;
    AttentionChunks &operator=(const AttentionChunks &) = delete;
    size_t size() const { return blocks_.size(); }
    std::vector<ggml_cgraph *> graphs() const {
        std::vector<ggml_cgraph *> result;
        for (const auto &b : blocks_) {
            result.push_back(b.forward);
            result.push_back(b.backward);
        }
        return result;
    }
    // run(graph, backward) allocates and computes one graph.
    template <class Run> void forward(Run &&run) const {
        for (const auto &b : blocks_)
            run(b.forward, false);
    }
    // The last block attends to every key, so it writes dK/dV whole and runs
    // first; the others add their part.
    template <class Run> void backward(Run &&run) const {
        for (auto b = blocks_.rbegin(); b != blocks_.rend(); ++b)
            run(b->backward, true);
    }

  private:
    struct Block {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> forward_ctx{nullptr, ggml_free};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> backward_ctx{nullptr, ggml_free};
        ggml_cgraph *forward = nullptr, *backward = nullptr;
    };
    static std::unique_ptr<ggml_context, decltype(&ggml_free)> graph_context(size_t size,
                                                                             bool grads) {
        const auto bytes = size * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(size, grads);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({bytes, nullptr, true}),
                                                                ggml_free);
        if (!ctx)
            throw std::runtime_error("attention graph context allocation failed");
        return ctx;
    }
    // Positions [first, first + count) of a [.., .., n] or [.., n] tensor (contiguous).
    static ggml_tensor *rows_of(ggml_context *ctx, ggml_tensor *t, int64_t first, int64_t count,
                                bool three = true) {
        if (three)
            return ggml_view_3d(ctx, t, t->ne[0], t->ne[1], count, t->nb[1], t->nb[2],
                                first * t->nb[2]);
        return ggml_view_2d(ctx, t, t->ne[0], count, t->nb[1], first * t->nb[1]);
    }
    void build(int64_t first, int64_t rows, size_t graph_size) {
        const auto keys = first + rows;
        const bool last = keys == t_.q->ne[2];
        auto *a = aliases_.get();
        auto *q = alias(a, t_.q, t_.q->ne[0], t_.q->ne[1], rows, first * t_.q->nb[2]);
        auto *k = alias(a, t_.k, t_.k->ne[0], t_.k->ne[1], keys, 0);
        auto *v = alias(a, t_.v, t_.v->ne[0], t_.v->ne[1], keys, 0);
        for (auto *p : {q, k, v})
            ggml_set_param(p);
        Block block;
        auto masks = [&](ggml_context *ctx) {
            auto *penalty = ggml_view_2d(ctx, t_.key_penalty, keys, 1, keys * sizeof(float), 0);
            auto *real = ggml_view_2d(ctx, t_.row_real, 1, rows, sizeof(float), first * sizeof(float));
            return std::make_pair(penalty, real);
        };
        block.forward_ctx = graph_context(graph_size, false);
        auto *ctx = block.forward_ctx.get();
        auto m = masks(ctx);
        auto *attended = attention_rows(ctx, q, k, v, m.first, m.second, first);
        block.forward = ggml_new_graph_custom(ctx, graph_size, false);
        ggml_build_forward_expand(block.forward, ggml_cpy(ctx, attended, rows_of(ctx, t_.out, first, rows, false)));

        block.backward_ctx = graph_context(graph_size, true);
        ctx = block.backward_ctx.get();
        m = masks(ctx);
        attended = attention_rows(ctx, q, k, v, m.first, m.second, first);
        auto *loss = ggml_sum(ctx, ggml_mul(ctx, attended, rows_of(ctx, t_.dout, first, rows, false)));
        ggml_set_loss(loss);
        auto *graph = ggml_new_graph_custom(ctx, graph_size, true);
        ggml_build_forward_expand(graph, loss);
        ggml_build_backward_expand(ctx, graph, nullptr);
        auto *gq = ggml_graph_get_grad(graph, q), *gk = ggml_graph_get_grad(graph, k),
             *gv = ggml_graph_get_grad(graph, v);
        if (!gq || !gk || !gv)
            throw std::runtime_error("missing attention gradient");
        ggml_build_forward_expand(graph, ggml_cpy(ctx, gq, rows_of(ctx, t_.dq, first, rows)));
        for (auto pair : {std::make_pair(gk, t_.dk), std::make_pair(gv, t_.dv)}) {
            auto *target = rows_of(ctx, pair.second, 0, keys);
            ggml_build_forward_expand(
                graph, ggml_cpy(ctx, last ? pair.first : ggml_add(ctx, target, pair.first), target));
        }
        block.backward = graph;
        blocks_.push_back(std::move(block));
    }
    Tensors t_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> aliases_;
    std::vector<Block> blocks_;
};

} // namespace yue2::detail
