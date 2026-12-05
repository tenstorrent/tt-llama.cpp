// SPDX-License-Identifier: MIT

// The hc_rows_held layout: a prefill's hyper-connection streams [n_embd, hc, T] held as their token rows
// [1, 1, T, hc x n_embd]. ggml's order in ttnn, [1, T, hc, n_embd], pads the hc < 32 streams of every token to 32 tile
// rows, so every op on it moves 32 / hc times the data. With T a tile multiple, the token rows' tile pages are the pages
// of a [T / 32, hc, 32, n_embd] tensor: one view (no data moved) gives each stream its own tile band, so per-stream ops
// run on dense tiles, and the flatten the matmuls read is the held tensor itself.
//   DSV4_HC_POST (identity comb)  writes it: residual + block output x the per-stream weight columns [T / 32, hc, 32, 1];
//   RMS_NORM / MUL by [n_embd, hc] keep it (the weight as [1, hc, 1, n_embd] rows);
//   RESHAPE to [hc x n_embd, T]   is it;
//   DSV4_HC_PRE                   reads it in place: one multiply by the gate's token rows, a sum over the stream dimension.
// Any other reader turns it into ggml's order once (metalium_heads_major_materialize).

#include "ggml-metalium-internal.hpp"
#include "compute-policy.hpp"

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/experimental/reduction/fast_reduce_nc/fast_reduce_nc.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>

#include <fmt/format.h>

#include <array>
#include <cstdlib>
#include <cstring>

namespace {

using tt::tt_metal::DataType;
using tt::tt_metal::Layout;
using ttnn::operations::unary::EltwiseUnaryWithParam;
using ttnn::operations::unary::UnaryOpType;
constexpr uint32_t tile = tt::constants::TILE_HEIGHT;

ggml_metalium_arch_switch rows_switch() {
    static const ggml_metalium_arch_switch setting =
        ggml_metalium_env_switch("GGML_METALIUM_HC_ROWS_HELD");
    return setting;
}

bool rows_admitted(const ttnn::IDevice * device) {
    const char * refusal = ggml_metalium_hc_rows_held_refusal(rows_switch(), metalium_device_admission(device));
    if (refusal != nullptr) {
        metalium_log_once(fmt::format("hc rows held: not taken: {}", refusal));
    }
    return refusal == nullptr;
}

// An operand the views take as is: DRAM interleaved TILE, BFLOAT16 or FLOAT32.
bool plain_tiles(const ttnn::Tensor & t) {
    return t.storage_type() == ttnn::StorageType::DEVICE && t.layout() == Layout::TILE && !t.is_sharded() &&
        t.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM &&
        (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32) &&
        t.tensor_spec().tile().get_height() == tile && t.tensor_spec().tile().get_width() == tile;
}

// Whether a [n_embd, hc, T] ggml tensor is one the form holds.
bool streams_shape(const ggml_tensor * t) {
    return t != nullptr && t->ne[3] == 1 && ggml_metalium_hc_streams_shape(t->ne[2], t->ne[1], t->ne[0]);
}

const ggml_tensor * reshape_source(const ggml_tensor * tensor) {
    while (tensor->op == GGML_OP_RESHAPE && tensor->src[0] != nullptr) {
        tensor = tensor->src[0];
    }
    return tensor;
}

// The values of a contiguous tensor as [1, 1, rows, width] from the first source of its RESHAPE chain.
ttnn::Tensor rows_of(const ggml_tensor * tensor, uint32_t rows, uint32_t width) {
    const ggml_tensor * source = reshape_source(tensor);
    if (std::optional<ttnn::Tensor> held = ggml_metalium_hc_streams_rows(source, rows, width)) {
        return *held;
    }
    const std::shared_ptr<ttnn::Tensor> held = realize_ggml_view(source);
    const ttnn::Shape shape({1, 1, rows, width});
    return held->logical_shape() == shape ? *held : ttnn::reshape(*held, shape);
}

// Token rows [1, 1, T, hc x n] (or a same-size per-stream result) as the per-stream view [T / 32, hc, 32, n], and back.
ttnn::Tensor per_stream(const ttnn::Tensor & rows, uint32_t hc, uint32_t n_tokens, uint32_t n_embd) {
    return ttnn::experimental::view(rows, ttnn::Shape({n_tokens / tile, hc, tile, n_embd}));
}

ttnn::Tensor token_rows(const ttnn::Tensor & streams, uint32_t n_tokens, uint32_t width) {
    return ttnn::experimental::view(streams, ttnn::Shape({1, 1, n_tokens, width}));
}

// The per-stream weights [hc, T] as the columns [T / 32, hc, 32, 1] the per-stream view broadcasts.
ttnn::Tensor stream_weight_columns(const ggml_tensor * weights, uint32_t hc, uint32_t n_tokens) {
    const ttnn::Tensor rows = rows_of(weights, n_tokens, hc);
    // [1, 1, T, hc] holds its T / 32 tile rows as [T / 32, 1, 32, hc]
    const ttnn::Tensor bands = ttnn::experimental::view(rows, ttnn::Shape({n_tokens / tile, 1, tile, hc}),
                                                        ttnn::Shape({n_tokens / tile, 1, tile, rows.padded_shape()[-1]}));
    return ttnn::permute(bands, ttsl::SmallVector<int64_t>{0, 3, 2, 1});
}

// Hold the token rows as the node's result; a trace anchor keeps ggml's order at its address.
void store_rows(ggml_tensor * node, ttnn::Tensor rows) {
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(node->extra);
    if (meta->trace_anchor) {
        ggml_metalium_store_tensor(meta, ttnn::reshape(rows, ttnn::Shape({1, (uint32_t) node->ne[2], (uint32_t) node->ne[1],
                                                                           (uint32_t) node->ne[0]})));
        return;
    }
    ggml_metalium_store_tensor(meta, std::make_shared<ttnn::Tensor>(std::move(rows)));
    meta->streams_rows = std::move(meta->tensor);
    meta->streams_hc = (uint32_t) node->ne[1];
    meta->tensor.reset();
}

const ttnn::WormholeComputeKernelConfig exact_sum{.math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                                                  .math_approx_mode = false,
                                                  .fp32_dest_acc_en = true,
                                                  .packer_l1_acc = false};

std::optional<const DataType> f32_if(const ttnn::Tensor & t) {
    return t.dtype() == DataType::FLOAT32 ? std::optional<const DataType>(DataType::FLOAT32) : std::optional<const DataType>{};
}

} // namespace

void ggml_metalium_hc_streams_store(ggml_tensor * node, ttnn::Tensor rows) {
    store_rows(node, std::move(rows));
}

std::shared_ptr<ttnn::Tensor> ggml_metalium_hc_streams_of(const ggml_tensor * tensor) {
    if (tensor == nullptr) {
        return nullptr;
    }
    const ggml_tensor * source = reshape_source(tensor);
    const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(source->extra);
    if (meta == nullptr || meta->streams_rows == nullptr || !ggml_are_same_shape(source, tensor)) {
        return nullptr;
    }
    return meta->streams_rows;
}

std::optional<ttnn::Tensor> ggml_metalium_hc_streams_rows(const ggml_tensor * source, uint32_t rows, uint32_t width) {
    const auto * meta = source != nullptr ? static_cast<const ggml_tensor_extra_metalium *>(source->extra) : nullptr;
    if (meta == nullptr || meta->streams_rows == nullptr || !streams_shape(source)) {
        return std::nullopt;
    }
    const uint32_t n_tokens = (uint32_t) source->ne[2], held_width = (uint32_t) (source->ne[0] * source->ne[1]);
    if (rows == n_tokens && width == held_width) {
        return *meta->streams_rows;
    }
    if (rows == 1 && width == n_tokens * held_width) {
        return ttnn::reshape(*meta->streams_rows, ttnn::Shape({1, 1, 1, width}));
    }
    return std::nullopt;
}

bool ggml_metalium_hc_streams_post(ggml_backend_metalium_context * ctx, ggml_tensor * dst) {
    if (dst->op != GGML_OP_DSV4_HC_POST || dst->src[3] != nullptr || !streams_shape(dst) || !rows_admitted(ctx->device)) {
        return false;
    }
    const uint32_t n_embd = (uint32_t) dst->ne[0], hc = (uint32_t) dst->ne[1], n_tokens = (uint32_t) dst->ne[2];
    const ttnn::Tensor x_rows = rows_of(dst->src[0], n_tokens, n_embd);
    std::shared_ptr<ttnn::Tensor> residual = ggml_metalium_hc_streams_of(dst->src[1]);
    if (residual == nullptr) {
        // the first module's residual arrives in ggml's order: its token rows once
        residual = std::make_shared<ttnn::Tensor>(rows_of(dst->src[1], n_tokens, hc * n_embd));
    }
    if (!plain_tiles(x_rows) || !plain_tiles(*residual)) {
        return false;
    }
    metalium_log_once(fmt::format("hc rows held: [{} x {}] streams of {} tokens held as token rows", n_embd, hc, n_tokens));
    if (std::optional<ttnn::Tensor> fused =
            ggml_metalium_hc_stream_post(ctx, x_rows, rows_of(dst->src[2], n_tokens, hc), *residual, hc)) {
        store_rows(dst, std::move(*fused));
        return true;
    }
    auto x = std::make_shared<ttnn::Tensor>(per_stream(x_rows, 1, n_tokens, n_embd));
    auto weights = std::make_shared<ttnn::Tensor>(stream_weight_columns(dst->src[2], hc, n_tokens));
    metalium_widen_mixed_float_pair(x, weights);
    const std::optional<const DataType> f32_out = f32_if(*x);
    // [T / 32, 1, 32, n] x [T / 32, hc, 32, 1]: the block output broadcast over the streams
    auto scattered = std::make_shared<ttnn::Tensor>(ttnn::multiply(*x, *weights, f32_out));
    auto res = std::make_shared<ttnn::Tensor>(per_stream(*residual, hc, n_tokens, n_embd));
    metalium_widen_mixed_float_pair(scattered, res);
    const ttnn::Tensor sum =
        ttnn::add(*res, *scattered, scattered->dtype() == DataType::FLOAT32 ? f32_out : std::optional<const DataType>{});
    store_rows(dst, token_rows(sum, n_tokens, hc * n_embd));
    return true;
}

bool ggml_metalium_hc_streams_norm(ggml_backend_metalium_context * ctx, ggml_tensor * dst) {
    if (dst->op != GGML_OP_RMS_NORM || !streams_shape(dst)) {
        return false;
    }
    const std::shared_ptr<ttnn::Tensor> x = ggml_metalium_hc_streams_of(dst->src[0]);
    if (x == nullptr || !plain_tiles(*x)) {
        return false;
    }
    const uint32_t n_embd = (uint32_t) dst->ne[0], hc = (uint32_t) dst->ne[1], n_tokens = (uint32_t) dst->ne[2];
    float eps = 0.0f;
    std::memcpy(&eps, dst->op_params, sizeof(eps));
    const ttnn::Tensor normed =
        metalium_rms_norm(ctx->device, per_stream(*x, hc, n_tokens, n_embd), eps, std::nullopt, std::nullopt, false);
    store_rows(dst, token_rows(normed, n_tokens, hc * n_embd));
    return true;
}

bool ggml_metalium_hc_streams_mul(ggml_backend_metalium_context * ctx, ggml_tensor * dst) {
    const auto * dst_meta = static_cast<const ggml_tensor_extra_metalium *>(dst->extra);
    if (dst->op != GGML_OP_MUL || !streams_shape(dst) || dst_meta->swiglu_f32 || ctx->index_f32_operands.count(dst) != 0) {
        return false;
    }
    const uint32_t n_embd = (uint32_t) dst->ne[0], hc = (uint32_t) dst->ne[1], n_tokens = (uint32_t) dst->ne[2];
    // the streams on either side; the other operand the per-stream weight [n_embd, hc]
    for (int side = 0; side < 2; ++side) {
        const ggml_tensor * weight = dst->src[1 - side];
        const std::shared_ptr<ttnn::Tensor> held = ggml_metalium_hc_streams_of(dst->src[side]);
        if (held == nullptr || !ggml_are_same_shape(dst->src[side], dst) || weight->ne[0] != dst->ne[0] ||
            weight->ne[1] != dst->ne[1] || weight->ne[2] != 1 || weight->ne[3] != 1 || !plain_tiles(*held)) {
            continue;
        }
        auto x = std::make_shared<ttnn::Tensor>(per_stream(*held, hc, n_tokens, n_embd));
        if (std::optional<ttnn::Tensor> tiled = ggml_metalium_hc_stream_weight_product(ctx, weight, *x, hc, n_embd)) {
            store_rows(dst, token_rows(*tiled, n_tokens, hc * n_embd));
            return true;
        }
        auto w = std::make_shared<ttnn::Tensor>(ttnn::reshape(*realize_ggml_view(weight), ttnn::Shape({1, hc, 1, n_embd})));
        metalium_widen_mixed_float_pair(x, w);
        const ttnn::Tensor product = side == 0 ? ttnn::multiply(*x, *w, f32_if(*x)) : ttnn::multiply(*w, *x, f32_if(*x));
        store_rows(dst, token_rows(product, n_tokens, hc * n_embd));
        return true;
    }
    return false;
}

bool ggml_metalium_hc_streams_pre(ggml_backend_metalium_context * ctx, ggml_tensor * dst) {
    if (dst->op != GGML_OP_DSV4_HC_PRE || !streams_shape(dst->src[0])) {
        return false;
    }
    const std::shared_ptr<ttnn::Tensor> held = ggml_metalium_hc_streams_of(dst->src[0]);
    if (held == nullptr || !plain_tiles(*held)) {
        return false;
    }
    const uint32_t n_embd = (uint32_t) dst->src[0]->ne[0], hc = (uint32_t) dst->src[0]->ne[1];
    const uint32_t n_tokens = (uint32_t) dst->src[0]->ne[2];
    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool gated = ggml_get_op_params_i32(dst, 1) != 0;
    const DataType mix_dtype = held->dtype();
    // products FP32, the scale as the multiply's last activation (exact for a power-of-two 1 / hc)
    const std::array<EltwiseUnaryWithParam, 1> scaled{EltwiseUnaryWithParam{UnaryOpType::MUL_UNARY_SFPU, scale}};
    const EltwiseUnaryWithParam sigmoid{UnaryOpType::SIGMOID};
    std::optional<ttnn::Tensor> weighted;
    if (gated) {
        // the gate's token rows meet the held rows element by element
        auto x = std::make_shared<ttnn::Tensor>(*held);
        auto gate = std::make_shared<ttnn::Tensor>(rows_of(dst->src[1], n_tokens, hc * n_embd));
        if (!plain_tiles(*gate)) {
            return false;
        }
        metalium_widen_mixed_float_pair(x, gate);
        if (std::optional<ttnn::Tensor> mixed = ggml_metalium_hc_stream_mix(ctx, *x, *gate, hc, scale, mix_dtype)) {
            ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(dst->extra), reshape_tt_tensor_into_ggml(*mixed, dst));
            return true;
        }
        weighted = per_stream(ttnn::multiply(*x, *gate, DataType::FLOAT32, std::nullopt, std::nullopt,
                                             ttsl::Span<const EltwiseUnaryWithParam>(scaled), /* lhs_activations = */ {},
                                             ttsl::Span<const EltwiseUnaryWithParam>(&sigmoid, 1)),
                              hc, n_tokens, n_embd);
    } else {
        auto x = std::make_shared<ttnn::Tensor>(per_stream(*held, hc, n_tokens, n_embd));
        auto w = std::make_shared<ttnn::Tensor>(stream_weight_columns(dst->src[1], hc, n_tokens));
        metalium_widen_mixed_float_pair(x, w);
        weighted = ttnn::multiply(*x, *w, DataType::FLOAT32, std::nullopt, std::nullopt,
                                  ttsl::Span<const EltwiseUnaryWithParam>(scaled));
    }
    // the sum over the view's stream dimension, tile by tile at FP32, rounded once to the streams' dtype
    const std::array<int32_t, 1> stream_dim{1};
    const ttnn::Tensor mixed = ttnn::experimental::reduction::fast_reduce_nc(
        *weighted, ttsl::Span<const int32_t>(stream_dim.data(), stream_dim.size()), std::nullopt, ttnn::DRAM_MEMORY_CONFIG,
        exact_sum, std::nullopt, mix_dtype);
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(dst->extra),
                               reshape_tt_tensor_into_ggml(token_rows(mixed, n_tokens, n_embd), dst));
    return true;
}
