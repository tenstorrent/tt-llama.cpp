// SPDX-License-Identifier: MIT

// A gated one-token DSV4_HC_PRE whose gate is the reshape of one row (the hc_pre_flat_gate path, compiler.cpp
// HcPreFlatGateLowering): the gate's stream rows picked from the row's tile pages by one small matmul, the sigmoid-gated
// multiply, and the stream mean as a second small matmul.

#include "ggml-metalium-internal.hpp"
#include "compute-policy.hpp"
#include "hc_pre_rows.hpp"

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include <fmt/format.h>

#include <cstring>
#include <map>
#include <tuple>

namespace {

using tt::tt_metal::DataType;
using tt::tt_metal::Layout;
constexpr uint32_t tile = tt::constants::TILE_HEIGHT;

// The pick [1, 1, hc, hc x 32]: 1 at (s, s x 32), so row s of the product with the row's [hc x 32, n_embd] page stack is
// row 0 of tile row s, stream s of the gate. The mean [1, 1, 1, hc]: `scale` in every column. Both TILE, zero padded;
// built once per device, shape and dtype on an eager call, then read by every pass and trace (never freed: the
// device outlives no static destructor).
using ConstantKey = std::tuple<const void *, int, uint32_t, uint32_t, int>;

std::map<ConstantKey, std::shared_ptr<ttnn::Tensor>> & constants() {
    static auto * held = new std::map<ConstantKey, std::shared_ptr<ttnn::Tensor>>();
    return *held;
}

std::shared_ptr<ttnn::Tensor> constant(tt::tt_metal::distributed::MeshDevice * device, int kind, uint32_t hc, float value,
                                       DataType dtype) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const ConstantKey key{device, kind, hc, bits, static_cast<int>(dtype)};
    auto & held = constants();
    const auto it = held.find(key);
    if (it != held.end()) {
        return it->second;
    }
    if (ggml_metalium_trace_capturing()) {
        return nullptr;
    }
    using namespace tt::tt_metal;
    const uint32_t rows = kind == 0 ? hc : 1;
    const uint32_t cols = kind == 0 ? hc * tile : hc;
    std::vector<float> values(static_cast<size_t>(rows) * cols, kind == 0 ? 0.0f : value);
    if (kind == 0) {
        for (uint32_t s = 0; s < hc; ++s) {
            values[static_cast<size_t>(s) * cols + s * tile] = 1.0f;
        }
    }
    const TensorSpec spec(ttnn::Shape({1u, 1u, rows, cols}), TensorLayout(dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    auto tensor = std::make_shared<ttnn::Tensor>(ttnn::Tensor::from_vector(std::move(values), spec, device));
    held.emplace(key, tensor);
    return tensor;
}

} // namespace

void ggml_metalium_hc_pre_flat_gate(ggml_backend_metalium_context * ctx, ggml_tensor * dst, const ggml_tensor * gate_row) {
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    const uint32_t n_embd = static_cast<uint32_t>(dst->ne[0]);
    const uint32_t hc = static_cast<uint32_t>(dst->src[0]->ne[1]);
    const float scale = ggml_get_op_params_f32(dst, 0);

    auto x = realize_ggml_view(dst->src[0]);
    const std::shared_ptr<ttnn::Tensor> row = realize_ggml_view(gate_row);
    const auto padded = row->padded_shape().to_array_4D();
    // the row's pages as the stack of hc tile rows: only an interleaved TILE row of 32 x 32 tiles is that stack
    const bool stacked = row->layout() == Layout::TILE && !row->is_sharded() &&
        row->tensor_spec().tile().get_height() == tile && row->tensor_spec().tile().get_width() == tile &&
        padded[0] == 1 && padded[1] == 1 && padded[2] == tile && padded[3] == hc * n_embd &&
        row->logical_shape()[-1] == hc * n_embd && x->layout() == Layout::TILE &&
        x->logical_shape() == ttnn::Shape({1, 1, hc, n_embd}) &&
        (row->dtype() == DataType::FLOAT32 || row->dtype() == DataType::BFLOAT16) &&
        (x->dtype() == DataType::FLOAT32 || x->dtype() == DataType::BFLOAT16);
    const DataType mix_dtype = x->dtype();
    // hc_pre_rows: the pick, the gated multiply and the mean as one program
    {
        static const ggml_metalium_arch_switch rows_switch = ggml_metalium_env_switch("GGML_METALIUM_HC_PRE_ROWS");
        const char * refusal = ggml_metalium_hc_pre_rows_refusal(rows_switch, ctx->dev_ctx->admission);
        if (refusal == nullptr) {
            refusal = ttggml::hc_pre_rows_operand_refusal(*x, *row, hc);
            if (refusal == nullptr) {
                metalium_log_once(fmt::format("hc pre rows: [{} x {}] streams mixed by their flat gate row in one program", n_embd, hc));
                ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::hc_pre_rows);
                ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(dst->extra),
                                           reshape_tt_tensor_into_ggml(ttggml::hc_pre_rows(*x, *row, hc, scale), dst));
                return;
            }
            metalium_log_once(fmt::format("hc pre rows: not taken: {}", refusal));
        }
    }
    const std::shared_ptr<ttnn::Tensor> pick = stacked ? constant(row->device(), 0, hc, 1.0f, row->dtype()) : nullptr;
    const std::shared_ptr<ttnn::Tensor> mean = stacked ? constant(row->device(), 1, hc, scale, mix_dtype) : nullptr;
    if (pick == nullptr || mean == nullptr) {
        ggml_metalium_run_dsv4_hc_pre(ctx, dst);
        return;
    }
    metalium_log_once(fmt::format("hc pre flat gate: [{} x {}] streams, the gate's stream rows picked from its row and the mean "
                                  "as matmuls",
                                  n_embd, hc));
    const ttnn::WormholeComputeKernelConfig exact{.math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                                                  .math_approx_mode = false,
                                                  .fp32_dest_acc_en = true,
                                                  .packer_l1_acc = false};
    // [1, 1, 32, hc x n_embd] is one tile row, so its pages are those of the hc streams stacked as [hc x 32, n_embd]
    const ttnn::Shape stack({1, 1, hc * tile, n_embd});
    const ttnn::Tensor streams = ttnn::experimental::view(*row, stack, stack);
    // row s of the pick reads row 0 of tile row s only; the other rows of the stack are the row's padding times 0
    auto gate = std::make_shared<ttnn::Tensor>(ttnn::operations::matmul::matmul(
        *pick, streams, false, false, ttnn::DRAM_MEMORY_CONFIG, mix_dtype, std::nullopt, std::nullopt, exact));
    metalium_widen_mixed_float_pair(x, gate);
    const std::optional<const DataType> f32_out = x->dtype() == DataType::FLOAT32
        ? std::optional<const DataType>(DataType::FLOAT32) : std::optional<const DataType>{};
    const EltwiseUnaryWithParam sigmoid{UnaryOpType::SIGMOID};
    const ttnn::Tensor weighted = ttnn::multiply(*x, *gate, f32_out, std::nullopt, std::nullopt,
        /* post_activations = */ {}, /* lhs_activations = */ {}, ttsl::Span<const EltwiseUnaryWithParam>(&sigmoid, 1));
    // the mean's K is the hc stream rows; its zero padding meets the weighted padding rows (finite: x's padding rows
    // times a sigmoid)
    const ttnn::Tensor mixed = ttnn::operations::matmul::matmul(
        *mean, weighted, false, false, ttnn::DRAM_MEMORY_CONFIG, mix_dtype, std::nullopt, std::nullopt, exact);
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(dst->extra), reshape_tt_tensor_into_ggml(mixed, dst));
}
