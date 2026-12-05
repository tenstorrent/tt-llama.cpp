// SPDX-License-Identifier: MIT

// The head_clip fusion's run (compiler.cpp HeadClipLowering): Inkling 2's per-head norm clip of a matched site
// (head-clip.hpp) as one head_clip program, or per op where the program does not take the operands' forms.

#include "head-clip.hpp"
#include "head_clip.hpp"
#include "ggml-metalium-internal.hpp"

#include <limits>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/eltwise/unary/unary_composite.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>

void ggml_metalium_head_clip_run(ggml_backend_metalium_context * ctx, const ggml_metalium_head_clip_site & site)
{
    auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    const uint32_t H = static_cast<uint32_t>(site.cur->ne[1]), D = static_cast<uint32_t>(site.cur->ne[0]);
    const auto shaped = [](const ggml_tensor * node, const ttnn::Shape & shape) {
        const std::shared_ptr<ttnn::Tensor> t = realize_ggml_view(node);
        return t->logical_shape() == shape ? *t : ttnn::reshape(*t, shape);
    };
    // a reshape of one row of the heads side by side (a projection's [H * D] row) is read as that row: the program gathers
    // the heads, no relayout first. GGML_METALIUM_HEAD_CLIP_ROWS=0 relays it out to [H, D] first.
    static const bool rows_on = ggml_metalium_env_flag("GGML_METALIUM_HEAD_CLIP_ROWS", true);
    const ggml_tensor * flat = site.cur->op == GGML_OP_RESHAPE ? site.cur->src[0] : nullptr;
    const bool row_input = rows_on && flat != nullptr && ggml_is_contiguous(flat) && flat->ne[0] == static_cast<int64_t>(H) * D &&
        ggml_nrows(flat) == 1;
    const ttnn::Tensor x = row_input ? shaped(flat, ttnn::Shape({1, 1, 1, H * D})) : shaped(site.cur, ttnn::Shape({1, 1, H, D}));
    std::optional<ttnn::Tensor> scale;
    if (site.scale != nullptr) {
        scale = shaped(site.scale, ttnn::Shape({1, 1, site.scale_plane ? H : 1u, D}));
    }
    const tt::tt_metal::DataType mapping = ggml_metalium_precise_mode() ? ggml2tt_type_for_tensor(site.root, ctx->device->arch())
                                                                        : ggml2tt_type(site.root->type, ctx->device->arch());
    const tt::tt_metal::DataType out_dtype = mapping == tt::tt_metal::DataType::FLOAT32 ? mapping : tt::tt_metal::DataType::BFLOAT16;
    ttnn::Tensor out;
    const uint32_t row_heads = row_input ? H : 0;
    std::optional<ttnn::Tensor> tau;
    if (site.tau != nullptr) {
        tau = shaped(site.tau, ttnn::Shape({1, 1, 1, 1}));
    }
    const bool tau_tiles = !tau || (tau->layout() == tt::tt_metal::Layout::TILE && !tau->is_sharded() && tau->buffer() != nullptr &&
                                    tau->buffer()->is_dram() && (tau->dtype() == tt::tt_metal::DataType::BFLOAT16 ||
                                                                 tau->dtype() == tt::tt_metal::DataType::FLOAT32));
    if (tau_tiles && ttggml::head_clip_operand_refusal(x, scale ? &*scale : nullptr, row_heads, site.scale_plane) == nullptr) {
        out = ttggml::head_clip(x, scale ? &*scale : nullptr, site.eps, site.threshold, out_dtype,
                               site.placed && out_dtype == tt::tt_metal::DataType::BFLOAT16 && H <= 32, row_heads, site.scale_plane,
                               false, tau ? &*tau : nullptr);
    } else {
        const ttnn::Tensor xh = row_input ? ttnn::reshape(x, ttnn::Shape({1, 1, H, D})) : x;
        const ttnn::Tensor xs = scale ? ttnn::multiply(xh, *scale) : xh;
        const ttnn::Tensor norm = ttnn::add(ttnn::sqrt(ttnn::sum(ttnn::square(xs), 3, /*keepdim=*/true)), site.eps);
        const ttnn::Tensor factor = ttnn::clamp(ttnn::multiply(ttnn::reciprocal(norm), site.threshold), 0.0f, 1.0f);
        out = ttnn::multiply(xs, factor);
        if (tau) {
            out = ttnn::multiply(out, *tau);
        }
        if (out.dtype() != out_dtype) {
            out = ttnn::typecast(out, out_dtype);
        }
    }
    // a placed result ([1, 1, H, D] already) is stored as made: a reshape would re-derive its shard spec
    ggml_metalium_store_tensor(meta, out.is_sharded() ? out : reshape_tt_tensor_into_ggml(out, site.root));
}

void ggml_metalium_head_norm_run(ggml_backend_metalium_context * ctx, const ggml_metalium_head_norm_site & site)
{
    auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    const uint32_t H = static_cast<uint32_t>(site.root->ne[1]), D = static_cast<uint32_t>(site.root->ne[0]);
    const std::shared_ptr<ttnn::Tensor> flat = realize_ggml_view(site.row);
    const ttnn::Shape row_shape({1, 1, 1, H * D});
    const ttnn::Tensor x = flat->logical_shape() == row_shape ? *flat : ttnn::reshape(*flat, row_shape);
    const tt::tt_metal::DataType mapping = ggml_metalium_precise_mode() ? ggml2tt_type_for_tensor(site.root, ctx->device->arch())
                                                                        : ggml2tt_type(site.root->type, ctx->device->arch());
    const tt::tt_metal::DataType out_dtype = mapping == tt::tt_metal::DataType::FLOAT32 ? mapping : tt::tt_metal::DataType::BFLOAT16;
    if (ttggml::head_clip_operand_refusal(x, nullptr, H, false) == nullptr) {
        ttnn::Tensor out = ttggml::head_clip(x, nullptr, site.eps, 0.0f, out_dtype, out_dtype == tt::tt_metal::DataType::BFLOAT16, H,
                                             false, true);
        ggml_metalium_store_tensor(meta, out.is_sharded() ? out : reshape_tt_tensor_into_ggml(out, site.root));
        return;
    }
    ttnn::Tensor out = metalium_rms_norm(ctx->device, ttnn::reshape(x, ttnn::Shape({1, 1, H, D})), site.eps, std::nullopt,
                                         std::nullopt, false);
    if (out.dtype() != out_dtype) {
        out = ttnn::typecast(out, out_dtype);
    }
    ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(out, site.root));
}
