// SPDX-License-Identifier: MIT

// The rel_bias_mask fusion's run (compiler.cpp RelBiasMaskLowering): the per-head mask of a matched site
// (rel-bias-mask.hpp) as one rel_bias_mask program, or as a column gather of the head-major table where the program does
// not take the operands' forms.

#include "rel-bias-mask.hpp"
#include "rel_bias_mask.hpp"
#include "ggml-metalium-internal.hpp"

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/gather/gather.hpp>
#include <ttnn/operations/data_movement/repeat/repeat.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>

void ggml_metalium_rel_bias_mask_run(ggml_backend_metalium_context * ctx, const ggml_metalium_rel_bias_mask_site & site)
{
    auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    const uint32_t H = static_cast<uint32_t>(site.heads), P = static_cast<uint32_t>(site.positions),
                   n = static_cast<uint32_t>(site.picks);
    const auto tiled = [](ttnn::Tensor t) {
        return t.layout() == tt::tt_metal::Layout::TILE ? t : ttnn::tilize_with_zero_padding(t);
    };
    // the operands in their 4-D form, as held where that is already it (no program)
    const auto shaped = [](const ggml_tensor * node, const ttnn::Shape & shape) {
        const std::shared_ptr<ttnn::Tensor> t = realize_ggml_view(node);
        return t->logical_shape() == shape ? *t : ttnn::reshape(*t, shape);
    };
    const ttnn::Tensor sinks = shaped(site.sinks, ttnn::Shape({1, 1, 1, H}));
    const ttnn::Tensor ids = shaped(site.ids, ttnn::Shape({1, 1, 1, n}));
    const ttnn::Tensor mask = shaped(site.mask, ttnn::Shape({1, 1, 1, n}));
    // the folded table: the decode route's mask straight from w and r
    if (site.table_mm != nullptr) {
        const uint32_t Pw = static_cast<uint32_t>(site.fold_w->ne[1]), K = static_cast<uint32_t>(site.fold_w->ne[0]);
        const ttnn::Tensor w = shaped(site.fold_w, ttnn::Shape({1, 1, Pw, K}));
        const ttnn::Tensor r = shaped(site.fold_r, ttnn::Shape({1, 1, H, K}));
        const bool fold_takes = ttggml::rel_bias_mask_fold_refusal(w, r, sinks, ids, mask, P) == nullptr;
        if (fold_takes && site.cast == nullptr) {
            const tt::tt_metal::DataType mapping = ggml_metalium_precise_mode()
                ? ggml2tt_type_for_tensor(site.root, ctx->device->arch()) : ggml2tt_type(site.root->type, ctx->device->arch());
            const ttnn::Tensor out = ttggml::rel_bias_mask_folded(w, r, sinks, ids, mask, P,
                mapping == tt::tt_metal::DataType::FLOAT32 ? mapping : tt::tt_metal::DataType::BFLOAT16, false, 1.0f);
            ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(out, site.root));
            meta->head_mask_prescaled = false;
            return;
        }
        if (fold_takes && ggml_metalium_head_mask_decode_takes(ctx, site.fa)) {
            const float scale = ggml_get_op_params_f32(site.fa, 0);
            const ttnn::Tensor heads = ttggml::rel_bias_mask_folded(w, r, sinks, ids, mask, P, tt::tt_metal::DataType::BFLOAT16,
                                                                    /*decode_form=*/true, 1.0f / scale);
            auto * cast_meta = (ggml_tensor_extra_metalium *) site.cast->extra;
            ggml_metalium_store_tensor(meta, heads);
            ggml_metalium_store_tensor(cast_meta, heads);
            meta->head_mask_prescaled = true;
            cast_meta->head_mask_prescaled = true;
            return;
        }
        // otherwise the table as its own node computes it
        ggml_metalium_run_mul_mat(ctx, site.table_mm);
    }
    const ttnn::Tensor table = shaped(site.table, ttnn::Shape({1, 1, H, P}));

    // as the ADD lowering's result: the node's device mapping
    const tt::tt_metal::DataType mapping = ggml_metalium_precise_mode() ? ggml2tt_type_for_tensor(site.root, ctx->device->arch())
                                                                        : ggml2tt_type(site.root->type, ctx->device->arch());
    const tt::tt_metal::DataType out_dtype = mapping == tt::tt_metal::DataType::FLOAT32 ? mapping : tt::tt_metal::DataType::BFLOAT16;
    ttnn::Tensor out;
    const bool takes = ttggml::rel_bias_mask_operand_refusal(table, sinks, ids, mask) == nullptr;
    // the attention reading the mask through its cast takes the head-mask decode route: the mask in that route's form,
    // written as the cast's result (the cast is inert), the root holding the same tensor
    if (takes && site.cast != nullptr && ggml_metalium_head_mask_decode_takes(ctx, site.fa)) {
        const float scale = ggml_get_op_params_f32(site.fa, 0);
        const ttnn::Tensor heads = ttggml::rel_bias_mask(table, sinks, ids, mask, tt::tt_metal::DataType::BFLOAT16,
                                                         /*decode_form=*/true, 1.0f / scale);
        auto * cast_meta = (ggml_tensor_extra_metalium *) site.cast->extra;
        ggml_metalium_store_tensor(meta, heads);
        ggml_metalium_store_tensor(cast_meta, heads);
        meta->head_mask_prescaled = true;
        cast_meta->head_mask_prescaled = true;
        return;
    }
    if (takes) {
        out = ttggml::rel_bias_mask(table, sinks, ids, mask, out_dtype);
    } else {
        const auto as_f32 = [&](const ttnn::Tensor & t) {
            const ttnn::Tensor x = tiled(t);
            return x.dtype() == tt::tt_metal::DataType::FLOAT32 ? x : ttnn::typecast(x, tt::tt_metal::DataType::FLOAT32);
        };
        const ttnn::Tensor biased = ttnn::subtract(as_f32(table), ttnn::transpose(as_f32(sinks), -2, -1));
        const ttnn::Tensor index = ttnn::repeat(tiled(ids), ttnn::Shape({1, 1, H, 1}));
        out = ttnn::add(ttnn::gather(biased, -1, index, /*sparse_grad*/ false, std::nullopt), as_f32(mask));
        out = ttnn::reshape(out, ttnn::Shape({1, H, 1, n}));
        if (out.dtype() != out_dtype) {
            out = ttnn::typecast(out, out_dtype);
        }
    }
    ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(out, site.root));
    meta->head_mask_prescaled = false;
    if (site.cast != nullptr) {
        // the inert cast's result: the root's (F16 and F32 nodes share the device mapping)
        auto * cast_meta = (ggml_tensor_extra_metalium *) site.cast->extra;
        ggml_metalium_store_tensor(cast_meta, reshape_tt_tensor_into_ggml(out, site.cast));
        cast_meta->head_mask_prescaled = false;
    }
}
