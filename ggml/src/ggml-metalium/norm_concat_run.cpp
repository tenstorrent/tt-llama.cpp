// SPDX-License-Identifier: MIT

// The norm_concat fusion's run (compiler.cpp NormConcatLowering): Inkling 2's loop-controller gate input of a matched site
// (norm-concat.hpp) as one norm_concat program, or per op where the program does not take the operands' forms.

#include "norm-concat.hpp"
#include "norm_concat.hpp"
#include "ggml-metalium-internal.hpp"

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>

void ggml_metalium_norm_concat_run(ggml_backend_metalium_context * ctx, const ggml_metalium_norm_concat_site & site)
{
    auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    const uint32_t W = static_cast<uint32_t>(site.src[0]->ne[0]);
    const ttnn::Shape row({1, 1, 1, W});
    const auto shaped = [&](const ggml_tensor * node) {
        const std::shared_ptr<ttnn::Tensor> t = realize_ggml_view(node);
        return t->logical_shape() == row ? *t : ttnn::reshape(*t, row);
    };
    const ttnn::Tensor a = shaped(site.src[0]);
    const ttnn::Tensor b = shaped(site.src[1]);
    const tt::tt_metal::DataType mapping = ggml_metalium_precise_mode() ? ggml2tt_type_for_tensor(site.root, ctx->device->arch())
                                                                        : ggml2tt_type(site.root->type, ctx->device->arch());
    const tt::tt_metal::DataType out_dtype = mapping == tt::tt_metal::DataType::FLOAT32 ? mapping : tt::tt_metal::DataType::BFLOAT16;
    ttnn::Tensor out;
    if (ttggml::norm_concat_operand_refusal(a, b) == nullptr && a.dtype() == out_dtype) {
        out = ttggml::norm_concat(a, b, site.eps[0], site.eps[1], out_dtype);
    } else {
        const ttnn::Tensor na = metalium_rms_norm(ctx->device, a, site.eps[0], std::nullopt, std::nullopt, false);
        const ttnn::Tensor nb = metalium_rms_norm(ctx->device, b, site.eps[1], std::nullopt, std::nullopt, false);
        out = ttnn::concat(std::vector<ttnn::Tensor>{na, nb}, 3);
        if (out.dtype() != out_dtype) {
            out = ttnn::typecast(out, out_dtype);
        }
    }
    ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(out, site.root));
}
