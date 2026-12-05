// SPDX-License-Identifier: MIT

// The moe_situ fusion's run (compiler.cpp MoeSituLowering): the SITU activation of a matched site (moe-situ.hpp) as
// one moe_situ program over the fused gate_up product, or per op where moe_situ does not take the product's form.

#include "moe-situ.hpp"
#include "moe_situ.hpp"
#include "ggml-metalium-internal.hpp"

#include <ttnn/operations/core/to_layout/to_layout_op.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <tt_stl/small_vector.hpp>

void ggml_metalium_moe_situ_run(ggml_backend_metalium_context * ctx, const ggml_metalium_moe_situ_site & site)
{
    GGML_UNUSED(ctx);
    auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    // the product held in slab form (moe_situ slab: the gate_up MUL_MAT_ID handed it so): the activation in that form too,
    // which the down reads as its A
    auto * product_meta = (ggml_tensor_extra_metalium *) site.product->extra;
    if (product_meta != nullptr && product_meta->expert_slab && product_meta->tensor != nullptr &&
        ttggml::moe_situ_operand_refusal(*product_meta->tensor, true) == nullptr) {
        const std::shared_ptr<ttnn::Tensor> slab = std::move(product_meta->tensor);
        product_meta->expert_slab = false;
        const tt::tt_metal::DataType slab_dtype = slab->dtype() == tt::tt_metal::DataType::FLOAT32
            ? tt::tt_metal::DataType::FLOAT32 : tt::tt_metal::DataType::BFLOAT16;
        metalium_log_once("moe_situ: on the gate_up product's slabs (slab in, slab out)");
        ggml_metalium_store_expert_slab(meta, ttggml::moe_situ(*slab,
            {site.gate_in, site.gate_out, site.up_tanh, site.up_in, site.up_out, slab_dtype, true}));
        return;
    }
    const std::shared_ptr<ttnn::Tensor> product = realize_ggml_view(site.product);
    const tt::tt_metal::DataType out_dtype = product->dtype() == tt::tt_metal::DataType::FLOAT32
        ? tt::tt_metal::DataType::FLOAT32 : tt::tt_metal::DataType::BFLOAT16;
    ttnn::Tensor out;
    if (ttggml::moe_situ_operand_refusal(*product) == nullptr) {
        out = ttggml::moe_situ(*product, {site.gate_in, site.gate_out, site.up_tanh, site.up_in, site.up_out, out_dtype});
    } else {
        // per op, in the ggml order: the halves, tanh(g a) b sigmoid(g), the up chain, the product
        const ttnn::Tensor p = product->layout() == tt::tt_metal::Layout::TILE ? *product
            : ttnn::to_layout(*product, tt::tt_metal::Layout::TILE);
        const ttnn::Shape & shape = p.logical_shape();
        ttsl::SmallVector<uint32_t> begin(shape.rank(), 0), end(shape.cbegin(), shape.cend()), step(shape.rank(), 1);
        const uint32_t n = static_cast<uint32_t>(site.half);
        end.back() = n;
        const ttnn::Tensor g = ttnn::slice(p, begin, end, step);
        begin.back() = n;
        end.back() = 2 * n;
        ttnn::Tensor u = ttnn::slice(p, begin, end, step);
        ttnn::Tensor act = ttnn::multiply(ttnn::tanh(ttnn::multiply(g, site.gate_in)), site.gate_out);
        act = ttnn::multiply(act, ttnn::sigmoid(g));
        if (site.up_tanh) {
            u = ttnn::multiply(ttnn::tanh(ttnn::multiply(u, site.up_in)), site.up_out);
        }
        out = ttnn::multiply(act, u);
        if (out.dtype() != out_dtype) {
            out = ttnn::typecast(out, out_dtype);
        }
    }
    ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(out, site.root));
}
