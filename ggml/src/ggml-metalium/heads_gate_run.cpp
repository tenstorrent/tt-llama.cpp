// SPDX-License-Identifier: MIT

// The heads_gate fusion's run (compiler.cpp HeadsGateLowering): an attention output gated per element (heads-gate.hpp) as one
// heads_gate program, or per op where the program does not take the operands' forms.

#include "heads-gate.hpp"
#include "heads_gate.hpp"
#include "ggml-metalium-internal.hpp"

#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>

void ggml_metalium_heads_gate_run(ggml_backend_metalium_context * ctx, const ggml_metalium_heads_gate_site & site)
{
    GGML_UNUSED(ctx);
    auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    const uint32_t H = static_cast<uint32_t>(site.heads->ne[1]), D = static_cast<uint32_t>(site.heads->ne[0]);
    const auto shaped = [](const ggml_tensor * node, const ttnn::Shape & shape) {
        const std::shared_ptr<ttnn::Tensor> t = realize_ggml_view(node);
        return t->logical_shape() == shape ? *t : ttnn::reshape(*t, shape);
    };
    const ttnn::Tensor heads = shaped(site.heads, ttnn::Shape({1, 1, H, D}));
    const ttnn::Tensor gate = shaped(site.gate, ttnn::Shape({1, 1, 1, H * D}));
    ttnn::Tensor out;
    if (ttggml::heads_gate_operand_refusal(heads, gate) == nullptr) {
        out = ttggml::heads_gate(heads, gate);
    } else {
        out = ttnn::multiply(ttnn::reshape(heads, ttnn::Shape({1, 1, 1, H * D})), ttnn::sigmoid(gate));
    }
    ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(out, site.root));
}
