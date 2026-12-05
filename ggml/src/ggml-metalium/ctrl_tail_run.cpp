// SPDX-License-Identifier: MIT

// The ctrl_tail fusion's run (compiler.cpp CtrlTailLowering): Inkling 2's loop-controller tail of a matched site
// (ctrl-tail.hpp) as one ctrl_tail program, or per op where the program does not take the operands' forms.

#include "ctrl-tail.hpp"
#include "ctrl_tail.hpp"
#include "ggml-metalium-internal.hpp"

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <fmt/format.h>

void ggml_metalium_ctrl_tail_run(ggml_backend_metalium_context * ctx, const ggml_metalium_ctrl_tail_site & site)
{
    auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    const uint32_t K = static_cast<uint32_t>(site.gate->ne[0]), N = static_cast<uint32_t>(site.cur->ne[0]);
    const auto shaped = [](const ggml_tensor * node, const ttnn::Shape & shape) {
        const std::shared_ptr<ttnn::Tensor> t = realize_ggml_view(node);
        return t->logical_shape() == shape ? *t : ttnn::reshape(*t, shape);
    };
    const ttnn::Tensor gate = shaped(site.gate, ttnn::Shape({1, 1, 1, K}));
    const ttnn::Tensor wf = shaped(site.w_forget, ttnn::Shape({1, 1, N, K}));
    const ttnn::Tensor wg = shaped(site.w_gain, ttnn::Shape({1, 1, N, K}));
    const ttnn::Tensor cur = shaped(site.cur, ttnn::Shape({1, 1, 1, N}));
    const ttnn::Tensor msg = shaped(site.msg, ttnn::Shape({1, 1, 1, N}));
    const tt::tt_metal::DataType mapping = ggml_metalium_precise_mode() ? ggml2tt_type_for_tensor(site.root, ctx->device->arch())
                                                                        : ggml2tt_type(site.root->type, ctx->device->arch());
    const tt::tt_metal::DataType out_dtype = mapping == tt::tt_metal::DataType::FLOAT32 ? mapping : tt::tt_metal::DataType::BFLOAT16;
    ttnn::Tensor out;
    const char * refusal = ttggml::ctrl_tail_operand_refusal(gate, wf, wg, cur, msg);
    if (refusal == nullptr) {
        out = ttggml::ctrl_tail(gate, wf, wg, cur, msg, out_dtype);
    } else {
        metalium_log_once(fmt::format("ctrl_tail {} runs per op: {} (weights {}, sharded {}, dram {})", site.root->name, refusal,
                                      wf.dtype(), wf.is_sharded(), wf.buffer() != nullptr && wf.buffer()->is_dram()));
        // the matmuls as their own nodes compute them (any weight store), then the tail
        ggml_metalium_run_mul_mat(ctx, site.mm_forget);
        ggml_metalium_run_mul_mat(ctx, site.mm_gain);
        const ttnn::Tensor f = shaped(site.mm_forget, ttnn::Shape({1, 1, 1, N}));
        const ttnn::Tensor g = shaped(site.mm_gain, ttnn::Shape({1, 1, 1, N}));
        out = ttnn::add(ttnn::subtract(cur, ttnn::multiply(ttnn::tanh(f), cur)), ttnn::multiply(ttnn::tanh(g), msg));
        if (out.dtype() != out_dtype) {
            out = ttnn::typecast(out, out_dtype);
        }
    }
    ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(out, site.root));
}
