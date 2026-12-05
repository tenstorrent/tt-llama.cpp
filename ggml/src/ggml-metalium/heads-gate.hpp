// SPDX-License-Identifier: MIT

#pragma once

// An attention output gated per element (Inkling 2's attention gate): root = MUL(RESHAPE(heads), SIGMOID(gate)),
// heads [D, H, 1] (one token's heads, a row each), the reshape [H * D, 1], gate [H * D, 1], the SIGMOID read by the root
// alone. The heads_gate path (heads_gate.hpp) writes the root in one program, reading the heads' rows in place (no row
// relayout); the SIGMOID is inert. Depends on ggml only.

#include "ggml-impl.h"

#include <functional>
#include <optional>

struct ggml_metalium_heads_gate_site {
    ggml_tensor * root = nullptr;
    ggml_tensor * view = nullptr;    // the reshape
    ggml_tensor * heads = nullptr;   // [D, H, 1]
    ggml_tensor * gate = nullptr;    // the SIGMOID's operand
    ggml_tensor * sigmoid = nullptr;
};

inline std::optional<ggml_metalium_heads_gate_site> ggml_metalium_match_heads_gate(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses)
{
    const auto f32 = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32; };
    if (root == nullptr || root->op != GGML_OP_MUL || !f32(root) || root->ne[1] != 1 || root->ne[2] != 1 || root->ne[3] != 1) {
        return std::nullopt;
    }
    for (int order = 0; order < 2; ++order) {
        ggml_tensor * view = root->src[order];
        ggml_tensor * sig = root->src[1 - order];
        if (view == nullptr || view->op != GGML_OP_RESHAPE || sig == nullptr || sig->op != GGML_OP_UNARY ||
            ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || uses(sig) != 1 || (sig->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            !f32(sig) || !ggml_are_same_shape(sig, root) || !ggml_are_same_shape(view, root)) {
            continue;
        }
        ggml_tensor * heads = view->src[0];
        ggml_tensor * gate = sig->src[0];
        // Inkling 2's shapes, the ones the op test runs: D 128, 8 or 24 heads
        if (!f32(heads) || !ggml_is_contiguous(heads) || heads->ne[2] != 1 || heads->ne[3] != 1 ||
            (heads->ne[1] != 8 && heads->ne[1] != 24) || heads->ne[0] != 128 || !f32(gate) || !ggml_is_contiguous(gate) ||
            !ggml_are_same_shape(gate, root)) {
            continue;
        }
        ggml_metalium_heads_gate_site site;
        site.root = root;
        site.view = view;
        site.heads = heads;
        site.gate = gate;
        site.sigmoid = sig;
        return site;
    }
    return std::nullopt;
}
