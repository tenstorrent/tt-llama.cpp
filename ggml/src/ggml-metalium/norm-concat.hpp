// SPDX-License-Identifier: MIT

#pragma once

// Inkling 2's loop-controller gate input (inkling2.cpp control), recognised by op structure and shapes:
//   root = CONCAT(RMS_NORM(a), RMS_NORM(b), dim 0)      a, b [W, 1, 1, 1], each norm read by the root alone
// The norm_concat path (norm_concat.hpp) writes the root in one program; both RMS_NORMs are inert.
// Depends on ggml only.

#include "ggml-impl.h"

#include <cstdint>
#include <functional>
#include <optional>

struct ggml_metalium_norm_concat_site {
    ggml_tensor * root = nullptr;
    ggml_tensor * norm[2] = {nullptr, nullptr};
    ggml_tensor * src[2] = {nullptr, nullptr};   // the normed rows [W]
    float eps[2] = {0.0f, 0.0f};
};

inline std::optional<ggml_metalium_norm_concat_site> ggml_metalium_match_norm_concat(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses)
{
    const auto f32 = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32; };
    if (root == nullptr || root->op != GGML_OP_CONCAT || !f32(root) || ggml_get_op_params_i32(root, 0) != 0 ||
        ggml_nrows(root) != 1) {
        return std::nullopt;
    }
    ggml_metalium_norm_concat_site site;
    site.root = root;
    for (int i = 0; i < 2; ++i) {
        ggml_tensor * norm = root->src[i];
        if (norm == nullptr || norm->op != GGML_OP_RMS_NORM || !f32(norm) || uses(norm) != 1 || norm->view_src != nullptr ||
            (norm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_nrows(norm) != 1 || norm->ne[0] % 32 != 0 ||
            !f32(norm->src[0]) || !ggml_is_contiguous(norm->src[0])) {
            return std::nullopt;
        }
        site.norm[i] = norm;
        site.src[i] = norm->src[0];
        site.eps[i] = ggml_get_op_params_f32(norm, 0);
        if (!(site.eps[i] >= 0.0f)) {
            return std::nullopt;
        }
    }
    if (site.norm[0]->ne[0] != site.norm[1]->ne[0] || site.norm[0] == site.norm[1]) {
        return std::nullopt;
    }
    return site;
}

// Inkling 2's loop-controller gate (inkling2.cpp control), the gate input read only by its down projection:
//   root = MUL_MAT(w, CONCAT(RMS_NORM(a), RMS_NORM(b), dim 0))     w a weight leaf [2 W, N], N 32 or 64, root [N, 1, 1, 1]
// The ctrl_gate path (ctrl_gate.hpp) writes the root in one program; the CONCAT and both RMS_NORMs are inert.
struct ggml_metalium_ctrl_gate_site {
    ggml_tensor * root = nullptr;
    ggml_tensor * w = nullptr;
    ggml_metalium_norm_concat_site gate;   // the CONCAT and its norms
};

inline std::optional<ggml_metalium_ctrl_gate_site> ggml_metalium_match_ctrl_gate(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses)
{
    if (root == nullptr || root->op != GGML_OP_MUL_MAT || root->type != GGML_TYPE_F32 || root->ne[1] != 1 || root->ne[2] != 1 ||
        root->ne[3] != 1) {
        return std::nullopt;
    }
    ggml_tensor * w = root->src[0];
    ggml_tensor * concat = root->src[1];
    if (w == nullptr || w->op != GGML_OP_NONE || w->view_src != nullptr || w->ne[2] != 1 || w->ne[3] != 1 ||
        (w->ne[1] != 32 && w->ne[1] != 64) || concat == nullptr || uses(concat) != 1 || concat->view_src != nullptr ||
        (concat->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return std::nullopt;
    }
    std::optional<ggml_metalium_norm_concat_site> gate = ggml_metalium_match_norm_concat(concat, uses);
    if (!gate || w->ne[0] != concat->ne[0] || concat->ne[0] != 2 * gate->src[0]->ne[0]) {
        return std::nullopt;
    }
    ggml_metalium_ctrl_gate_site site;
    site.root = root;
    site.w = w;
    site.gate = *gate;
    return site;
}
