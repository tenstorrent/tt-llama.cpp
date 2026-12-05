// SPDX-License-Identifier: MIT

#pragma once

// Inkling 2's loop-controller tail (inkling2.cpp control), recognised by op structure and shapes:
//   f    = TANH(MUL_MAT(w_forget, gate))       g = TANH(MUL_MAT(w_gain, gate))      gate [K, 1], w [K, N]
//   root = ADD(SUB(cur, MUL(f, cur)), MUL(g, msg))                                  cur, msg, root [N, 1]
// The ctrl_tail path (ctrl_tail.hpp) writes the root in one program; both matmuls, both TANHs, both MULs and the SUB are
// inert. Depends on ggml only.

#include "ggml-impl.h"

#include <functional>
#include <optional>
#include <vector>

struct ggml_metalium_ctrl_tail_site {
    ggml_tensor * root = nullptr;
    ggml_tensor * gate = nullptr;
    ggml_tensor * w_forget = nullptr;
    ggml_tensor * w_gain = nullptr;
    ggml_tensor * cur = nullptr;
    ggml_tensor * msg = nullptr;
    ggml_tensor * mm_forget = nullptr;
    ggml_tensor * mm_gain = nullptr;
    std::vector<ggml_tensor *> kill;   // read once, inside
};

inline std::optional<ggml_metalium_ctrl_tail_site> ggml_metalium_match_ctrl_tail(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses)
{
    const auto f32 = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32; };
    const auto inner = [&](const ggml_tensor * t) {
        return f32(t) && uses(t) == 1 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && t->view_src == nullptr;
    };
    const auto row = [](const ggml_tensor * t, int64_t n) {
        return t != nullptr && t->ne[0] == n && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
    };
    // TANH(MUL_MAT(w, gate)): the weight leaf, else null
    const auto tanh_mm = [&](const ggml_tensor * t, ggml_tensor ** mm_out) -> ggml_tensor * {
        if (!inner(t) || t->op != GGML_OP_UNARY || ggml_get_unary_op(t) != GGML_UNARY_OP_TANH) {
            return nullptr;
        }
        ggml_tensor * mm = t->src[0];
        if (!inner(mm) || mm->op != GGML_OP_MUL_MAT || mm->src[0] == nullptr || mm->src[0]->op != GGML_OP_NONE ||
            mm->src[0]->view_src != nullptr || mm->src[0]->ne[2] != 1 || mm->src[0]->ne[3] != 1) {
            return nullptr;
        }
        *mm_out = mm;
        return mm->src[0];
    };
    if (root == nullptr || root->op != GGML_OP_ADD || !f32(root) || root->ne[1] != 1 || root->ne[2] != 1 || root->ne[3] != 1) {
        return std::nullopt;
    }
    const int64_t N = root->ne[0];
    for (int order = 0; order < 2; ++order) {
        ggml_tensor * sub = root->src[order];
        ggml_tensor * mul_g = root->src[1 - order];
        if (!inner(sub) || sub->op != GGML_OP_SUB || !inner(mul_g) || mul_g->op != GGML_OP_MUL) {
            continue;
        }
        ggml_tensor * cur = sub->src[0];
        ggml_tensor * mul_f = sub->src[1];
        if (!inner(mul_f) || mul_f->op != GGML_OP_MUL || !row(cur, N) || !f32(cur)) {
            continue;
        }
        ggml_tensor * tf = mul_f->src[0] == cur ? mul_f->src[1] : mul_f->src[1] == cur ? mul_f->src[0] : nullptr;
        ggml_tensor * mm_f = nullptr, * mm_g = nullptr;
        ggml_tensor * w_f = tanh_mm(tf, &mm_f);
        if (w_f == nullptr) {
            continue;
        }
        for (int g_order = 0; g_order < 2; ++g_order) {
            ggml_tensor * tg = mul_g->src[g_order];
            ggml_tensor * msg = mul_g->src[1 - g_order];
            ggml_tensor * w_g = tanh_mm(tg, &mm_g);
            if (w_g == nullptr || !row(msg, N) || !f32(msg) || mm_g->src[1] != mm_f->src[1]) {
                continue;
            }
            ggml_tensor * gate = mm_f->src[1];
            const int64_t K = gate->ne[0];
            if (!row(gate, K) || !f32(gate) || K % 32 != 0 || N % 32 != 0 || w_f->ne[0] != K || w_f->ne[1] != N ||
                w_g->ne[0] != K || w_g->ne[1] != N || w_f->type != w_g->type) {
                continue;
            }
            ggml_metalium_ctrl_tail_site site;
            site.root = root;
            site.gate = gate;
            site.w_forget = w_f;
            site.w_gain = w_g;
            site.cur = cur;
            site.msg = msg;
            site.mm_forget = mm_f;
            site.mm_gain = mm_g;
            site.kill = { mm_f, tf, mul_f, sub, mm_g, tg, mul_g };
            return site;
        }
    }
    return std::nullopt;
}
