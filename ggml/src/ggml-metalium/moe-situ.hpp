// SPDX-License-Identifier: MIT

#pragma once

// The SITU expert activation of build_moe_ffn (LLM_FFN_SITU, Inkling 2), recognised by op structure and shapes:
//   out = MUL(MUL(SCALE(TANH(SCALE(g, a)), b), SIGMOID(g)), u')     u' = SCALE(TANH(SCALE(u, c)), d) or u
// g and u the two halves of one product P [2n, ...] (VIEWs at 0 and n), n a multiple of 32. The moe_situ path
// (moe_situ.hpp) runs it as one program over P's tiles; every node between P's views and the root becomes inert, the
// views keep their place (they cost nothing). Either operand order of each MUL. Depends on ggml only.

#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

struct ggml_metalium_moe_situ_site {
    ggml_tensor * root    = nullptr;
    ggml_tensor * product = nullptr;   // P
    ggml_tensor * gate    = nullptr;   // g, P's first half
    ggml_tensor * up      = nullptr;   // u, P's second half
    float gate_in  = 1.0f;             // a
    float gate_out = 1.0f;             // b
    bool up_tanh   = false;
    float up_in    = 1.0f;             // c
    float up_out   = 1.0f;             // d
    int64_t half   = 0;                // n
    std::vector<ggml_tensor *> kill;   // read only inside the site, each once
};

// `uses(t)`: the readers of t in the whole graph.
inline std::optional<ggml_metalium_moe_situ_site> ggml_metalium_moe_match_situ(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses)
{
    const auto f32 = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32; };
    const auto inner = [&](const ggml_tensor * t, int readers) {
        return f32(t) && uses(t) == readers && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && t->view_src == nullptr;
    };
    const auto unary = [](const ggml_tensor * t, ggml_unary_op op) {
        return t != nullptr && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
    };
    // SCALE(x, s) without a bias
    const auto plain_scale = [](const ggml_tensor * t) {
        return t != nullptr && t->op == GGML_OP_SCALE && ggml_get_op_params_f32(t, 1) == 0.0f &&
            std::isfinite(ggml_get_op_params_f32(t, 0));
    };
    // SCALE(TANH(SCALE(x, in)), out): x, in and out, the three nodes appended to `kill`
    const auto tanh_chain = [&](ggml_tensor * t, float & in, float & out, std::vector<ggml_tensor *> & kill) -> ggml_tensor * {
        ggml_tensor * th = plain_scale(t) && inner(t, 1) ? t->src[0] : nullptr;
        ggml_tensor * s = unary(th, GGML_UNARY_OP_TANH) && inner(th, 1) ? th->src[0] : nullptr;
        if (!plain_scale(s) || !inner(s, 1) || !f32(s->src[0])) {
            return nullptr;
        }
        in = ggml_get_op_params_f32(s, 0);
        out = ggml_get_op_params_f32(t, 0);
        kill.insert(kill.end(), { t, th, s });
        return s->src[0];
    };

    if (root == nullptr || root->op != GGML_OP_MUL || !f32(root) || root->view_src != nullptr) {
        return std::nullopt;
    }
    for (int order = 0; order < 2; ++order) {
        ggml_metalium_moe_situ_site site;
        site.root = root;
        ggml_tensor * act = root->src[order];
        ggml_tensor * up_side = root->src[1 - order];
        if (act == nullptr || act->op != GGML_OP_MUL || !inner(act, 1) || up_side == nullptr) {
            continue;
        }
        ggml_tensor * g = nullptr;
        for (int a = 0; a < 2 && g == nullptr; ++a) {
            ggml_tensor * sig = act->src[1 - a];
            std::vector<ggml_tensor *> kill;
            ggml_tensor * x = tanh_chain(act->src[a], site.gate_in, site.gate_out, kill);
            if (x != nullptr && unary(sig, GGML_UNARY_OP_SIGMOID) && inner(sig, 1) && sig->src[0] == x) {
                g = x;
                site.kill = std::move(kill);
                site.kill.push_back(sig);
            }
        }
        if (g == nullptr) {
            continue;
        }
        site.kill.push_back(act);
        ggml_tensor * u = up_side;
        if (plain_scale(up_side)) {
            std::vector<ggml_tensor *> kill;
            u = tanh_chain(up_side, site.up_in, site.up_out, kill);
            if (u == nullptr) {
                continue;
            }
            site.up_tanh = true;
            site.kill.insert(site.kill.end(), kill.begin(), kill.end());
        }
        // g and u: P's halves, P [2n, ne1, ne2, ne3] contiguous F32, read by the views as P's rows
        ggml_tensor * p = g->view_src;
        if (g->op != GGML_OP_VIEW || u->op != GGML_OP_VIEW || p == nullptr || u->view_src != p || g->src[0] != p ||
            u->src[0] != p || !f32(p) || !ggml_is_contiguous(p) || p->ne[0] % 64 != 0 || !ggml_are_same_shape(g, u) ||
            !ggml_are_same_shape(g, root)) {
            continue;
        }
        const int64_t n = p->ne[0] / 2;
        if (g->ne[0] != n || g->view_offs != 0 || u->view_offs != (size_t) n * p->nb[0] || g->ne[1] != p->ne[1] ||
            g->ne[2] != p->ne[2] || g->ne[3] != p->ne[3] || g->nb[0] != p->nb[0] || u->nb[0] != p->nb[0] ||
            g->nb[1] != p->nb[1] || u->nb[1] != p->nb[1] || g->nb[2] != p->nb[2] || u->nb[2] != p->nb[2] ||
            g->nb[3] != p->nb[3] || u->nb[3] != p->nb[3] || n % 32 != 0) {
            continue;
        }
        // g read by the gate's first SCALE and the SIGMOID, u by the up chain or the root
        if (uses(g) != 2 || uses(u) != 1) {
            continue;
        }
        site.product = p;
        site.gate = g;
        site.up = u;
        site.half = n;
        return site;
    }
    return std::nullopt;
}

// The site's product handed over in slab form (moe_situ slab, GGML_METALIUM_MOE_SITU_SLAB): a one-token MUL_MAT_ID over a
// broadcast input, 2 <= k <= 32 slots, read only by its two halves, whose activation only the down MUL_MAT_ID of the same ids
// reads (as its input). `uses(t)`: the readers of t; `only_reader(t)`: t's one reader, or nullptr.
inline bool ggml_metalium_moe_situ_slab_site(const ggml_metalium_moe_situ_site & site,
        const std::function<int(const ggml_tensor *)> & uses, const std::function<ggml_tensor *(const ggml_tensor *)> & only_reader)
{
    const ggml_tensor * p = site.product;
    if (p == nullptr || p->op != GGML_OP_MUL_MAT_ID || p->ne[1] < 2 || p->ne[1] > 32 || p->ne[2] != 1 || p->ne[3] != 1 ||
        p->src[1] == nullptr || p->src[1]->ne[1] != 1 || p->src[2] == nullptr || (p->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        uses(p) != 2 || site.root->ne[2] != 1 || site.root->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * down = only_reader(site.root);
    return down != nullptr && down->op == GGML_OP_MUL_MAT_ID && down->src[1] == site.root && down->src[2] == p->src[2];
}
