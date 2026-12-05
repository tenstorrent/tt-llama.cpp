// SPDX-License-Identifier: MIT

#pragma once

// Inkling 2's per-head norm clip (inkling2.cpp clip), recognised by op structure and shapes:
//   x'    = MUL(cur, scale) | cur                        scale [D] (a row broadcast) or [D, H], or none
//   norm  = SCALE(SQRT(SUM_ROWS(SQR(x'))), 1, eps)
//   root  = MUL(x', CLAMP(DIV(FILL(norm, thr), norm), 0, 1))       x' [D, H, 1], each head a row
// The head_clip path (head_clip.hpp) writes the root in one program; SQR .. CLAMP and the scale's MUL are inert.
// Depends on ggml only.

#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <optional>
#include <vector>

struct ggml_metalium_head_clip_site {
    ggml_tensor * root  = nullptr;
    ggml_tensor * cur   = nullptr;   // the clipped rows' source [D, H, 1]
    ggml_tensor * scale = nullptr;   // [D] (a row broadcast) or [D, H] (scale_plane), or null
    bool scale_plane = false;
    ggml_tensor * scaled = nullptr;  // MUL(cur, scale), or null
    float eps = 0.0f;
    float threshold = 0.0f;
    ggml_tensor * tau = nullptr;           // a one-value tensor the clipped rows are multiplied by after (root = MUL(clip, tau))
    bool placed = false;                   // every reader a KV cache write: the root written in its update's L1 shard
    std::vector<ggml_tensor *> kill;       // read once, inside
    std::vector<ggml_tensor *> internal;   // read several times, all inside
};

inline std::optional<ggml_metalium_head_clip_site> ggml_metalium_match_head_clip(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses)
{
    const auto f32 = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32; };
    const auto inner = [&](const ggml_tensor * t, int readers) {
        return f32(t) && uses(t) == readers && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && t->view_src == nullptr;
    };
    // Inkling 2's shapes, the ones the op test runs: D 128 (q, k) or 16 (r) heads, 8 or 24 of them
    if (root == nullptr || root->op != GGML_OP_MUL || !f32(root) || root->ne[2] != 1 || root->ne[3] != 1 ||
        (root->ne[0] != 128 && root->ne[0] != 16) || (root->ne[1] != 8 && root->ne[1] != 24)) {
        return std::nullopt;
    }
    for (int order = 0; order < 2; ++order) {
        ggml_metalium_head_clip_site site;
        ggml_tensor * x = root->src[order];
        ggml_tensor * clamp = root->src[1 - order];
        if (clamp == nullptr || clamp->op != GGML_OP_CLAMP || !inner(clamp, 1) || ggml_get_op_params_f32(clamp, 0) != 0.0f ||
            ggml_get_op_params_f32(clamp, 1) != 1.0f || !f32(x) || !ggml_are_same_shape(x, root)) {
            continue;
        }
        ggml_tensor * div = clamp->src[0];
        ggml_tensor * fill = div != nullptr && div->op == GGML_OP_DIV && inner(div, 1) ? div->src[0] : nullptr;
        ggml_tensor * norm = div != nullptr ? div->src[1] : nullptr;
        if (fill == nullptr || fill->op != GGML_OP_FILL || !inner(fill, 1) || fill->src[0] != norm || norm == nullptr ||
            norm->op != GGML_OP_SCALE || !inner(norm, 2) || ggml_get_op_params_f32(norm, 0) != 1.0f) {
            continue;
        }
        ggml_tensor * sq = norm->src[0];
        ggml_tensor * sum = sq != nullptr && sq->op == GGML_OP_SQRT && inner(sq, 1) ? sq->src[0] : nullptr;
        ggml_tensor * sqr = sum != nullptr && sum->op == GGML_OP_SUM_ROWS && inner(sum, 1) ? sum->src[0] : nullptr;
        if (sqr == nullptr || sqr->op != GGML_OP_SQR || !inner(sqr, 1) || sqr->src[0] != x || sum->ne[0] != 1 ||
            sum->ne[1] != x->ne[1] || !ggml_is_contiguous(x) || x->ne[0] % 16 != 0 || x->ne[1] > 32) {
            continue;
        }
        site.root = root;
        site.eps = ggml_get_op_params_f32(norm, 1);
        site.threshold = ggml_get_op_params_f32(fill, 0);
        if (!(site.threshold > 0.0f) || !std::isfinite(site.threshold) || !(site.eps >= 0.0f)) {
            continue;
        }
        site.kill = { sqr, sum, sq, fill, div, clamp };
        site.internal.push_back(norm);
        // x' = MUL(cur, scale [D]) read by the SQR and the root alone
        ggml_tensor * scale = x->op == GGML_OP_MUL ? x->src[1] : nullptr;
        const bool row_scale = scale != nullptr && ggml_nelements(scale) == x->ne[0] && scale->ne[0] == x->ne[0];
        const bool plane_scale = scale != nullptr && ggml_are_same_shape(scale, x);
        if (scale != nullptr && f32(scale) && (row_scale || plane_scale) &&
            ggml_is_contiguous(scale) && uses(x) == 2 && (x->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            f32(x->src[0]) && ggml_are_same_shape(x->src[0], x) && ggml_is_contiguous(x->src[0])) {
            site.scaled = x;
            site.cur = x->src[0];
            site.scale = scale;
            site.scale_plane = plane_scale && !row_scale;
            site.internal.push_back(x);
        } else {
            site.cur = x;
        }
        return site;
    }
    return std::nullopt;
}

// The clip times a one-value tensor (Inkling 2's tau on the full-attention layers' q and r): root = MUL(clip, tau), the clip
// read by the root alone. The clip's root is folded in (killed).
inline bool ggml_metalium_head_clip_tau_operand(const ggml_tensor * t)
{
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_nelements(t) == 1;
}

inline std::optional<ggml_metalium_head_clip_site> ggml_metalium_match_head_clip_tau(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses)
{
    if (root == nullptr || root->op != GGML_OP_MUL || root->type != GGML_TYPE_F32) {
        return std::nullopt;
    }
    for (int order = 0; order < 2; ++order) {
        ggml_tensor * clip = root->src[order];
        ggml_tensor * tau = root->src[1 - order];
        if (!ggml_metalium_head_clip_tau_operand(tau) || clip == nullptr || !ggml_are_same_shape(clip, root) || uses(clip) != 1 ||
            (clip->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            continue;
        }
        std::optional<ggml_metalium_head_clip_site> site = ggml_metalium_match_head_clip(clip, uses);
        if (!site) {
            continue;
        }
        site->kill.push_back(clip);
        site->root = root;
        site->tau = tau;
        return site;
    }
    return std::nullopt;
}

// Inkling 2's V norm at one token: root = RMS_NORM(RESHAPE(row)), row one contiguous row [H * D], root [D, H, 1]
// (D 128, 2 <= H <= 32: the head size measured; gemma-4-26B's V norm at D 256 went wrong through it, greedy text garbage). The head_rms_kv path (compiler.cpp HeadRmsKvLowering) writes it with the head_clip program (RMS mode, the row read as
// the heads side by side); the lowering takes it only where every reader is a KV cache write (the result placed for it).
struct ggml_metalium_head_norm_site {
    ggml_tensor * root = nullptr;
    ggml_tensor * cur = nullptr;    // the reshape [D, H, 1]
    ggml_tensor * row = nullptr;    // its source row [H * D]
    float eps = 0.0f;
};

// GGML_METALIUM_HEAD_RMS_KV_ANY_D=1 (testing only): any D the program takes (a multiple of 32 up to 1024), wrong at D 256
inline bool ggml_metalium_head_rms_kv_any_d()
{
    static const bool any = [] {
        const char * v = std::getenv("GGML_METALIUM_HEAD_RMS_KV_ANY_D");
        return v != nullptr && v[0] == '1';
    }();
    return any;
}

inline std::optional<ggml_metalium_head_norm_site> ggml_metalium_match_head_norm(ggml_tensor * root)
{
    if (root == nullptr || root->op != GGML_OP_RMS_NORM || root->type != GGML_TYPE_F32 || root->ne[2] != 1 || root->ne[3] != 1 ||
        (root->ne[0] != 128 && !ggml_metalium_head_rms_kv_any_d()) || root->ne[0] % 32 != 0 || root->ne[0] > 1024 ||
        root->ne[1] < 2 || root->ne[1] > 32) {
        return std::nullopt;
    }
    ggml_tensor * cur = root->src[0];
    ggml_tensor * row = cur != nullptr && cur->op == GGML_OP_RESHAPE ? cur->src[0] : nullptr;
    if (row == nullptr || row->type != GGML_TYPE_F32 || !ggml_is_contiguous(row) || ggml_nrows(row) != 1 ||
        row->ne[0] != root->ne[0] * root->ne[1]) {
        return std::nullopt;
    }
    ggml_metalium_head_norm_site site;
    site.root = root;
    site.cur = cur;
    site.row = row;
    site.eps = ggml_get_op_params_f32(root, 0);
    if (!(site.eps >= 0.0f)) {
        return std::nullopt;
    }
    return site;
}
