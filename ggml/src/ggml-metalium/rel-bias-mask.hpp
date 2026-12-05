// SPDX-License-Identifier: MIT

#pragma once

// The per-head attention mask of a relative-position bias at one token (Inkling 2's build_attn with kq_b), recognised by op
// structure and shapes:
//   t     = SUB(table [P, H], RESHAPE(sinks [H], [1, H]))              table[p, h]: the bias of distance p for head h
//   kq_b  = CONT(PERMUTE(RESHAPE(GET_ROWS(CONT(PERMUTE(t, 1, 0, 2, 3)), ids [n]), [H, n, 1, 1]), 2, 0, 1, 3))
//   root  = ADD(kq_b, mask [n, 1, 1, 1])                               [n, 1, H, 1]
//   root[j, 0, h] = table[ids[j], h] - sinks[h] + mask[j]
// The two permutes cancel: the gather is a column gather of the head-major table. The rel_bias_mask path
// (rel_bias_mask.hpp) writes the root in one program; every node from t to kq_b becomes inert. Depends on ggml only.

#include "ggml-impl.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

struct ggml_metalium_rel_bias_mask_site {
    ggml_tensor * root  = nullptr;
    ggml_tensor * table = nullptr;   // [P, H] F32
    ggml_tensor * sinks = nullptr;   // H F32 values, contiguous
    ggml_tensor * ids   = nullptr;   // [n] I32
    ggml_tensor * mask  = nullptr;   // [n] F32
    // the root's one reader, a cast to the F16 flash attention takes (the root's run writes its result: a root write), and
    // that attention
    ggml_tensor * cast  = nullptr;
    ggml_tensor * fa    = nullptr;
    // the table's product folded in (ggml_metalium_rel_bias_fold): table = MUL_MAT(PAD(w) | w, r), read by t alone; the
    // MUL_MAT is then killed, the PAD left (a kept weight)
    ggml_tensor * table_mm = nullptr;
    ggml_tensor * fold_w = nullptr;   // [K, Pw] F32
    ggml_tensor * fold_r = nullptr;   // [K, H] F32
    int64_t heads     = 0;
    int64_t positions = 0;           // P
    int64_t picks     = 0;           // n
    std::vector<ggml_tensor *> kill;
};

inline bool ggml_metalium_rel_bias_permuted(const ggml_tensor * t, int a0, int a1, int a2, int a3)
{
    if (t == nullptr || t->op != GGML_OP_PERMUTE) {
        return false;
    }
    const int32_t * axes = (const int32_t *) t->op_params;
    return axes[0] == a0 && axes[1] == a1 && axes[2] == a2 && axes[3] == a3;
}

// `uses(t)`: the readers of t in the whole graph; `readers_of(t)`, where given, the readers themselves (the cast and the
// attention are taken only with it).
inline std::optional<ggml_metalium_rel_bias_mask_site> ggml_metalium_match_rel_bias_mask(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses,
        const std::function<const std::vector<ggml_tensor *> *(const ggml_tensor *)> & readers_of = {})
{
    const auto f32 = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32; };
    const auto inner = [&](const ggml_tensor * t) {
        return t != nullptr && uses(t) == 1 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
    };
    // Inkling 2's shape, one the op test runs at one token: 24 heads
    if (root == nullptr || root->op != GGML_OP_ADD || !f32(root) || root->ne[1] != 1 || root->ne[3] != 1 ||
        root->ne[2] != 24 || !ggml_is_contiguous(root)) {
        return std::nullopt;
    }
    for (int order = 0; order < 2; ++order) {
        ggml_metalium_rel_bias_mask_site site;
        ggml_tensor * kq_b = root->src[order];
        ggml_tensor * mask = root->src[1 - order];
        if (kq_b == nullptr || kq_b->op != GGML_OP_CONT || !inner(kq_b) || !ggml_are_same_shape(kq_b, root) ||
            !f32(mask) || mask->ne[0] != root->ne[0] || ggml_nelements(mask) != root->ne[0] || !ggml_is_contiguous(mask)) {
            continue;
        }
        ggml_tensor * perm = kq_b->src[0];
        ggml_tensor * shaped = perm != nullptr ? perm->src[0] : nullptr;
        ggml_tensor * gather = shaped != nullptr ? shaped->src[0] : nullptr;
        if (!ggml_metalium_rel_bias_permuted(perm, 2, 0, 1, 3) || !inner(perm) || shaped == nullptr ||
            shaped->op != GGML_OP_RESHAPE || !inner(shaped) || gather == nullptr || gather->op != GGML_OP_GET_ROWS ||
            !inner(gather) || !f32(gather)) {
            continue;
        }
        ggml_tensor * rows = gather->src[0];
        ggml_tensor * ids = gather->src[1];
        ggml_tensor * rperm = rows != nullptr ? rows->src[0] : nullptr;
        ggml_tensor * t = rperm != nullptr ? rperm->src[0] : nullptr;
        if (rows == nullptr || rows->op != GGML_OP_CONT || !inner(rows) || !ggml_metalium_rel_bias_permuted(rperm, 1, 0, 2, 3) ||
            !inner(rperm) || t == nullptr || t->op != GGML_OP_SUB || !inner(t) || !f32(t) || ids == nullptr ||
            ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids)) {
            continue;
        }
        const int64_t P = t->ne[0], H = t->ne[1], n = root->ne[0];
        if (t->ne[2] != 1 || t->ne[3] != 1 || root->ne[2] != H || gather->ne[0] != H || gather->ne[1] != n ||
            ggml_nelements(ids) != n || ids->ne[0] != n) {
            continue;
        }
        ggml_tensor * table = t->src[0];
        ggml_tensor * sinks_shaped = t->src[1];
        if (!f32(table) || !ggml_is_contiguous(table) || table->ne[0] != P || table->ne[1] != H || ggml_nelements(table) != P * H ||
            sinks_shaped == nullptr || !f32(sinks_shaped) || sinks_shaped->ne[0] != 1 || sinks_shaped->ne[1] != H ||
            ggml_nelements(sinks_shaped) != H) {
            continue;
        }
        // the sinks: the RESHAPE's source where only t reads the RESHAPE, else the [1, H] tensor itself
        ggml_tensor * sinks = sinks_shaped;
        if (sinks_shaped->op == GGML_OP_RESHAPE && inner(sinks_shaped) && f32(sinks_shaped->src[0]) &&
            ggml_is_contiguous(sinks_shaped->src[0]) && sinks_shaped->src[0]->ne[0] == H) {
            sinks = sinks_shaped->src[0];
            site.kill.push_back(sinks_shaped);
        }
        if (sinks->ne[0] != H || !ggml_is_contiguous(sinks)) {
            continue;
        }
        site.root = root;
        site.table = table;
        site.sinks = sinks;
        site.ids = ids;
        site.mask = mask;
        site.heads = H;
        site.positions = P;
        site.picks = n;
        site.kill.insert(site.kill.end(), { t, rperm, rows, gather, shaped, perm, kq_b });
        // build_attn's cast of the mask to F16 for flash attention, read by that attention alone
        // (ggml_cast's CPY lists itself as its src[1]: that self-read is not a reader)
        const auto sole = [&](const ggml_tensor * x) -> ggml_tensor * {
            const std::vector<ggml_tensor *> * r = readers_of ? readers_of(x) : nullptr;
            if (r == nullptr || (x->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                return nullptr;
            }
            ggml_tensor * only = nullptr;
            int self = 0;
            for (ggml_tensor * reader : *r) {
                if (reader == x) {
                    self++;
                } else if (only != nullptr) {
                    return nullptr;
                } else {
                    only = reader;
                }
            }
            return only != nullptr && uses(x) == 1 + self ? only : nullptr;
        };
        ggml_tensor * cast = sole(root);
        ggml_tensor * fa = cast != nullptr ? sole(cast) : nullptr;
        if (cast != nullptr && cast->op == GGML_OP_CPY && cast->src[0] == root && cast->view_src == nullptr &&
            (cast->type == GGML_TYPE_F16 || cast->type == GGML_TYPE_F32) && ggml_are_same_shape(cast, root) &&
            fa != nullptr && fa->op == GGML_OP_FLASH_ATTN_EXT && fa->src[3] == cast) {
            site.cast = cast;
            site.fa = fa;
        }
        return site;
    }
    return std::nullopt;
}

// The table of a matched site as a product to fold: table = MUL_MAT(a, r) [P, H] read by the site alone, a = w [K, Pw] or
// its end padding along the rows (PAD(w, 0, P - Pw)), r [K, H], K at most 32. Fills the site's fold fields; false otherwise.
inline bool ggml_metalium_rel_bias_fold(ggml_metalium_rel_bias_mask_site & site,
                                        const std::function<int(const ggml_tensor *)> & uses)
{
    ggml_tensor * mm = site.table;
    if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || uses(mm) != 1 || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    ggml_tensor * a = mm->src[0];
    ggml_tensor * r = mm->src[1];
    ggml_tensor * w = a;
    if (a != nullptr && a->op == GGML_OP_PAD) {
        const int32_t * pads = (const int32_t *) a->op_params;
        bool end_rows = true;
        for (int i = 0; i < 8; ++i) {
            end_rows = end_rows && (i == 3 || pads[i] == 0);
        }
        if (!end_rows) {
            return false;
        }
        w = a->src[0];
    }
    const auto f32 = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32; };
    if (!f32(w) || !f32(r) || !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || w->ne[2] != 1 || w->ne[3] != 1 ||
        r->ne[2] != 1 || r->ne[3] != 1 || w->ne[0] != r->ne[0] || w->ne[0] > 32 || r->ne[1] != site.heads ||
        w->ne[1] > site.positions || a->ne[1] != site.positions) {
        return false;
    }
    site.table_mm = mm;
    site.fold_w = w;
    site.fold_r = r;
    return true;
}
