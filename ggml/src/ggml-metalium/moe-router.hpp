// SPDX-License-Identifier: MIT

#pragma once

// The MoE router of build_moe_ffn (the topk_moe path, GGML_METALIUM_TOPK_MOE), recognised by op structure and shapes
// (never a tensor or model name), the patterns the CUDA and Vulkan topk-moe fusions take and test-backend-ops' TOPK_MOE
// builds:
//   probs   = SOFT_MAX(logits) | SIGMOID(logits) | SQRT(SOFTPLUS(logits)) | logits   (the gate)
//   sel     = probs | ADD(probs, bias)                                          (a selection-only bias: DeepSeek, GLM)
//   [sel    = the groups' mask of sel]                                          (n_expert_groups > 1: DeepSeek V3)
//   ids     = VIEW(ARGSORT(sel, DESC), k)                                       (ggml_argsort_top_k)
//   w       = GET_ROWS(RESHAPE(probs, [1, E, T]), ids)
//   [w      = RESHAPE(SOFT_MAX(RESHAPE(w, [k, T])), [1, k, T])]                 (a softmax over the k weights)
//   [w      = RESHAPE(DIV(w2, CLAMP(SUM_ROWS(w2), min, inf)), [1, k, T]), w2 = RESHAPE(w, [k, T])]
//   [w      = RESHAPE(DIV(w2, SCALE(SUM_ROWS(w2), 1, eps)), [1, k, T])]          (expert_weights_norm_eps > 0: Inkling)
//   [w      = SCALE(w, s)]
// The ARGSORT is the root: the program writes the k ids into it (its prefix views read them) and the weights into the
// last computing node; every node between becomes inert. Rooting at the ARGSORT keeps the plan valid under any node
// order. The groups' mask is build_moe_ffn's: a group's score is the SUM_ROWS of its two largest scores, the
// n_group_used best groups are copied by GET_ROWS / SET_ROWS into a FILL(-inf) of the scores. Any other gate keeps its
// nodes up to the ARGSORT's operand: the identity gate takes that operand as its logits. Depends on ggml and the policy
// header only.

#include "ggml-impl.h"
#include "compute-policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <unordered_set>
#include <vector>

// GGML_METALIUM_TOPK_MOE, tri-state (compute-policy.hpp "The switch families"): why the router keeps its nodes, or nullptr
// where the program runs (the path marked taken).
inline const char * ggml_metalium_topk_moe_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::topk_moe, admission,
        "the fused MoE router is switched off (GGML_METALIUM_TOPK_MOE=0)", &reason) ? nullptr : reason;
}

enum class ggml_metalium_topk_moe_gate : uint32_t {
    identity = 0,
    softmax = 1,
    sigmoid = 2,
    sqrt_softplus = 3,
};

// A plain row softmax: no mask, no sinks, scale 1, no ALiBi.
inline bool ggml_metalium_topk_moe_plain_softmax(const ggml_tensor * t)
{
    return t != nullptr && t->op == GGML_OP_SOFT_MAX && t->src[1] == nullptr && t->src[2] == nullptr &&
        ggml_get_op_params_f32(t, 0) == 1.0f && ggml_get_op_params_f32(t, 1) == 0.0f;
}

// The head of a router at its ARGSORT: the gate and its logits, the selection bias. Reads the sources only, so the
// allocation's F32 marks (the logits and the bias held FLOAT32) take it without the graph's readers.
struct ggml_metalium_topk_moe_head {
    ggml_tensor * argsort = nullptr;
    ggml_tensor * sel_add = nullptr;   // ADD(probs, bias), or null
    ggml_tensor * bias    = nullptr;
    ggml_tensor * probs   = nullptr;   // the gate's node (the SQRT of sqrt(softplus)), or the logits for the identity gate
    ggml_tensor * softplus = nullptr;  // the SOFTPLUS of sqrt(softplus)
    int64_t groups = 1;                // expert groups and the groups kept
    int64_t groups_used = 1;
    std::vector<ggml_tensor *> group_nodes;   // the groups' mask, between sel and the ARGSORT
    ggml_tensor * logits  = nullptr;
    ggml_metalium_topk_moe_gate gate = ggml_metalium_topk_moe_gate::identity;
};

// The groups' mask over `scores` ([E, T]) ending at `masked` ([E, T]), its nodes in `nodes`; false where `masked` is not
// one (build_moe_ffn, n_expert_groups > 1, as the CUDA topk-moe group pattern takes it).
inline bool ggml_metalium_topk_moe_match_groups(ggml_tensor * masked, ggml_metalium_topk_moe_head & head, ggml_tensor ** scores)
{
    const auto prefix_of = [](const ggml_tensor * view) -> ggml_tensor * {
        ggml_tensor * order = view != nullptr ? view->view_src : nullptr;
        return order != nullptr && view->src[0] == order && order->op == GGML_OP_ARGSORT && order->type == GGML_TYPE_I32 &&
            ggml_get_op_params_i32(order, 0) == GGML_SORT_ORDER_DESC && ggml_metalium_is_row_prefix_view(view, order) ? order : nullptr;
    };
    ggml_tensor * set = masked->op == GGML_OP_RESHAPE ? masked->src[0] : nullptr;
    if (set == nullptr || set->op != GGML_OP_SET_ROWS) {
        return false;
    }
    ggml_tensor * kept_rows = set->src[0];
    ggml_tensor * kept = set->src[1];
    ggml_tensor * fill = set->src[2];
    ggml_tensor * by_group = fill != nullptr ? fill->src[0] : nullptr;          // [per, G, T]
    ggml_tensor * kept_order = prefix_of(kept);
    if (kept_rows == nullptr || kept_rows->op != GGML_OP_GET_ROWS || kept_rows->src[1] != kept || fill == nullptr ||
        fill->op != GGML_OP_FILL || ggml_get_op_params_f32(fill, 0) != -INFINITY || by_group == nullptr ||
        by_group->op != GGML_OP_RESHAPE || kept_rows->src[0] != by_group || kept_order == nullptr) {
        return false;
    }
    const int64_t per = by_group->ne[0], groups = by_group->ne[1], tokens = by_group->ne[2];
    // the group scores [G, T]: RESHAPE(SUM_ROWS(RESHAPE(GET_ROWS(RESHAPE(by_group, [1, per, G, T]), VIEW(ARGSORT(by_group), 2)))))
    ggml_tensor * scores_2d = kept_order->src[0];
    ggml_tensor * sum = scores_2d != nullptr && scores_2d->op == GGML_OP_RESHAPE ? scores_2d->src[0] : nullptr;
    ggml_tensor * pair_rows = sum != nullptr && sum->op == GGML_OP_SUM_ROWS ? sum->src[0] : nullptr;
    ggml_tensor * pairs = pair_rows != nullptr && pair_rows->op == GGML_OP_RESHAPE ? pair_rows->src[0] : nullptr;
    ggml_tensor * column = pairs != nullptr && pairs->op == GGML_OP_GET_ROWS ? pairs->src[0] : nullptr;
    ggml_tensor * top2 = pairs != nullptr ? pairs->src[1] : nullptr;
    ggml_tensor * top2_order = prefix_of(top2);
    if (scores_2d == nullptr || scores_2d->ne[0] != groups || scores_2d->ne[1] != tokens || pair_rows == nullptr ||
        pair_rows->ne[0] != 2 || column == nullptr || column->op != GGML_OP_RESHAPE || column->src[0] != by_group ||
        column->ne[0] != 1 || top2_order == nullptr || top2_order->src[0] != by_group || top2->ne[0] != 2 || per < 2 ||
        by_group->src[0] == nullptr || masked->ne[0] != per * groups || masked->ne[1] != tokens) {
        return false;
    }
    head.groups = groups;
    head.groups_used = kept->ne[0];
    head.group_nodes = {masked, set, kept_rows, kept, kept_order, fill, by_group, scores_2d, sum, pair_rows, pairs, column,
                        top2, top2_order};
    *scores = by_group->src[0];
    return true;
}

inline std::optional<ggml_metalium_topk_moe_head> ggml_metalium_topk_moe_match_head(ggml_tensor * argsort)
{
    if (argsort == nullptr || argsort->op != GGML_OP_ARGSORT || argsort->type != GGML_TYPE_I32 ||
        ggml_get_op_params_i32(argsort, 0) != GGML_SORT_ORDER_DESC || argsort->src[0] == nullptr) {
        return std::nullopt;
    }
    ggml_metalium_topk_moe_head head;
    head.argsort = argsort;
    ggml_tensor * sel = argsort->src[0];
    const int64_t experts = sel->ne[0];
    if (sel->type != GGML_TYPE_F32 || sel->ne[2] != 1 || sel->ne[3] != 1 || !ggml_is_contiguous(sel)) {
        return std::nullopt;
    }
    if (ggml_tensor * scores = nullptr; ggml_metalium_topk_moe_match_groups(sel, head, &scores)) {
        if (scores->type != GGML_TYPE_F32 || !ggml_are_same_shape(scores, sel) || !ggml_is_contiguous(scores)) {
            return std::nullopt;
        }
        sel = scores;
    }
    ggml_tensor * probs = sel;
    if (sel->op == GGML_OP_ADD && sel->src[0] != nullptr && sel->src[1] != nullptr && ggml_are_same_shape(sel->src[0], sel) &&
        sel->src[1]->type == GGML_TYPE_F32 && sel->src[1]->ne[0] == experts && ggml_nelements(sel->src[1]) == experts) {
        head.sel_add = sel;
        head.bias = sel->src[1];
        probs = sel->src[0];
    }
    head.probs = probs;
    if (ggml_metalium_topk_moe_plain_softmax(probs)) {
        head.gate = ggml_metalium_topk_moe_gate::softmax;
        head.logits = probs->src[0];
    } else if (probs->op == GGML_OP_UNARY && ggml_get_unary_op(probs) == GGML_UNARY_OP_SIGMOID) {
        head.gate = ggml_metalium_topk_moe_gate::sigmoid;
        head.logits = probs->src[0];
    } else if (probs->op == GGML_OP_SQRT && probs->src[0] != nullptr && probs->src[0]->op == GGML_OP_UNARY &&
               ggml_get_unary_op(probs->src[0]) == GGML_UNARY_OP_SOFTPLUS) {
        head.gate = ggml_metalium_topk_moe_gate::sqrt_softplus;
        head.softplus = probs->src[0];
        head.logits = head.softplus->src[0];
    } else {
        head.logits = probs;
    }
    const ggml_tensor * logits = head.logits;
    if (logits == nullptr || logits->type != GGML_TYPE_F32 || !ggml_are_same_shape(logits, sel) || !ggml_is_contiguous(logits)) {
        return std::nullopt;
    }
    return head;
}

struct ggml_metalium_topk_moe_site {
    ggml_metalium_topk_moe_head head;
    ggml_tensor * ids     = nullptr;   // the k-column prefix view of the ARGSORT
    ggml_tensor * weights = nullptr;   // the last computing node of the weights, which the program writes
    std::vector<ggml_tensor *> inner;  // the nodes between, made inert
    bool weight_softmax = false;
    bool norm = false;
    bool norm_add = false;             // w / (sum + clamp_min) (SCALE(sum, 1, eps)), else w / max(sum, clamp_min)
    float clamp_min = 0.0f;
    bool scaled = false;
    float scale = 1.0f;
    int64_t experts = 0;
    int64_t k = 0;
    int64_t tokens = 0;
};

// The router at `argsort`. `uses(t)`: the readers of t in the whole graph; `readers(t)`: its readers in this split (a
// view reads its source). Every inner node is read by the site's nodes alone, in this split, and is no graph output.
template <typename Uses, typename Readers>
inline std::optional<ggml_metalium_topk_moe_site> ggml_metalium_topk_moe_match(ggml_tensor * argsort, Uses && uses, Readers && readers)
{
    std::optional<ggml_metalium_topk_moe_head> head = ggml_metalium_topk_moe_match_head(argsort);
    if (!head) {
        return std::nullopt;
    }
    // a groups' top-2 ARGSORT (its scores -> FILL -> SET_ROWS -> RESHAPE -> the router's ARGSORT) is that router's
    const auto none = std::vector<ggml_tensor *>{};
    const auto each = [&](const ggml_tensor * t) -> const std::vector<ggml_tensor *> & {
        const std::vector<ggml_tensor *> * r = readers(t);
        return r != nullptr ? *r : none;
    };
    for (ggml_tensor * fill : each(argsort->src[0])) {
        for (ggml_tensor * set : fill->op == GGML_OP_FILL ? each(fill) : none) {
            for (ggml_tensor * masked : set->op == GGML_OP_SET_ROWS && set->src[2] == fill ? each(set) : none) {
                for (ggml_tensor * outer : masked->op == GGML_OP_RESHAPE ? each(masked) : none) {
                    std::optional<ggml_metalium_topk_moe_head> enclosing = ggml_metalium_topk_moe_match_head(outer);
                    if (enclosing && std::find(enclosing->group_nodes.begin(), enclosing->group_nodes.end(), argsort) !=
                                         enclosing->group_nodes.end()) {
                        return std::nullopt;
                    }
                }
            }
        }
    }
    ggml_metalium_topk_moe_site site;
    site.head = *head;
    site.experts = argsort->ne[0];
    site.tokens = argsort->ne[1];
    // the one reader of the order: its k-column prefix view
    const std::vector<ggml_tensor *> * order_readers = readers(argsort);
    if (order_readers == nullptr || order_readers->size() != 1 || uses(argsort) != 1 ||
        !ggml_metalium_is_row_prefix_view((*order_readers)[0], argsort)) {
        return std::nullopt;
    }
    site.ids = (*order_readers)[0];
    site.k = site.ids->ne[0];
    // the one-column gather of the probabilities by the ids
    ggml_tensor * gather = nullptr;
    const std::vector<ggml_tensor *> * id_readers = readers(site.ids);
    for (size_t i = 0; id_readers != nullptr && i < id_readers->size(); i++) {
        ggml_tensor * g = (*id_readers)[i];
        const ggml_tensor * table = g->src[0];
        if (g->op == GGML_OP_GET_ROWS && g->src[1] == site.ids && g->type == GGML_TYPE_F32 && table != nullptr &&
            table->op == GGML_OP_RESHAPE && table->src[0] == head->probs && table->ne[0] == 1 &&
            table->ne[1] == site.experts && table->ne[2] == site.tokens && table->ne[3] == 1) {
            gather = g;
            break;
        }
    }
    if (gather == nullptr) {
        return std::nullopt;
    }
    if (head->sel_add != nullptr) {
        site.inner.push_back(head->sel_add);
    }
    if (head->gate != ggml_metalium_topk_moe_gate::identity) {
        site.inner.push_back(head->probs);
    }
    if (head->softplus != nullptr) {
        site.inner.push_back(head->softplus);
    }
    site.inner.insert(site.inner.end(), head->group_nodes.begin(), head->group_nodes.end());
    if (head->groups > 1 && site.k > head->groups_used * (site.experts / head->groups)) {
        return std::nullopt;   // the kept groups hold fewer experts than the pick
    }
    site.inner.push_back(gather->src[0]);
    // the one reader of t in this split and the graph
    const auto sole_reader = [&](const ggml_tensor * t) -> ggml_tensor * {
        const std::vector<ggml_tensor *> * r = readers(t);
        return r != nullptr && r->size() == 1 && uses(t) == 1 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 ? (*r)[0] : nullptr;
    };
    const auto is_2d = [&](const ggml_tensor * t, const ggml_tensor * from) {
        return t != nullptr && t->op == GGML_OP_RESHAPE && t->src[0] == from && t->ne[0] == site.k && t->ne[1] == site.tokens &&
            t->ne[2] == 1 && t->ne[3] == 1;
    };
    const auto is_3d = [&](const ggml_tensor * t, const ggml_tensor * from) {
        return t != nullptr && t->op == GGML_OP_RESHAPE && t->src[0] == from && t->ne[0] == 1 && t->ne[1] == site.k &&
            t->ne[2] == site.tokens && t->ne[3] == 1;
    };
    // `last` the weights' last computing node, `out` the tensor its readers take ([1, k, T]: last or its reshape)
    ggml_tensor * last = gather;
    ggml_tensor * out = gather;
    std::vector<ggml_tensor *> stage;
    const auto take = [&](ggml_tensor * new_last, ggml_tensor * new_out) {
        site.inner.push_back(last);
        if (out != last) {
            site.inner.push_back(out);
        }
        site.inner.insert(site.inner.end(), stage.begin(), stage.end());
        stage.clear();
        last = new_last;
        out = new_out;
    };
    // the softmax over the k weights
    if (ggml_tensor * r2 = sole_reader(out); is_2d(r2, out)) {
        ggml_tensor * sm = sole_reader(r2);
        ggml_tensor * r3 = sm != nullptr ? sole_reader(sm) : nullptr;
        if (ggml_metalium_topk_moe_plain_softmax(sm) && sm->src[0] == r2 && is_3d(r3, sm)) {
            stage = {r2};
            take(sm, r3);
            site.weight_softmax = true;
        }
    }
    // the normalization: r2 read by its SUM_ROWS and the DIV, the sum by its CLAMP (or SCALE), that by the DIV
    {
        ggml_tensor * r2 = sole_reader(out);
        const std::vector<ggml_tensor *> * r2_readers = is_2d(r2, out) ? readers(r2) : nullptr;
        if (r2_readers != nullptr && r2_readers->size() == 2 && uses(r2) == 2 && (r2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            ggml_tensor * sum = (*r2_readers)[0]->op == GGML_OP_SUM_ROWS ? (*r2_readers)[0] : (*r2_readers)[1];
            ggml_tensor * div = sum == (*r2_readers)[0] ? (*r2_readers)[1] : (*r2_readers)[0];
            ggml_tensor * clamp = sum->op == GGML_OP_SUM_ROWS && sum->src[0] == r2 ? sole_reader(sum) : nullptr;
            ggml_tensor * r3 = div->op == GGML_OP_DIV ? sole_reader(div) : nullptr;
            const bool clamped = clamp != nullptr && clamp->op == GGML_OP_CLAMP &&
                std::isinf(ggml_get_op_params_f32(clamp, 1)) && ggml_get_op_params_f32(clamp, 1) > 0.0f;
            // SCALE(sum, 1, eps): build_moe_ffn's w / (sum + eps)
            const bool added = clamp != nullptr && clamp->op == GGML_OP_SCALE && ggml_get_op_params_f32(clamp, 0) == 1.0f &&
                ggml_get_op_params_f32(clamp, 1) > 0.0f && std::isfinite(ggml_get_op_params_f32(clamp, 1));
            if ((clamped || added) && clamp->src[0] == sum && sole_reader(clamp) == div &&
                div->src[0] == r2 && div->src[1] == clamp && is_3d(r3, div)) {
                site.clamp_min = ggml_get_op_params_f32(clamp, clamped ? 0 : 1);
                site.norm_add = added;
                stage = {r2, sum, clamp};
                take(div, r3);
                site.norm = true;
            }
        }
    }
    // the scale
    if (ggml_tensor * sc = sole_reader(out); sc != nullptr && sc->op == GGML_OP_SCALE && sc->src[0] == out &&
        ggml_get_op_params_f32(sc, 1) == 0.0f) {
        site.scale = ggml_get_op_params_f32(sc, 0);
        site.scaled = true;
        take(sc, sc);
    }
    site.weights = last;
    // every inner node is read by the site alone: the members, the root and the weights' node
    std::unordered_set<const ggml_tensor *> members(site.inner.begin(), site.inner.end());
    members.insert(argsort);
    members.insert(site.weights);
    members.insert(site.ids);
    for (const ggml_tensor * node : site.inner) {
        if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return std::nullopt;
        }
        const std::vector<ggml_tensor *> * r = readers(node);
        int inside = 0;
        for (size_t i = 0; r != nullptr && i < r->size(); i++) {
            if (members.count((*r)[i]) == 0) {
                return std::nullopt;
            }
            inside++;
        }
        if (inside != uses(node)) {
            return std::nullopt;
        }
    }
    return site;
}
