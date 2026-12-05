// SPDX-License-Identifier: MIT

#pragma once

// moe_groups_bias (GGML_METALIUM_MOE_GROUPS_BIAS, tri-state over the moe_groups_bias path): an expert projection with a
// per-expert bias,
//   ADD_ID(MUL_MAT_ID(stack [K, N, E], x, ids), bias [N, E], ids)
// whose MUL_MAT_ID takes the expert-groups form and hands its rows on (moe_glu_groups' product tiles, moe_combine_rows'
// rows in pair order) adds the bias inside the indexed sparse matmul (its per-group bias: every row of a group is one
// expert's, so the group's bias row is the expert's). The ADD_ID then hands those rows on as they are. Without the
// switch, or where the projection takes another form, the ADD_ID adds the bias as before and its readers keep the
// per-op GLU and slot sum.

#include "ggml.h"
#include "compute-policy.hpp"

#include <cstdint>
#include <cstdlib>
#include <optional>

struct ggml_metalium_moe_bias_projection {
    ggml_tensor * bias_add = nullptr;   // the ADD_ID
    ggml_tensor * matmul   = nullptr;   // its MUL_MAT_ID
    ggml_tensor * bias     = nullptr;   // [N, E] F32
};

// The switch as read once; any other value aborts.
inline ggml_metalium_arch_switch ggml_metalium_moe_groups_bias_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_MOE_GROUPS_BIAS");
    return setting;
}

// Why the bias stays a separate ADD_ID on this device under `switch_setting`, or nullptr. Reads without marking: the
// MUL_MAT_ID that adds a bias inside its matmul marks the path.
inline const char * ggml_metalium_moe_groups_bias_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    return ggml_metalium_arch_switch_refusal(switch_setting, ggml_metalium_arch_path::moe_groups_bias, admission,
        "the expert bias inside the expert-groups matmul is switched off (GGML_METALIUM_MOE_GROUPS_BIAS=0)");
}

// `node` as a biased projection whose MUL_MAT_ID nothing but the ADD_ID reads (`readers(t)`: t's readers in the split).
// The bias rows need not be packed: a tensor-parallel shadow reads a split bias through a view of the chip's N over the
// leaf's whole row stride (its store holds the chip's rows).
template <typename Readers>
inline std::optional<ggml_metalium_moe_bias_projection> ggml_metalium_moe_match_bias_projection(ggml_tensor * node,
                                                                                               const Readers & readers)
{
    if (node == nullptr || node->op != GGML_OP_ADD_ID) {
        return std::nullopt;
    }
    ggml_tensor * matmul = node->src[0];
    ggml_tensor * bias = node->src[1];
    ggml_tensor * ids = node->src[2];
    if (matmul == nullptr || matmul->op != GGML_OP_MUL_MAT_ID || bias == nullptr || ids == nullptr || matmul->src[2] != ids ||
        matmul->src[0] == nullptr || matmul->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
        bias->type != GGML_TYPE_F32 || !ggml_is_contiguous_1(bias) || bias->ne[0] != matmul->ne[0] ||
        bias->ne[1] != matmul->src[0]->ne[2] || bias->ne[2] != 1 || bias->ne[3] != 1 || !ggml_are_same_shape(node, matmul) ||
        readers(matmul) != 1 || (matmul->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return std::nullopt;
    }
    return ggml_metalium_moe_bias_projection{node, matmul, bias};
}
