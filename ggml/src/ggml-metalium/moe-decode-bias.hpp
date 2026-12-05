// SPDX-License-Identifier: MIT

#pragma once

// moe_decode_bias (GGML_METALIUM_MOE_DECODE_BIAS, tri-state over the moe_decode_bias path): a one-token expert projection
// with a per-expert bias,
//   ADD_ID(MUL_MAT_ID(stack [K, N, E], x, ids [k, 1]), bias [N, E], ids)
// whose ADD_ID alone reads the MUL_MAT_ID adds the bias inside the one-token indexed sparse matmul (its per-group bias:
// each group is one selected expert) and the ADD_ID hands the product on. The bias tiles are made once per bias and kept
// while the device's free DRAM stays above the runtime reserve and the planned graph peak; a write into the bias drops
// them. Under tensor parallel a stack split along N reads its own slice of the bias; a stack split along K (a partial
// sum) reads the bias on the first chip and zeros on the others (that partition kept the same way), and its sum is
// reduced after the ADD_ID (placement-plan.hpp), so the bias is added once. Without the switch, for a GGUF-stored stack,
// or where the projection takes another form, the ADD_ID adds the bias as before.

#include "ggml.h"
#include "compute-policy.hpp"
#include "moe-groups-bias.hpp"

#include <cstdint>
#include <optional>

// The switch as read once; any other value aborts.
inline ggml_metalium_arch_switch ggml_metalium_moe_decode_bias_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_MOE_DECODE_BIAS");
    return setting;
}

// Why a one-token bias stays a separate ADD_ID on this device under `switch_setting`, or nullptr. Reads without marking:
// the MUL_MAT_ID that adds the bias marks the path.
inline const char * ggml_metalium_moe_decode_bias_refusal(ggml_metalium_arch_switch switch_setting,
                                                          const ggml_metalium_admission & admission)
{
    return ggml_metalium_arch_switch_refusal(switch_setting, ggml_metalium_arch_path::moe_decode_bias, admission,
        "the one-token expert bias inside the sparse matmul is switched off (GGML_METALIUM_MOE_DECODE_BIAS=0)");
}

// `node` as a one-token biased projection whose MUL_MAT_ID nothing but the ADD_ID reads.
template <typename Readers>
inline std::optional<ggml_metalium_moe_bias_projection> ggml_metalium_moe_match_decode_bias(ggml_tensor * node,
                                                                                           const Readers & readers)
{
    std::optional<ggml_metalium_moe_bias_projection> projection = ggml_metalium_moe_match_bias_projection(node, readers);
    if (!projection || projection->matmul->src[2]->ne[1] != 1 || projection->matmul->ne[2] != 1) {
        return std::nullopt;
    }
    return projection;
}

// Whether a tensor-parallel plan carries a row-split one-token MUL_MAT_ID's partial sum through its bias ADD_ID `node`
// (the bias on one chip, the sum reduced after it), given the stack's whole-tile output and the local K the chip holds:
// the expert's output whole tiles (the bias tiles' width) and no K fold, as the device's fold needs.
inline bool ggml_metalium_moe_decode_bias_carries(const ggml_tensor * node, int64_t local_k)
{
    if (node == nullptr || node->op != GGML_OP_ADD_ID || node->src[0] == nullptr || node->src[0]->op != GGML_OP_MUL_MAT_ID ||
        node->src[2] == nullptr || node->src[2]->ne[1] != 1 || node->ne[2] != 1) {
        return false;
    }
    const int64_t n = node->src[0]->ne[0];
    return n % ggml_metalium_tile_side == 0 && node->src[1]->ne[0] == n && ggml_metalium_sparse_matmul_k_fold(local_k, n) == 1;
}
