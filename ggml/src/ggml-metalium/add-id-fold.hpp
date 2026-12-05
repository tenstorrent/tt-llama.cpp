// SPDX-License-Identifier: MIT

#pragma once

// An ADD_ID over its DRAM share (ggml_metalium_admits_add_id) whose bias the expert-groups matmul can take (moe_groups_bias):
// the MUL_MAT_ID adds the bias inside its matmul and the ADD_ID hands the rows on, so the tiled working set the share
// bounds is never made. Such a node stays on the device where every path the fold needs is on. Whether a node folds is
// settled at run time, so a kept node may still take the per-op lowering; the fold's own share bounds that case.

#include "ggml.h"
#include "compute-policy.hpp"
#include "moe-ffn.hpp"

#include <cstdint>

// The DRAM share of one device a kept node's per-op working set may take: room for the per-op lowering of a node whose
// bias does not fold after all. A GGML_METALIUM_ADD_ID_MAX_DRAM_FRACTION set below it lowers it to that value.
constexpr double ggml_metalium_add_id_fold_max_dram_fraction = 1.0 / 8;

struct ggml_metalium_add_id_fold_switches {
    ggml_metalium_arch_switch groups_bias  = ggml_metalium_arch_switch::arch_default;  // GGML_METALIUM_MOE_GROUPS_BIAS
    ggml_metalium_arch_switch groups       = ggml_metalium_arch_switch::arch_default;  // GGML_METALIUM_MUL_MAT_ID_GROUPS
    ggml_metalium_arch_switch glu_groups   = ggml_metalium_arch_switch::arch_default;  // GGML_METALIUM_MOE_GLU_GROUPS
    ggml_metalium_arch_switch combine      = ggml_metalium_arch_switch::arch_default;  // GGML_METALIUM_MOE_COMBINE
    ggml_metalium_arch_switch combine_rows = ggml_metalium_arch_switch::arch_default;  // GGML_METALIUM_MOE_COMBINE_ROWS
};

// Why ADD_ID `node` keeps the DRAM share of its per-op lowering, nullptr where it stays on the device under the fold: a
// multi-token biased projection (its readers are the compiler's to check) of an expert of whole tiles that does not fold
// its K, the fold, the expert-groups form and one reader that takes the rows (the GLU on the groups' tiles, or the
// weighted slot sum over rows in pair order) on, and its per-op working set within `max_dram_fraction` of `dram_bytes`.
inline const char * ggml_metalium_add_id_fold_refusal(const ggml_tensor * node, uint64_t element_bytes, uint64_t dram_bytes,
                                                      const ggml_metalium_add_id_fold_switches & switches,
                                                      const ggml_metalium_admission & admission,
                                                      double max_dram_fraction = ggml_metalium_add_id_fold_max_dram_fraction)
{
    const auto projection = ggml_metalium_moe_match_bias_projection(const_cast<ggml_tensor *>(node),
                                                                    [](const ggml_tensor *) { return 1; });
    if (!projection || !ggml_metalium_admits_add_id(node, element_bytes, UINT64_MAX)) {
        return "it is not an expert projection's bias";
    }
    if (projection->matmul->ne[2] < 2) {
        return "one token";
    }
    const int64_t k = projection->matmul->src[0]->ne[0], n = projection->matmul->ne[0];
    if (ggml_metalium_sparse_matmul_k_fold(k, n) != 1) {
        return "its expert folds";
    }
    if (n % ggml_metalium_tile_side != 0 || k % ggml_metalium_tile_side != 0) {
        return "its expert stack is padded";
    }
    if (const char * reason = ggml_metalium_moe_groups_bias_refusal(switches.groups_bias, admission)) {
        return reason;
    }
    if (const char * reason = ggml_metalium_mul_mat_id_groups_refusal(switches.groups, admission)) {
        return reason;
    }
    const bool glu = ggml_metalium_moe_glu_groups_refusal(switches.glu_groups, admission) == nullptr;
    const bool rows = ggml_metalium_moe_combine_refusal(switches.combine, admission) == nullptr &&
                      ggml_metalium_moe_combine_rows_refusal(switches.combine_rows, admission) == nullptr;
    if (!glu && !rows) {
        return "no reader takes the rows the fold hands on";
    }
    if (ggml_metalium_add_id_working_set_bytes(node, element_bytes) >
        static_cast<uint64_t>(static_cast<double>(dram_bytes) * max_dram_fraction)) {
        return "its per-op working set is over the fold's share";
    }
    return nullptr;
}
