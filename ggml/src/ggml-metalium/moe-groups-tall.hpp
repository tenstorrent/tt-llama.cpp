// SPDX-License-Identifier: MIT

#pragma once

// moe_groups_tall (GGML_METALIUM_MOE_GROUPS_TALL, tri-state over the moe_groups_tall path): the expert-groups form of a
// multi-token MUL_MAT_ID (compute-policy.hpp ggml_metalium_mul_mat_id_groups_geometry) with tall groups: each expert's rows in A batches of
// 32 h rows (h tile rows) where its experts hold that many rows on average, so one call reads an expert's weight slice
// once for up to 32 h of its rows instead of once a 32-row group. Shape-keyed on the rows an expert, T k / E: h is the
// largest power of two at most min(T k / 32 E, ggml_metalium_sparse_matmul_rows_most), 1 below 64 rows an expert; and on
// the expert's weight slice: 1 below ggml_metalium_moe_groups_tall_min_slice_bytes, where a group's read is short and
// its compute, which an h-tile batch multiplies by h (padding rows included), bounds the call instead. The caller lowers h
// further where the sparse matmul's L1 does not hold an h-tile-high block.

#include "compute-policy.hpp"

#include <cstdint>
#include <cstdlib>

// The switch as read once; any other value aborts.
inline ggml_metalium_arch_switch ggml_metalium_moe_groups_tall_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_MOE_GROUPS_TALL");
    return setting;
}

// Why the expert groups stay one tile high on this device under `switch_setting`, or nullptr. Reads without marking: a
// node that runs a plan of tall groups marks the path.
inline const char * ggml_metalium_moe_groups_tall_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    return ggml_metalium_arch_switch_refusal(switch_setting, ggml_metalium_arch_path::moe_groups_tall, admission,
        "tall expert groups are switched off (GGML_METALIUM_MOE_GROUPS_TALL=0)");
}

// The smallest expert weight slice (one expert's [K, N] as stored on the chip, in bytes) whose groups go tall.
constexpr uint64_t ggml_metalium_moe_groups_tall_min_slice_bytes = 2ull << 20;

// The group height for T tokens of k slots over E experts of `slice_bytes` each: a power of two, 1 to
// ggml_metalium_sparse_matmul_rows_most.
inline uint32_t ggml_metalium_moe_groups_height_for(int64_t tokens, int64_t k, int64_t experts, uint64_t slice_bytes)
{
    if (tokens <= 0 || k <= 0 || experts <= 0 || slice_bytes < ggml_metalium_moe_groups_tall_min_slice_bytes) {
        return 1;
    }
    const uint64_t per_expert = static_cast<uint64_t>(tokens) * static_cast<uint64_t>(k) / static_cast<uint64_t>(experts);
    uint32_t height = 1;
    while (height * 2 <= ggml_metalium_sparse_matmul_rows_most &&
           per_expert >= static_cast<uint64_t>(height) * 2 * ggml_metalium_tile_side) {
        height *= 2;
    }
    return height;
}
