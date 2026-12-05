// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>

// The two device programs of the expert-groups form of a multi-token MUL_MAT_ID (ggml_metalium_mul_mat_id_groups_geometry).
// Both are data movement only, so a captured trace replays them over the ids and rows of the current pass.
namespace ttggml {

// The plan of the pairs (t, q) of the ids `picks` ([1, 1, T, k] UINT16 TILE, an id at or past `experts` read as
// experts - 1), as ggml_metalium_mul_mat_id_groups_plan_of writes it at `height` h: [0] the row of every pair, UINT32
// [1, 1, 1, T k] ROW_MAJOR; [1] the expert of every batch of h groups, `groups` = calls x per_call, UINT16
// [1, 1, calls, per_call / h] ROW_MAJOR, row c the id stick of call c; where `map_rows_per_core` is nonzero, [2] the
// map of every group row's pair, UINT32 [1, 1, 1, groups 32] ROW_MAJOR, 0xFFFFFFFF where no pair takes the row.
// `cores`, `pairs_per_core` and `map_rows_per_core` are the split of ggml_metalium_mul_mat_id_groups_split_for and
// ggml_metalium_mul_mat_id_groups_map_rows_for.
std::vector<ttnn::Tensor> plan_expert_groups(const ttnn::Tensor & picks, uint32_t experts, uint32_t calls, uint32_t per_call,
                                             uint32_t cores, uint32_t pairs_per_core, uint32_t map_rows_per_core = 0,
                                             uint32_t height = 1);

// Copies a call's product rows into the pairs' order between two ROW_MAJOR tensors of one row size, one page a row:
// for the pairs p whose row r = pair_rows[p] lies in [first, first + count), `dst` row p takes `src` row r - first.
// Rows no pair names are left as they are. Writes into `dst` and returns it. `cores` and `pairs_per_core` split the
// pairs as the plan does; `relay` row pages in each half of the relay.
ttnn::Tensor copy_expert_rows(const ttnn::Tensor & src, const ttnn::Tensor & pair_rows, const ttnn::Tensor & dst,
                              uint32_t first, uint32_t count, uint32_t cores, uint32_t pairs_per_core, uint32_t relay);

// Tiles rows of `src` (ROW_MAJOR, a page a row, BFLOAT16 or FLOAT32, width a tile multiple) into a new TILE tensor of
// `shape` (rank 4, last dim the source width, the rows of the others a multiple of 32). gather: output row r takes
// source row p / divisor of the pair p whose row pair_rows[p] (UINT32 [1, 1, 1, pairs] ROW_MAJOR, `bound` = pairs) is
// first + r, zeros where no pair names it; identity: row r takes source row first + r below `bound`, zeros past it
// (`pair_rows` is not read). `cores`, `items_per_core`, `block_tiles` and `buffers` are the split of
// ggml_metalium_rows_tilize_split_for.
// `scan`: each core finds its rows' pairs by reading all of pair_rows, stores the zero rows itself and waits for each
// block's writes. `map`: a gather's `pair_rows` is the plan's map (plan_expert_groups [2]: output row r takes source
// row map[first + r] / divisor, zeros where it is 0xFFFFFFFF), each core reads its rows' entries once and each block's
// writes are flushed, not waited for.
enum class expert_rows_tilize_mode : uint32_t { gather, identity };
enum class expert_rows_tilize_program : uint32_t { scan, map };
ttnn::Tensor tilize_expert_rows(const ttnn::Tensor & src, const ttnn::Tensor & pair_rows, expert_rows_tilize_mode mode,
                                uint32_t divisor, uint32_t first, uint32_t bound, const ttnn::Shape & shape, uint32_t cores,
                                uint32_t items_per_core, uint32_t block_tiles, uint32_t buffers,
                                expert_rows_tilize_program program = expert_rows_tilize_program::scan);

} // namespace ttggml
