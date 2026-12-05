// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "ggml.h"

namespace ttggml {

// The K-blocked prefill form of gguf_linear_rows: units of (N tile, range of row blocks), mg ranges of the rows; a core
// takes nl consecutive N tiles of one range. Per M chunk of mc row blocks of its range and per K block of kb K tiles it
// decodes its block's tiles once and runs every row block of the chunk against them, summing fp32 partials in L1
// (packer L1 accumulation); the activation streams in chunks of `chunk` tiles.
// kpair > 0 (K-paired): K in two halves of ks tiles on the two halves of the grid's rows; each half is kpair blocks
// (rectangles of whole columns), each streamed its half of K by its own sender (its first core, no compute). Core i of
// half 1 is core i of half 0 one half lower and takes the same N tiles; each finishes the row blocks of its half's parity
// with the other's fp32 partials. kpair = 0: one sender (logical core 0, 0) streams all of K to the whole grid.
struct gguf_rows_kblk {
    uint32_t mg, nl, mc, kb, chunk;
    std::vector<std::array<uint32_t, 3>> units;  // per compute core: first N tile, N tiles, range
    uint32_t kpair = 0, ks = 0;
    std::vector<std::array<uint32_t, 2>> cores;   // K-paired, per compute core: logical x, y (half 0's, then half 1's)
    std::vector<uint32_t> block;                  // K-paired, per compute core: its block (half 1's after half 0's)
    std::vector<std::array<uint32_t, 4>> blocks;  // K-paired: logical x0, y0, x1, y1 (inclusive); the sender at x0, y0
};

// The K-blocked plan of a weight of this type and shape for `rows` row blocks on a gx x gy grid (no device: the plan's
// host test calls it); nullopt where the form does not fit.
std::optional<gguf_rows_kblk> gguf_linear_rows_kblk_plan(ggml_type type, uint32_t n, uint32_t k, uint32_t rows,
                                                         uint32_t gx, uint32_t gy, uint32_t kpair = 0);

}  // namespace ttggml
