// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>

// The core split of hc_up_mix's output tiles (hc_up_mix.cpp). Output tile i is column-major (column i / rows, tile row
// i % rows); the tiles are cut into runs of `run_rows` tile rows of one column (run_rows divides rows), and core c of
// `cores` takes the runs [c x runs / cores, (c + 1) x runs / cores). A core reads the weight of every column its tiles
// touch, so the split's cost is taken as the most bytes a core reads: its tiles' x and its columns' weight.
struct ggml_metalium_hc_up_mix_split {
    uint32_t run_rows = 1;
    uint32_t max_tiles = 0;
    uint32_t max_columns = 0;
    uint64_t max_bytes = 0;   // the most bytes a core reads: its tiles' x tiles and its columns' weight
};

// Core c's output tiles [first, last) under runs of `run_rows` tile rows.
inline std::pair<uint32_t, uint32_t> ggml_metalium_hc_up_mix_run(uint32_t rows, uint32_t cols, uint32_t cores, uint32_t run_rows,
                                                                 uint32_t c) {
    const uint64_t runs = (uint64_t) rows / run_rows * cols;
    return {static_cast<uint32_t>(c * runs / cores * run_rows), static_cast<uint32_t>((c + 1) * runs / cores * run_rows)};
}

// `tile_bytes`: the x bytes an output tile reads (its hc stream tiles); `column_bytes`: the weight bytes of one column.
inline ggml_metalium_hc_up_mix_split ggml_metalium_hc_up_mix_split_of(uint32_t rows, uint32_t cols, uint32_t cores,
                                                                      uint32_t run_rows, uint64_t tile_bytes = 0,
                                                                      uint64_t column_bytes = 0) {
    ggml_metalium_hc_up_mix_split s{run_rows, 0, 0, 0};
    for (uint32_t c = 0; c < cores; ++c) {
        const auto [first, last] = ggml_metalium_hc_up_mix_run(rows, cols, cores, run_rows, c);
        if (last > first) {
            const uint32_t columns = (last - 1) / rows - first / rows + 1;
            s.max_tiles = std::max(s.max_tiles, last - first);
            s.max_columns = std::max(s.max_columns, columns);
            s.max_bytes = std::max(s.max_bytes, (last - first) * tile_bytes + columns * column_bytes);
        }
    }
    return s;
}

// The balanced split: of the run lengths that divide rows, the one whose busiest core reads the fewest bytes, then the
// shortest run. Single-tile runs (1, the plain split) are always a candidate, so the balanced split never makes the
// busiest core read more.
inline ggml_metalium_hc_up_mix_split ggml_metalium_hc_up_mix_balanced_split(uint32_t rows, uint32_t cols, uint32_t cores,
                                                                            uint64_t tile_bytes, uint64_t column_bytes) {
    ggml_metalium_hc_up_mix_split best = ggml_metalium_hc_up_mix_split_of(rows, cols, cores, 1, tile_bytes, column_bytes);
    for (uint32_t run_rows = 2; run_rows <= rows; ++run_rows) {
        if (rows % run_rows != 0) {
            continue;
        }
        const ggml_metalium_hc_up_mix_split s = ggml_metalium_hc_up_mix_split_of(rows, cols, cores, run_rows, tile_bytes, column_bytes);
        if (s.max_bytes < best.max_bytes) {
            best = s;
        }
    }
    return best;
}
