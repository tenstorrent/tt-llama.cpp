// SPDX-License-Identifier: MIT

#pragma once

// Host-only view of the dense GGUF op's plan (gguf_linear.cpp), for tests without the tt-metal headers.

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ttggml {

// The dense op's (N tile, group) items per core in grid order on a grid_x x grid_y grid with the collector share on, and
// the index of its activation collector (lighter where the writer prepares the scale blocks).
std::vector<uint32_t> gguf_linear_dense_items(ggml_type type, int64_t n, int64_t k, uint32_t grid_x, uint32_t grid_y,
                                              size_t * collector);

}  // namespace ttggml
