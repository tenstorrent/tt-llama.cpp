// SPDX-License-Identifier: MIT

#pragma once

#include <ttnn/tensor/tensor.hpp>

// The one-row decode SWIGLU as one program (kernels/glu_row_*.cpp): out = up * silu(gate) for gate and up [1, 1, 1, N]
// BFLOAT16 TILE (N a multiple of 32) on the device, interleaved or width-sharded. Only row 0 of each tile is real: the reader
// reads row 0 of faces 0 and 1 (2 x 32 B a tile) into tiles zeroed first, the SiLU runs over the rows of faces 0 and 1 that
// hold row 0 (VectorMode::R) in an FP32 destination and the product with up on the SFPU in FP32 too, rounded to BFLOAT16 once
// (ttnn's binary program rounds the SiLU to BFLOAT16 before its BFLOAT16 multiply: two roundings; this is closer to the
// host's FP32 silu(g) u).
namespace ttggml {

// Why glu_row does not take these operands, or nullptr.
const char * glu_row_refusal(const ttnn::Tensor & gate, const ttnn::Tensor & up);

// The output in `output_memory_config` (interleaved, or width-sharded as an L1 handoff); operands interleaved or width-sharded
// are read through their accessors.
ttnn::Tensor glu_row_swiglu(const ttnn::Tensor & gate, const ttnn::Tensor & up, const tt::tt_metal::MemoryConfig & output_memory_config);

}  // namespace ttggml
