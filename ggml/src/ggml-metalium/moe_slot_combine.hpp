// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>

#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>

// One token's weighted slot sum of a MoE layer as one program (kernels/moe_slot_combine_*.cpp):
//   out = sum_q w[q] f[q] rows[q]      with f[q] = table[index[q]] (the per-expert factor), or 1 without a factor
// rows: the k expert products, [1, 1, k, H] TILE (BFLOAT16 or FLOAT32, k <= 32, H a multiple of 32), only their first k
// rows read, or the slab form a one-token MUL_MAT_ID hands over, [1, k, 1, H] (slot q's row is row 0 of tile row q); w: a FLOAT32 or BFLOAT16 TILE vector of k entries ([1, 1, 1, k] or [1, 1, k, 1]); the factor as
// slot_gather.hpp takes it (a one-column table of at most 8 tiles and k 32-bit ids). Each core reads w (and the factor),
// forms the coefficient row (w diag(f) on the FPU, HiFi4, FLOAT32), then multiplies it by its rows tiles into an FP32
// destination and packs the [1, 1, 1, H] TILE result once in `dtype` (FLOAT32 or BFLOAT16). The FPU reads FLOAT32
// operands as TF32: the coefficients carry 11 significant bits.
namespace ttggml {

struct moe_slot_factor {
    ttnn::Tensor table;
    ttnn::Tensor index;
};

// Why moe_slot_combine does not take these operands, or nullptr.
const char * moe_slot_combine_refusal(const ttnn::Tensor & rows, const ttnn::Tensor & weights,
                                      const std::optional<moe_slot_factor> & factor, uint32_t k);

ttnn::Tensor moe_slot_combine(const ttnn::Tensor & rows, const ttnn::Tensor & weights,
                              const std::optional<moe_slot_factor> & factor, uint32_t k, tt::tt_metal::DataType dtype);

} // namespace ttggml
