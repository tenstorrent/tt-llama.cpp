// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>

#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>

// The weighted sum of a MoE layer's expert rows as one program (kernels/moe_rows_wsum_*.cpp):
//   out[t] = sum_q c[t, q] rows[q T + t] (+ term[t])
// over the k-major BFLOAT16 ROW_MAJOR rows [k, T, H] (one page a row, as ttnn::experimental::moe_compute writes them), the
// FLOAT32 coefficients [1, 1, T, k] TILE (k <= 32) and an optional [1, 1, T, H] TILE term (FLOAT32 or BFLOAT16), into a
// [1, 1, T, H] TILE tensor of `dtype` (FLOAT32 or BFLOAT16). Each core takes runs of (token tile row, column block): the
// reader gathers the 32 token rows of a block for every slot, the compute tilizes them and accumulates the k products
// diag(c[:, q]) x rows_q in an FP32 destination (HiFi4: a TF32 coefficient by a BFLOAT16 row, exact), adds the term there
// (unpacked to the destination as FP32) and rounds once to `dtype`. Token rows past T read as zeros; their coefficients
// are zero. The program is cached per shapes and dtypes.
namespace ttggml {

// The rows as the expert rows program leaves them: one row per routed (token, slot) in (expert, token) order, and the
// routing table (UINT16, one page) whose row tokens and row slots at these byte offsets name each row's (token, slot).
struct moe_rows_routing {
    ttnn::Tensor table;
    uint32_t row_tokens = 0;  // byte offset of the routed rows' tokens (u16 each)
    uint32_t row_slots = 0;   // byte offset of the routed rows' slots (u16 each)
};

ttnn::Tensor moe_rows_wsum(const ttnn::Tensor & rows, const ttnn::Tensor & coefficients, const std::optional<ttnn::Tensor> & term,
                           tt::tt_metal::DataType dtype, const std::optional<moe_rows_routing> & routing = std::nullopt);

} // namespace ttggml
