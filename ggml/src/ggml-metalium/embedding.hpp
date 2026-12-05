// SPDX-License-Identifier: MIT

#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>

namespace ttggml {
using namespace ttnn;

// Gathers rows of a canonical table (TT shape [1, 1, rows, table width], TILE, block-float, BFLOAT16 or FLOAT32) by a
// ROW_MAJOR UINT32 index vector [1, 1, 1, n] into the ggml-canonical result [1, 1, n, width] (BFLOAT16, TILE): id i
// reads table row first_row + i, columns [first_column, first_column + width), first_column a tile multiple. The
// window's tiles of one canonical tile row are streamed per id and cast on the compute engine, the row's intra-tile
// row is written to the result, so the table keeps the layout the matmuls read.
struct EmbeddingRowGather {
    static ttnn::Tensor invoke(const Tensor& table, const Tensor& index, uint32_t width, uint32_t first_row = 0,
                               uint32_t first_column = 0);
};
}
