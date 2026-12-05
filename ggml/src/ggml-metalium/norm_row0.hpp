// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <optional>

#include <ttnn/tensor/tensor.hpp>

// The one-token decode RMS norm as one program (kernels/norm_row0_*.cpp), reading only row 0 of x's tiles.
//   row mode (heads 1):  out [1, 1, 1, D] = rms_norm(x[o, o + D)) * c * w, x one row
//   head mode (heads H): out [1, 1, H, D], row h = rms_norm(x[o + h * stride, o + h * stride + D)) * c * w, x one
//                        projection row
// Each core packs its face rows of row 0 (16 values each) densely into one tile, so the FP32 SFPU work is one tile a core.
// Row mode splits the row over a rectangle of cores that exchange their sums of squares by one multicast; head mode gives
// each head its own core. w is the norm's weight as one ROW_MAJOR row in x's dtype (norm_row0_weight), read with one read.
// The output's padding rows are written as zeros.
namespace ttggml {

struct norm_row0_args {
    uint32_t heads = 1;        // 1: row mode
    uint32_t head_dim = 0;     // D
    uint32_t head_offset = 0;  // the element of x's row where the row (head 0) starts
    uint32_t head_stride = 0;  // elements between consecutive heads' first values in x's row (head mode)
    float eps = 0.0f;
    float scale = 1.0f;
};

// Why norm_row0 does not take these operands, or nullptr.
const char * norm_row0_refusal(const ttnn::Tensor & x, const ttnn::Tensor * weight, const norm_row0_args & args,
                               const tt::tt_metal::MemoryConfig & output_memory_config);

// The weight [D] as norm_row0 reads it: one ROW_MAJOR DRAM row in `dtype`, made once a weight buffer and dtype; nullptr
// under a trace capture before it exists.
std::shared_ptr<ttnn::Tensor> norm_row0_weight(const ttnn::Tensor & weight, tt::tt_metal::DataType dtype);

ttnn::Tensor norm_row0(const ttnn::Tensor & x, const std::optional<ttnn::Tensor> & weight, const norm_row0_args & args,
                       const tt::tt_metal::MemoryConfig & output_memory_config);

}  // namespace ttggml
