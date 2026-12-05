// SPDX-License-Identifier: MIT

#pragma once

// A tensor-parallel partition in pieces (each chip's slice of every one of `pieces` equal pieces of the last dim) as one
// matmul by a per-chip selection matrix: a 0/1 matrix [C, C / chips], chip c's columns picking its slice of each piece.
// Each output column has exactly one 1, so with BFLOAT16 operands, the full fidelity and an FP32 destination the result
// is the input's values unchanged.

#include <ttnn/distributed/types.hpp>
#include <ttnn/tensor/tensor.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <tuple>

// The selection matrices a backend holds on its mesh, by C, piece count and mesh axis. They live with the backend's
// runtime and go back in its ordered teardown, while the mesh is open (as its traces do).
using metalium_tp_select_cache = std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::shared_ptr<ttnn::Tensor>>;

// The chip's slice of each piece along the last dim of `input` ([1, 1, R, C], TILE, BFLOAT16) on `axis` of its mesh, or
// nullopt where the form does not apply (another dtype, layout or rank; C not a whole number of pieces a chip; a matrix
// not yet in `cache` while `capturing`, whose upload a trace cannot record).
// `input` must be finite: each output is a 0/1-weighted sum over a whole input row, so one inf or NaN makes it NaN.
std::optional<ttnn::Tensor> metalium_tp_select_partition(metalium_tp_select_cache & cache, const ttnn::Tensor & input,
                                                         uint32_t pieces, uint32_t axis, bool capturing);
