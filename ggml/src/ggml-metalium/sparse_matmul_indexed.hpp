// SPDX-License-Identifier: MIT

#pragma once

#include <optional>

#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/matmul/device/config/matmul_program_config_types.hpp>
#include <ttnn/tensor/tensor.hpp>

// ttnn::sparse_matmul in its indexed mode (indices given, B sparse) without the zero fill ttnn puts in front of every
// sparse_matmul: the indexed writer writes each of its num_active output slots whole, so the fill clears nothing.
// GGML_METALIUM_SPARSE_NO_FILL=0 runs ttnn::sparse_matmul as it is.
ttnn::Tensor metalium_indexed_sparse_matmul(const ttnn::Tensor & a, const ttnn::Tensor & stack, const ttnn::Tensor & sparsity,
    const ttnn::operations::matmul::MatmulProgramConfig & config, bool a_sparse, std::optional<tt::tt_metal::DataType> dtype,
    const ttnn::DeviceComputeKernelConfig & compute, const ttnn::Tensor & indices, const std::optional<ttnn::Tensor> & bias);
