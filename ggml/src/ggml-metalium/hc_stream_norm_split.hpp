// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

#include "hc-stream-norm-split-plan.hpp"

// The RMS norm of hc streams held as token rows times each stream's weight row, spread over the grid by stream and column chunk:
//   out[t, s x n + c] = x[t, s x n + c] / sqrt(mean_c' x[t, s x n + c']^2 + eps) x gamma[s, c]
// x [1, 1, T, hc x n] (T a tile multiple of at most 32 tile rows) and gamma [1, 1, hc, n], BFLOAT16 or FLOAT32, TILE, DRAM
// interleaved; out like x. Stream s gets `group` cores; core k holds the stream's tile columns [col0, col0 + w) of every
// tile row: it sums squares per row (FP32 destination) and sends its row sums as one FP32 tile to the group's first core
// (root), which sums them, takes rsqrt(sum / n + eps) and sends the scales back; each core then multiplies its x tiles by
// gamma's row and the scale. The addresses are runtime arguments.
namespace ttggml {
using namespace ttnn;

namespace hc_stream_norm_split_device {

struct operation_attributes_t {
    uint32_t hc;
    float eps;
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& gamma;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct HcStreamNormSplitProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct HcStreamNormSplitDeviceOperation {
    using operation_attributes_t = hc_stream_norm_split_device::operation_attributes_t;
    using tensor_args_t          = hc_stream_norm_split_device::tensor_args_t;
    using spec_return_value_t    = hc_stream_norm_split_device::spec_return_value_t;
    using tensor_return_value_t  = hc_stream_norm_split_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::HcStreamNormSplitProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace hc_stream_norm_split_device

// Why x and gamma are not operands hc_stream_norm_split takes on their device's grid, or nullptr where they are.
const char * hc_stream_norm_split_operand_refusal(const Tensor& x, const Tensor& gamma, uint32_t hc);

ttnn::Tensor hc_stream_norm_split(const Tensor& x, const Tensor& gamma, uint32_t hc, float eps);

} // namespace ttggml
