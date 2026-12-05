// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <tuple>
#include <variant>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// The RMS norm of hc streams held as token rows, times each stream's own weight row:
//   out[t, s x n + c] = x[t, s x n + c] / sqrt(mean_c' x[t, s x n + c']^2 + eps) x gamma[s, c]
// x [1, 1, T, hc x n] (T a tile multiple) and gamma [1, 1, hc, n] (stream s in row s), each BFLOAT16 or FLOAT32, TILE and
// DRAM interleaved, n a multiple of 32; out like x. A unit is one stream of one tile row of tokens: the reader holds its
// n / 32 x tiles in L1, the compute sums their squares in the FP32 destination (SFPU), reduces the rows, takes
// rsqrt(sum / n + eps), then per tile multiplies by gamma's row s (FPU row broadcast for BFLOAT16 operands, exact at
// HiFi4; SFPU otherwise) and by that column (SFPU column broadcast, FP32) and packs once. The addresses are runtime arguments.
namespace ttggml {
using namespace ttnn;

namespace hc_stream_norm_device {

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

struct HcStreamNormProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        tt::tt_metal::CoreRangeSet all_cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct HcStreamNormDeviceOperation {
    using operation_attributes_t = hc_stream_norm_device::operation_attributes_t;
    using tensor_args_t          = hc_stream_norm_device::tensor_args_t;
    using spec_return_value_t    = hc_stream_norm_device::spec_return_value_t;
    using tensor_return_value_t  = hc_stream_norm_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::HcStreamNormProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace hc_stream_norm_device

// Why x and gamma are not operands hc_stream_norm takes, or nullptr where they are.
const char * hc_stream_norm_operand_refusal(const Tensor& x, const Tensor& gamma, uint32_t hc);

ttnn::Tensor hc_stream_norm(const Tensor& x, const Tensor& gamma, uint32_t hc, float eps);

} // namespace ttggml
