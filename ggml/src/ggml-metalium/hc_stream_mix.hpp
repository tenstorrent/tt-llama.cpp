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

// The gated mix of hc streams held as token rows:
//   out[t, c] = scale x sum_s x[t, s x n + c] x sigmoid(gate[t, s x n + c])
// x and gate [1, 1, T, hc x n] of one dtype (BFLOAT16 or FLOAT32), TILE, DRAM interleaved, n a multiple of 32; out
// [1, 1, T, n] TILE in the output dtype. Per output tile the reader fetches the hc stream tiles of x and of the gate; the
// compute unpacks them to the FP32 destination, takes the sigmoid, the product and the running sum over the streams there
// (SFPU, FP32), applies the scale and packs once in the output's format. The addresses are runtime arguments.
namespace ttggml {
using namespace ttnn;

namespace hc_stream_mix_device {

struct operation_attributes_t {
    uint32_t hc;
    float scale;
    tt::tt_metal::DataType output_dtype;
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& gate;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct HcStreamMixProgramFactory {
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

struct HcStreamMixDeviceOperation {
    using operation_attributes_t = hc_stream_mix_device::operation_attributes_t;
    using tensor_args_t          = hc_stream_mix_device::tensor_args_t;
    using spec_return_value_t    = hc_stream_mix_device::spec_return_value_t;
    using tensor_return_value_t  = hc_stream_mix_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::HcStreamMixProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace hc_stream_mix_device

// Why x and gate are not operands hc_stream_mix takes, or nullptr where they are.
const char * hc_stream_mix_operand_refusal(const Tensor& x, const Tensor& gate, uint32_t hc);

ttnn::Tensor hc_stream_mix(const Tensor& x, const Tensor& gate, uint32_t hc, float scale, tt::tt_metal::DataType output_dtype);

} // namespace ttggml
