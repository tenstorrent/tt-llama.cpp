// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <variant>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// The gated RMS norm of a chunked GDN core's head-major output, joined back to token rows (the gdn_gated_norm path):
//   out[t, h x S + c] = x[h, t, c] / sqrt(mean_c' x[h, t, c']^2 + eps) x gamma[c] x gate(z[t, h x S + c])
// gate SiLU, or the sigmoid where `sigmoid_gate`.
// x [1, H, T, S] FLOAT32, z and out [1, 1, T, H x S] (BFLOAT16 or FLOAT32), gamma [1, 1, 1, S]; TILE, DRAM interleaved; T and
// S multiples of 32. A unit is one head of one tile row of tokens: the reader holds its S / 32 x and z tiles in L1, the
// compute sums the squares in the FP32 destination (SFPU), reduces the rows, takes rsqrt(sum / S + eps), then per tile
// multiplies by gamma's row 0, by that column and by gate(z) and packs once into the token rows. The addresses are runtime
// arguments.
namespace ttggml {
using namespace ttnn;

namespace gdn_gated_norm_device {

struct operation_attributes_t {
    float eps;
    tt::tt_metal::DataType out_dtype;
    bool sigmoid_gate;
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& z;
    const Tensor& gamma;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct GdnGatedNormProgramFactory {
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

struct GdnGatedNormDeviceOperation {
    using operation_attributes_t = gdn_gated_norm_device::operation_attributes_t;
    using tensor_args_t          = gdn_gated_norm_device::tensor_args_t;
    using spec_return_value_t    = gdn_gated_norm_device::spec_return_value_t;
    using tensor_return_value_t  = gdn_gated_norm_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::GdnGatedNormProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace gdn_gated_norm_device

// Why x, z and gamma are not operands gdn_gated_norm takes, or nullptr where they are.
const char * gdn_gated_norm_operand_refusal(const Tensor& x, const Tensor& z, const Tensor& gamma);

// The token rows [1, 1, T, H x S] in `out_dtype` (BFLOAT16 or FLOAT32).
ttnn::Tensor gdn_gated_norm(const Tensor& x, const Tensor& z, const Tensor& gamma, float eps, tt::tt_metal::DataType out_dtype,
                            bool sigmoid_gate = false);

} // namespace ttggml
