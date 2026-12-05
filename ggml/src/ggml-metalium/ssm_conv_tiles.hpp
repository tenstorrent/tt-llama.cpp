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

// The causal depthwise conv of a multi-token SSM_CONV on token-major tiles, the SiLU optionally after it:
//   out[b, t, c] = act(sum_k w[k, c] x[b, t - (taps - 1) + k, c]),  the rows before t = 0 read from the history
// x [1, B, T, C] and history [1, B, taps - 1, C] BFLOAT16, w [1, 1, taps, C] BFLOAT16 (tap k in row k), all TILE and
// DRAM interleaved; 2 <= taps <= 4, C a multiple of 32; out [1, B, T, C] TILE in the output dtype, its rows past T zero.
// Per output tile the reader builds each tap's row-shifted tile in L1 from the tile and the one above it (the history at
// the first tile row), the compute multiplies it by the tap's row (FPU row broadcast at `fidelity`; HiFi4 is exact for
// BFLOAT16 operands) into the FP32 destination and sums the taps there in tap order (SFPU), replacing the composed
// FLOAT32 multiply-adds with their row-major window, slices, tilizes and intermediates.
// The addresses are runtime arguments.
namespace ttggml {
using namespace ttnn;

namespace ssm_conv_tiles_device {

struct operation_attributes_t {
    uint32_t taps;
    bool silu;
    tt::tt_metal::DataType output_dtype;
    tt::tt_metal::MathFidelity fidelity;
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& history;
    const Tensor& weights;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct SsmConvTilesProgramFactory {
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

struct SsmConvTilesDeviceOperation {
    using operation_attributes_t = ssm_conv_tiles_device::operation_attributes_t;
    using tensor_args_t          = ssm_conv_tiles_device::tensor_args_t;
    using spec_return_value_t    = ssm_conv_tiles_device::spec_return_value_t;
    using tensor_return_value_t  = ssm_conv_tiles_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::SsmConvTilesProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace ssm_conv_tiles_device

ttnn::Tensor ssm_conv_tiles(const Tensor& x, const Tensor& history, const Tensor& weights, uint32_t taps, bool silu,
                            tt::tt_metal::DataType output_dtype, tt::tt_metal::MathFidelity fidelity);

} // namespace ttggml
