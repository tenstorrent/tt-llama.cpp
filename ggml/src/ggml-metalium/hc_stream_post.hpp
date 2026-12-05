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

// The identity-comb hyper-connection post over token rows:
//   out[t, s x n + c] = residual[t, s x n + c] + x[t, c] x w[t, s]
// x [1, 1, T, n] and w [1, 1, T, hc] BFLOAT16, residual [1, 1, T, hc x n] BFLOAT16 or FLOAT32, all TILE and DRAM
// interleaved, n a multiple of 32, hc at most 32; out like the residual. Per unit (a tile row, a tile column of n) the
// reader fetches the x tile and the hc residual tiles, and keeps w's stream columns of the tile row as column-broadcast
// tiles (column 0 of each); the compute takes each residual tile to the FP32 destination, the product x x w_s there (FPU
// column broadcast, exact for BFLOAT16 operands at HiFi4), adds them (SFPU, FP32) and packs once.
namespace ttggml {
using namespace ttnn;

namespace hc_stream_post_device {

struct operation_attributes_t {
    uint32_t hc;
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& weights;
    const Tensor& residual;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct HcStreamPostProgramFactory {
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

struct HcStreamPostDeviceOperation {
    using operation_attributes_t = hc_stream_post_device::operation_attributes_t;
    using tensor_args_t          = hc_stream_post_device::tensor_args_t;
    using spec_return_value_t    = hc_stream_post_device::spec_return_value_t;
    using tensor_return_value_t  = hc_stream_post_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::HcStreamPostProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace hc_stream_post_device

// Why x, the stream weights and the residual are not operands hc_stream_post takes, or nullptr where they are.
const char * hc_stream_post_operand_refusal(const Tensor& x, const Tensor& weights, const Tensor& residual, uint32_t hc);

ttnn::Tensor hc_stream_post(const Tensor& x, const Tensor& weights, const Tensor& residual, uint32_t hc);

} // namespace ttggml
