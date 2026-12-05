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

// A depth mix at one token as one program: k states x [1, 1, k, W] (rows past k zero or finite), nq queries q [1, 1, nq, W]
// (a weight), out [1, 1, nq, W]:
//   r_i = 1 / sqrt(x_i.x_i / W + eps), p_ji = softmax_i(scale r_i x_i.q_j), out_j = sum_i p_ji r_i x_i
// which is mul_mat(cont(transpose(n)), soft_max_ext(mul_mat(n, q), scale)) with n = rms_norm(x, eps). The states are read
// once into L1, split by tile column over a group of cores: each core's partial S = X Q^T and G = X X^T go to the root core,
// which sums them and runs the softmax on one tile; the root sends C to every core and each core writes out = C X for its
// tile columns. k and nq at most 32, W a multiple of 32. GGML_METALIUM_DEPTH_MIX_CORES caps the group (default 12).
// In place (depth_mix_inplace): the k states come as k one-row tensors [1, 1, 1, W] (the CONCAT chain's operands) and each
// core assembles its state tiles itself: row 0 of each state's tiles (its two face rows) into row i, rows k.. zeroed.
namespace ttggml {
using namespace ttnn;

namespace depth_mix_device {

struct operation_attributes_t {
    float scale;
    float eps;
    tt::tt_metal::DataType out_dtype;
};

struct tensor_args_t {
    const Tensor& x;                 // the states [1, 1, k, W], or in place the first state
    const Tensor& q;
    std::vector<Tensor> states;      // in place: the k one-row states in row order; empty: x holds them
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct DepthMixProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        tt::tt_metal::KernelHandle compute;
        std::vector<tt::tt_metal::CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct DepthMixDeviceOperation {
    using operation_attributes_t = depth_mix_device::operation_attributes_t;
    using tensor_args_t          = depth_mix_device::tensor_args_t;
    using spec_return_value_t    = depth_mix_device::spec_return_value_t;
    using tensor_return_value_t  = depth_mix_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::DepthMixProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace depth_mix_device

// Why the operands are not ones depth_mix takes, or nullptr.
const char * depth_mix_operand_refusal(const Tensor& x, const Tensor& q);

ttnn::Tensor depth_mix(const Tensor& x, const Tensor& q, float scale, float eps, tt::tt_metal::DataType out_dtype);

inline constexpr size_t depth_mix_inplace_max_states = 16;
// Why the states (k one-row tensors) and queries are not ones depth_mix_inplace takes, or nullptr.
const char * depth_mix_inplace_refusal(const std::vector<Tensor>& states, const Tensor& q);
ttnn::Tensor depth_mix_inplace(const std::vector<Tensor>& states, const Tensor& q, float scale, float eps,
                               tt::tt_metal::DataType out_dtype);

} // namespace ttggml
