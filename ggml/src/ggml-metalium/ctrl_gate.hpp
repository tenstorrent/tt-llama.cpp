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

// Inkling 2's loop-controller gate (norm-concat.hpp ggml_metalium_match_ctrl_gate) as one program:
//   out [1, 1, 1, N] = [rms_norm(a), rms_norm(b)] w^T,   a, b [1, 1, 1, W], w [1, 1, N, 2 W] (N 32 or 64)
// written as r_a (a w_a^T) + r_b (b w_b^T) with r = 1 / sqrt(x.x / W + eps): a group of cores splits the W / 32 tile
// columns; each core forms its partial x.x (an FPU product's (0, 0)) and its partial products over its columns and stages
// row 0 of each partial tile in row k of the root's gather tiles; the root sums them (column reduce), forms both factors
// and writes the result. a and b FLOAT32 or BFLOAT16, w FLOAT32 or BFLOAT16, all TILE and DRAM interleaved.
// GGML_METALIUM_CTRL_GATE_CORES caps the group (default 12).
namespace ttggml {
using namespace ttnn;

namespace ctrl_gate_device {

struct operation_attributes_t {
    float eps_a;
    float eps_b;
    tt::tt_metal::DataType out_dtype;
};

struct tensor_args_t {
    const Tensor& a;
    const Tensor& b;
    const Tensor& w;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct CtrlGateProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        std::vector<tt::tt_metal::CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct CtrlGateDeviceOperation {
    using operation_attributes_t = ctrl_gate_device::operation_attributes_t;
    using tensor_args_t          = ctrl_gate_device::tensor_args_t;
    using spec_return_value_t    = ctrl_gate_device::spec_return_value_t;
    using tensor_return_value_t  = ctrl_gate_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::CtrlGateProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace ctrl_gate_device

// Why a, b and w are not operands ctrl_gate takes, or nullptr.
const char * ctrl_gate_operand_refusal(const Tensor& a, const Tensor& b, const Tensor& w);

ttnn::Tensor ctrl_gate(const Tensor& a, const Tensor& b, const Tensor& w, float eps_a, float eps_b,
                       tt::tt_metal::DataType out_dtype);

} // namespace ttggml

struct ggml_backend_metalium_context;
struct ggml_metalium_ctrl_gate_site;

// The fusion's run (compiler.cpp CtrlGateLowering): the site's root written, through the program or per op.
void ggml_metalium_ctrl_gate_run(ggml_backend_metalium_context * ctx, const ggml_metalium_ctrl_gate_site & site);
