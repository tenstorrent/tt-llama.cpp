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

// An attention output gated per element (heads-gate.hpp) as one program: out [1, 1, 1, H D] = row(heads) * sigmoid(gate),
// heads [.., H, D] (one tile row, a head a row), gate [.., 1, H D], FLOAT32 or BFLOAT16 TILE, DRAM interleaved, of one
// dtype; out in that dtype. Each core takes a run of output tiles: the reader reads each tile's two face rows of its head
// (64 B each) into row 0 of an x tile and the gate's tile, the compute multiplies x by the gate's sigmoid (SFPU, FP32
// destination). The output's padding rows are not meaningful.
namespace ttggml {
using namespace ttnn;

namespace heads_gate_device {

struct operation_attributes_t {
    uint32_t heads;   // H (the heads' logical rows)
};

struct tensor_args_t {
    const Tensor& heads;
    const Tensor& gate;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct HeadsGateProgramFactory {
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

struct HeadsGateDeviceOperation {
    using operation_attributes_t = heads_gate_device::operation_attributes_t;
    using tensor_args_t          = heads_gate_device::tensor_args_t;
    using spec_return_value_t    = heads_gate_device::spec_return_value_t;
    using tensor_return_value_t  = heads_gate_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::HeadsGateProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace heads_gate_device

// Why the operands are not ones heads_gate takes, or nullptr.
const char * heads_gate_operand_refusal(const Tensor& heads, const Tensor& gate);

ttnn::Tensor heads_gate(const Tensor& heads, const Tensor& gate);

} // namespace ttggml

struct ggml_backend_metalium_context;
struct ggml_metalium_heads_gate_site;

// The fusion's run (compiler.cpp HeadsGateLowering): the site's root written, through the program or per op.
void ggml_metalium_heads_gate_run(ggml_backend_metalium_context * ctx, const ggml_metalium_heads_gate_site & site);
