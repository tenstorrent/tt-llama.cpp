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

// Inkling 2's loop-controller tail (ctrl-tail.hpp) as one program over N output tiles (one row):
//   out = cur - tanh(gate w_f^T) cur + tanh(gate w_g^T) msg
// gate [.., 1, K], w_f / w_g [.., N, K] (ggml's order: the product reads them transposed), cur / msg [.., 1, N], all TILE,
// DRAM interleaved; out [1, 1, 1, N] TILE in out_dtype. Each core takes a run of output tiles: both K-tile products on the
// FPU into the FP32 destination, the tanh and the tail on the SFPU.
namespace ttggml {
using namespace ttnn;

namespace ctrl_tail_device {

struct operation_attributes_t {
    tt::tt_metal::DataType out_dtype;
};

struct tensor_args_t {
    const Tensor& gate;
    const Tensor& w_forget;
    const Tensor& w_gain;
    const Tensor& cur;
    const Tensor& msg;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct CtrlTailProgramFactory {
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

struct CtrlTailDeviceOperation {
    using operation_attributes_t = ctrl_tail_device::operation_attributes_t;
    using tensor_args_t          = ctrl_tail_device::tensor_args_t;
    using spec_return_value_t    = ctrl_tail_device::spec_return_value_t;
    using tensor_return_value_t  = ctrl_tail_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::CtrlTailProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace ctrl_tail_device

// Why the operands are not ones ctrl_tail takes, or nullptr.
const char * ctrl_tail_operand_refusal(const Tensor& gate, const Tensor& w_forget, const Tensor& w_gain, const Tensor& cur,
                                       const Tensor& msg);

ttnn::Tensor ctrl_tail(const Tensor& gate, const Tensor& w_forget, const Tensor& w_gain, const Tensor& cur, const Tensor& msg,
                       tt::tt_metal::DataType out_dtype);

} // namespace ttggml

struct ggml_backend_metalium_context;
struct ggml_metalium_ctrl_tail_site;

// The fusion's run (compiler.cpp CtrlTailLowering): the site's root written, through the program or per op.
void ggml_metalium_ctrl_tail_run(ggml_backend_metalium_context * ctx, const ggml_metalium_ctrl_tail_site & site);
