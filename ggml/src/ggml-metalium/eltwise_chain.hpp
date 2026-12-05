// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// A chain of elementwise ops over one output shape as one program (planned by the compiler's eltwise_chain pass): per
// output tile, each input's tile is loaded into a DEST register (copied, or broadcast from its first row, first column
// or first element where the input is 1 along that axis), the chain's SFPU unary, scalar and binary steps run on the
// registers in FLOAT32, and the result register is packed. The steps are generated source (`body`, a define of the
// compute kernel), so a chain is a program of its own in the program cache. Inputs are TILE, DRAM interleaved, BFLOAT16
// or FLOAT32, of the output's rank-4 shape or 1 along any axis; the output is TILE, DRAM interleaved.
namespace ttggml {
using namespace ttnn;

constexpr uint32_t eltwise_chain_max_inputs = 6;
constexpr uint32_t eltwise_chain_max_registers = 4;   // DEST tiles at FLOAT32 accumulation, half sync

namespace eltwise_chain_device {

struct operation_attributes_t {
    std::string body;          // the generated steps (kernels/eltwise_chain_compute.cpp, ELTWISE_CHAIN_BODY)
    uint32_t out_register = 0;
    tt::tt_metal::DataType out_dtype = tt::tt_metal::DataType::FLOAT32;
    ttnn::Shape out_shape;     // rank 4
};

struct tensor_args_t {
    std::vector<Tensor> inputs;
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct EltwiseChainProgramFactory {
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

struct EltwiseChainDeviceOperation {
    using operation_attributes_t = eltwise_chain_device::operation_attributes_t;
    using tensor_args_t = eltwise_chain_device::tensor_args_t;
    using spec_return_value_t = eltwise_chain_device::spec_return_value_t;
    using tensor_return_value_t = eltwise_chain_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::EltwiseChainProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    // Not the addresses: runtime arguments (override_runtime_arguments).
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace eltwise_chain_device

ttnn::Tensor eltwise_chain(const eltwise_chain_device::operation_attributes_t& attributes,
                           const eltwise_chain_device::tensor_args_t& tensors);

// A row reduction with its elementwise prologue and epilogue as one program (planned by the eltwise_chain pass): per tile
// row of x [B, H, W] (W at most row_reduce_chain_max_width_tiles tiles), each tile gets the `pre` steps (on register 0,
// x loaded from CB 0) and is packed FLOAT32; the row sums of those tiles (REDUCE_ROW, scaler 1.0) are packed to CB 2 and
// the `post` steps run on them (loaded from CB 2); the result [B, H, 1] holds the values in its first column. Columns of x
// past W in its last tile are zeroed before `pre`, so `pre` must map 0 to 0.
constexpr uint32_t row_reduce_chain_max_width_tiles = 16;

namespace row_reduce_chain_device {

struct operation_attributes_t {
    std::string pre;               // empty: x is reduced as read
    uint32_t pre_register = 0;
    std::string post;
    uint32_t post_register = 0;
    tt::tt_metal::DataType out_dtype = tt::tt_metal::DataType::FLOAT32;
    uint32_t width = 0;            // W, elements
};

struct tensor_args_t {
    const Tensor& x;               // rank 4, TILE, DRAM interleaved, BFLOAT16 or FLOAT32
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct RowReduceChainProgramFactory {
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

struct RowReduceChainDeviceOperation {
    using operation_attributes_t = row_reduce_chain_device::operation_attributes_t;
    using tensor_args_t = row_reduce_chain_device::tensor_args_t;
    using spec_return_value_t = row_reduce_chain_device::spec_return_value_t;
    using tensor_return_value_t = row_reduce_chain_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::RowReduceChainProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace row_reduce_chain_device

ttnn::Tensor row_reduce_chain(const row_reduce_chain_device::operation_attributes_t& attributes,
                              const row_reduce_chain_device::tensor_args_t& tensors);

} // namespace ttggml
