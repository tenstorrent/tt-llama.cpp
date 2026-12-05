// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <variant>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// The SITU expert activation (moe-situ.hpp) as one program over a fused gate_up product P [.., R, 2n]:
//   out[.., r, c] = tanh(g a) b sigmoid(g) (up_tanh ? tanh(u c') d : u),  g = P[.., r, c], u = P[.., r, n + c]
// P TILE, DRAM interleaved, BFLOAT16, BFLOAT8_B or FLOAT32, n a multiple of 32; out [.., R, n] TILE in out_dtype
// (BFLOAT16 or FLOAT32). A unit is one output tile: the reader reads its gate and up tiles, the compute forms the product
// in the FP32 destination (SFPU), the writer stores it. The addresses are runtime arguments.
// With `slab`, P is a one-token MUL_MAT_ID's product as the sparse matmul writes it, [1, k, 1, 2n] (one tile row a slot, row 0
// valid; k <= 32, BFLOAT16 or FLOAT32), and out the same form, [1, k, 1, n], each slot's tile rows past 0 zero: a unit is one
// tile column, the reader gathers the k slots' rows into the rows of one tile, the writer scatters them back.
namespace ttggml {
using namespace ttnn;

namespace moe_situ_device {

struct operation_attributes_t {
    float gate_in;
    float gate_out;
    bool up_tanh;
    float up_in;
    float up_out;
    tt::tt_metal::DataType out_dtype;
    bool slab = false;
};

struct tensor_args_t {
    const Tensor& product;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct MoeSituProgramFactory {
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

struct MoeSituDeviceOperation {
    using operation_attributes_t = moe_situ_device::operation_attributes_t;
    using tensor_args_t          = moe_situ_device::tensor_args_t;
    using spec_return_value_t    = moe_situ_device::spec_return_value_t;
    using tensor_return_value_t  = moe_situ_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::MoeSituProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace moe_situ_device

// Why P is not an operand moe_situ takes (in slab form with `slab`), or nullptr where it is.
const char * moe_situ_operand_refusal(const Tensor& product, bool slab = false);

// The activation [.., R, n] in `attributes.out_dtype`.
ttnn::Tensor moe_situ(const Tensor& product, const moe_situ_device::operation_attributes_t& attributes);

} // namespace ttggml

struct ggml_backend_metalium_context;
struct ggml_metalium_moe_situ_site;

// The fusion's run (compiler.cpp): the site's root written, through the program or per op.
void ggml_metalium_moe_situ_run(ggml_backend_metalium_context * ctx, const ggml_metalium_moe_situ_site & site);
