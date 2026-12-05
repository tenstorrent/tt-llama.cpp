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

// One token's gated hyper-connection mix from the streams and the flat gate row, as one program:
//   mixed[c] = scale x sum_s x[s, c] x sigmoid(gate[s x n + c])
// x [1, 1, hc, n] (stream s in row s of one tile row), gate [1, 1, 1, hc x n] (one row), BFLOAT16 or FLOAT32, TILE, DRAM
// interleaved; n a multiple of 32, hc at most 32. Out [1, 1, 1, n] in x's dtype. A rectangle of cores takes the tile columns,
// at most 3 a core; per column tile j a core reads x's tile and each stream's gate tile s x n / 32 + j, whose row 0 the reader
// lays out as row s of one tile. The sigmoid, the products, the column sum over the stream rows and the
// scale run on the SFPU in FP32.
namespace ttggml {
using namespace ttnn;

namespace hc_pre_rows_device {

struct operation_attributes_t {
    uint32_t hc;
    float scale;
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& gate;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

namespace program {

struct HcPreRowsProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct HcPreRowsDeviceOperation {
    using operation_attributes_t = hc_pre_rows_device::operation_attributes_t;
    using tensor_args_t          = hc_pre_rows_device::tensor_args_t;
    using spec_return_value_t    = hc_pre_rows_device::spec_return_value_t;
    using tensor_return_value_t  = hc_pre_rows_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::HcPreRowsProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace hc_pre_rows_device

// Why x and the gate row are not operands hc_pre_rows takes, or nullptr where they are.
const char * hc_pre_rows_operand_refusal(const Tensor& x, const Tensor& gate, uint32_t hc);

Tensor hc_pre_rows(const Tensor& x, const Tensor& gate, uint32_t hc, float scale);

} // namespace ttggml
