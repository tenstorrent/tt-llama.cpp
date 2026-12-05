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

// Inkling 2's loop-controller gate input (norm-concat.hpp) as one program: out [1, 1, 1, 2W] = [rms_norm(a), rms_norm(b)],
// a and b [.., 1, W] (one row, W a multiple of 32), FLOAT32 or BFLOAT16 TILE, DRAM interleaved, of one dtype; the output of
// the same element size. Every core reads face 0 and face 1 of row 0 of each input tile as 64 B chunks (a on the reader,
// b on the writer), packed 64 B apart into chunk tiles (a BFLOAT16 chunk also holds the face's row 1, masked off), forms
// both factors on the FP32 destination (SFPU) and writes the chunks of its share of the output tiles back in place. The
// output's padding rows past row 1 are not written.
namespace ttggml {
using namespace ttnn;

namespace norm_concat_device {

struct operation_attributes_t {
    float eps_a;
    float eps_b;
    tt::tt_metal::DataType out_dtype;
    uint32_t rows;    // 2: [norm(a), norm(b)]; 1: norm(a) alone (b unread)
    bool weighted;    // the normed rows times w (one row of W, a's dtype)
};

struct tensor_args_t {
    const Tensor& a;
    const Tensor& b;   // a again where rows is 1
    const Tensor& w;   // a again where there is no weight
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct NormConcatProgramFactory {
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

struct NormConcatDeviceOperation {
    using operation_attributes_t = norm_concat_device::operation_attributes_t;
    using tensor_args_t          = norm_concat_device::tensor_args_t;
    using spec_return_value_t    = norm_concat_device::spec_return_value_t;
    using tensor_return_value_t  = norm_concat_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::NormConcatProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace norm_concat_device

// Why a and b are not operands norm_concat takes, or nullptr.
const char * norm_concat_operand_refusal(const Tensor& a, const Tensor& b);

ttnn::Tensor norm_concat(const Tensor& a, const Tensor& b, float eps_a, float eps_b, tt::tt_metal::DataType out_dtype);

// One row's RMS norm times a weight row in one program (the same program, one row): out [1, 1, 1, W] = rms_norm(x) * w.
// x and w one row of W each, of one dtype (FLOAT32 or BFLOAT16 TILE, DRAM interleaved). Why not, or nullptr:
const char * norm_row_operand_refusal(const Tensor& x, const Tensor& w);
ttnn::Tensor norm_row(const Tensor& x, const Tensor& w, float eps, tt::tt_metal::DataType out_dtype);

} // namespace ttggml

struct ggml_backend_metalium_context;
struct ggml_metalium_norm_concat_site;

// The fusion's run (compiler.cpp): the site's root written, through the program or per op.
void ggml_metalium_norm_concat_run(ggml_backend_metalium_context * ctx, const ggml_metalium_norm_concat_site & site);
