// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <variant>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// The one-token conv window of a recurrent layer as one program (decided by ggml_metalium_plan_ssm_conv_step): per channel
// c of C, with the window w = (h_0 .. h_{K-1}, x_c) of K = taps - 1 history values and the token,
//   out[c] = act(sum_k bf16(w_k) kernel[k, c] [+ bias[c]]),  act SiLU or none,
// in FLOAT32 on the SFPU in tap order, and the window rolled in place: the history becomes (h_1 .. h_{K-1}, x_c), each
// value rounded to BFLOAT16 as the composed chain's BFLOAT16 window holds it. The history is K C values of a one-row
// store's row fold [1, rows, D / 32, 32] FLOAT32, from element `segment` of row `store_row` (k fastest, ggml's order);
// x, the kernel ([taps, C], tap fastest), the bias and the dynamic taps are read where they live (a device tensor and the first element in
// its flat order). The output is [1, 1, 1, C] FLOAT32. The addresses and store_row are runtime arguments, so a trace
// replays the program over a store at a fixed address.
namespace ttggml {
using namespace ttnn;

namespace ssm_conv_step_device {

enum operand_index : uint32_t { operand_x, operand_kernel, operand_bias, operand_dyn, operand_count };

struct operation_attributes_t {
    uint32_t taps;
    uint32_t channels;
    bool bias;
    bool silu;
    std::array<uint32_t, operand_count> first;   // each operand's first element in its tensor's flat order
    uint32_t segment;                            // the history's first element in a store row
    uint32_t store_row;                          // a runtime argument
    // Inkling 2's convolution (inkling2.cpp convolve): per-head dynamic taps, the token added back and a scale:
    //   out[c] = (sum_k w_k kernel[k, c] + sum_lag w_{K - lag} dyn[lag + taps h(c)] + x_c) scale,  h(c) = c / (C / dyn_heads)
    uint32_t dyn_heads = 0;                      // 0: no dynamic taps
    bool residual = false;
    float scale = 1.0f;
    bool out_bf16 = false;                       // the output BFLOAT16 (rounded once), else FLOAT32
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& kernel;
    const Tensor& bias;    // the kernel again where there is no bias (never read)
    const Tensor& store;   // the store's row fold, read and written in place
    const Tensor& dyn;     // the dynamic taps [taps dyn_heads], or the kernel again (never read)
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct SsmConvStepProgramFactory {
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

struct SsmConvStepDeviceOperation {
    using operation_attributes_t = ssm_conv_step_device::operation_attributes_t;
    using tensor_args_t = ssm_conv_step_device::tensor_args_t;
    using spec_return_value_t = ssm_conv_step_device::spec_return_value_t;
    using tensor_return_value_t = ssm_conv_step_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::SsmConvStepProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    // Not the addresses or store_row: runtime arguments (override_runtime_arguments).
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace ssm_conv_step_device

ttnn::Tensor ssm_conv_step(const ssm_conv_step_device::operation_attributes_t& attributes,
                           const ssm_conv_step_device::tensor_args_t& tensors);

} // namespace ttggml
