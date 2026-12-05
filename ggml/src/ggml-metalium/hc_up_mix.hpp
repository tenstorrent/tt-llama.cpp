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

// The gated mix of hc streams held as token rows with its gate computed in the same program:
//   gate[t, j] = sum_k lo[t, k] x w[j, k]            (the up projection, w [hc x n, K])
//   out[t, c]  = scale x sum_s x[t, s x n + c] x sigmoid(gate[t, s x n + c])
// x [1, 1, T, hc x n] BFLOAT16 or FLOAT32, lo [1, 1, T, K] BFLOAT16, w [1, 1, hc x n, K] (BFLOAT16, BFLOAT8_B or
// BFLOAT4_B), all TILE, DRAM interleaved; out [1, 1, T, n] TILE in the output dtype. The gate never leaves the destination.
// Every core of the grid holds the output tiles of a contiguous run in column-major order (column j, then its tile rows),
// so it reads the weight of one to three columns once. lo is read once from DRAM by one core and multicast to every core a
// tile row at a time. Per output tile the compute accumulates the hc gate tiles of the column (one matmul block of hc
// columns over K), takes their sigmoid, multiplies them by the hc x tiles and sums them in the FP32 destination, then
// packs once.
namespace ttggml {
using namespace ttnn;

namespace hc_up_mix_device {

struct operation_attributes_t {
    uint32_t hc;
    float scale;
    tt::tt_metal::DataType output_dtype;
    tt::tt_metal::MathFidelity math_fidelity;
    uint32_t run_rows = 1;   // the output tile rows a run step of the core split holds (hc_up_mix_balanced_run_rows)
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& lo;
    const Tensor& w;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct HcUpMixProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle lo_reader;
        tt::tt_metal::KernelHandle reader_writer;
        tt::tt_metal::CoreRangeSet all_cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct HcUpMixDeviceOperation {
    using operation_attributes_t = hc_up_mix_device::operation_attributes_t;
    using tensor_args_t          = hc_up_mix_device::tensor_args_t;
    using spec_return_value_t    = hc_up_mix_device::spec_return_value_t;
    using tensor_return_value_t  = hc_up_mix_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::HcUpMixProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace hc_up_mix_device

// Why x, lo and w are not operands hc_up_mix takes on `device`'s grid, or nullptr where they are.
const char * hc_up_mix_operand_refusal(const Tensor& x, const Tensor& lo, const Tensor& w, uint32_t hc, uint32_t run_rows = 1);

// The run length of the balanced core split (hc-up-mix-split.hpp) for these operands on their device's grid, 1 where the
// balanced split's L1 does not fit.
uint32_t hc_up_mix_balanced_run_rows(const Tensor& x, const Tensor& lo, const Tensor& w, uint32_t hc);

ttnn::Tensor hc_up_mix(const Tensor& x, const Tensor& lo, const Tensor& w, uint32_t hc, float scale,
                       tt::tt_metal::DataType output_dtype, tt::tt_metal::MathFidelity math_fidelity, uint32_t run_rows = 1);

} // namespace ttggml
