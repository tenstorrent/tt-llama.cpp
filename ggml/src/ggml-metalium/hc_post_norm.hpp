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

// One token's identity-comb hyper-connection post with the stream weights' gate, then the per-stream RMS norm and weight of
// the result, as one program:
//   w_s     = outer x sigmoid(inner x rows[first + s])
//   r[s, c] = residual[s, c] + x[c] x w_s
//   xn[s, c] = r[s, c] / sqrt(mean_c' r[s, c']^2 + eps) x gamma[s, c]
// x [1, 1, 1, n], residual and gamma [1, 1, hc, n] (stream s in row s of one tile row), rows [1, 1, 1, m], BFLOAT16 or
// FLOAT32, TILE, DRAM interleaved; n a multiple of 32, hc 4, 8, 12 or 16. Outputs r and xn like the residual. A rectangle
// of cores takes the tile columns, at most 3 a core (GGML_METALIUM_HC_POST_NORM_TILES, default 2), and reads only the
// stream rows of its tiles; every product, the sums of squares, their cross-core sum and rsqrt run on the SFPU in FP32 (no
// FPU pass reads an FP32 operand). Each core writes its hc sums into one gather tile on the first core (a row a core, a
// column group per 32 cores); that core reduces it down the columns and multicasts the groups' sums back, and each core
// adds the groups and takes rsqrt(sum / n + eps) itself.
namespace ttggml {
using namespace ttnn;

namespace hc_post_norm_device {

struct operation_attributes_t {
    uint32_t hc;
    uint32_t first;
    float inner;
    float outer;
    float eps;
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& residual;
    const Tensor& rows;
    const Tensor& gamma;
};

using spec_return_value_t   = std::vector<tt::tt_metal::TensorSpec>;
using tensor_return_value_t = std::vector<Tensor>;

namespace program {

struct HcPostNormProgramFactory {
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

struct HcPostNormDeviceOperation {
    using operation_attributes_t = hc_post_norm_device::operation_attributes_t;
    using tensor_args_t          = hc_post_norm_device::tensor_args_t;
    using spec_return_value_t    = hc_post_norm_device::spec_return_value_t;
    using tensor_return_value_t  = hc_post_norm_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::HcPostNormProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace hc_post_norm_device

// Why the operands are not ones hc_post_norm takes, or nullptr where they are.
const char * hc_post_norm_operand_refusal(const Tensor& x, const Tensor& residual, const Tensor& rows, const Tensor& gamma,
                                          uint32_t hc, uint32_t first);

// {r, xn}
std::vector<Tensor> hc_post_norm(const Tensor& x, const Tensor& residual, const Tensor& rows, const Tensor& gamma, uint32_t hc,
                                 uint32_t first, float inner, float outer, float eps);

} // namespace ttggml
