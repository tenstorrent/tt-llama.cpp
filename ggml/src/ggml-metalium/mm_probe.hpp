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

// A debugging probe of the compute kernel's tile product (GGML_METALIUM_MM_PROBE): out [1, 1, 32, 32] = x w^T over K tiles,
// x [1, 1, 32, K] and w [1, 1, 32, K] TILE, DRAM interleaved, every row filled. `variant` picks the init sequence (bit 0:
// w transposed by matmul_init's flag, else by the reader (BFLOAT16 / FLOAT32 w); bit 1: hardware startup in matmul order
// (SrcOrder::Reverse), else Regular (in0, in1); bit 2: an FP32 unpack-to-dest copy and SFPU add after the product, as the
// fused kernels do; bit 3: FP32 destination off; bit 4: that copy from a BFLOAT16 tile through SrcA instead; bit 5: an
// explicit SrcA reconfig before it; bit 6: the copy before the product).
namespace ttggml {
using namespace ttnn;

namespace mm_probe_device {

struct operation_attributes_t {
    uint32_t variant;
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& w;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct MmProbeProgramFactory {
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

struct MmProbeDeviceOperation {
    using operation_attributes_t = mm_probe_device::operation_attributes_t;
    using tensor_args_t          = mm_probe_device::tensor_args_t;
    using spec_return_value_t    = mm_probe_device::spec_return_value_t;
    using tensor_return_value_t  = mm_probe_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::MmProbeProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace mm_probe_device

ttnn::Tensor mm_probe(const Tensor& x, const Tensor& w, uint32_t variant);

} // namespace ttggml

