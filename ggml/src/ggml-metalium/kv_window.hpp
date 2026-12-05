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

// The decode attention's K and V windows as one program: rows [0, n_kv) of stream `stream` of a K cache and a V cache
// [S, H, capacity, D] (TILE, DRAM interleaved, any dtype), out [1, H, n_kv, D] each, n_kv a multiple of 32. A page copy:
// the cores split the windows' tiles, each reading a batch of pages into L1 and writing it out.
namespace ttggml {
using namespace ttnn;

namespace kv_window_device {

struct operation_attributes_t {
    uint32_t stream;
    uint32_t rows;   // n_kv
};

struct tensor_args_t {
    const Tensor& k;
    const Tensor& v;
};

using spec_return_value_t   = std::vector<tt::tt_metal::TensorSpec>;
using tensor_return_value_t = std::vector<Tensor>;

namespace program {

struct KvWindowProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle copier;
        std::vector<tt::tt_metal::CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct KvWindowDeviceOperation {
    using operation_attributes_t = kv_window_device::operation_attributes_t;
    using tensor_args_t          = kv_window_device::tensor_args_t;
    using spec_return_value_t    = kv_window_device::spec_return_value_t;
    using tensor_return_value_t  = kv_window_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::KvWindowProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace kv_window_device

// Why k and v are not caches kv_window takes for `rows` rows of `stream`, or nullptr.
const char * kv_window_operand_refusal(const Tensor& k, const Tensor& v, uint32_t stream, uint32_t rows);

// {K window, V window}
std::vector<ttnn::Tensor> kv_window(const Tensor& k, const Tensor& v, uint32_t stream, uint32_t rows);

} // namespace ttggml
