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

// One token's k picks of a small one-column table as one single-core program (kernels/slot_gather_dm.cpp):
//   out[q] = table[index[q]], q < k
// table: a BFLOAT16 or FLOAT32 TILE vector [1, 1, W, 1] or [1, 1, 1, W], interleaved, at most slot_gather_max_pages
// tiles; index: UINT32 / INT32, TILE or ROW_MAJOR, logical [1, 1, 1, k] (k <= 32), interleaved. The result is a fresh
// [1, 1, k, 1] TILE tensor of the table's dtype in DRAM. The values are copied, so the result equals ttnn::gather's.
// The index and the table are read on the device, so a captured trace replays the gather over the current pass's ids.
namespace ttggml {
using namespace ttnn;

inline constexpr uint32_t slot_gather_max_pages = 8;
inline constexpr uint32_t slot_gather_max_picks = 32;

namespace slot_gather_device {

struct operation_attributes_t {
    uint32_t k;            // picks (the result's rows)
    uint32_t entries;      // W
    bool column;           // the table is [1, 1, W, 1]
};

struct tensor_args_t {
    const Tensor& table;
    const Tensor& index;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct SlotGatherProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle dm;
        tt::tt_metal::CoreCoord core;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
    static void override_runtime_arguments(cached_program_t&, const operation_attributes_t&, const tensor_args_t&,
                                           tensor_return_value_t&);
};

} // namespace program

struct SlotGatherDeviceOperation {
    using operation_attributes_t = slot_gather_device::operation_attributes_t;
    using tensor_args_t          = slot_gather_device::tensor_args_t;
    using spec_return_value_t    = slot_gather_device::spec_return_value_t;
    using tensor_return_value_t  = slot_gather_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::SlotGatherProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace slot_gather_device

// Whether gather_slots takes this table and index (nullptr) or why not.
const char * slot_gather_refusal(const Tensor& table, const Tensor& index, uint32_t k);

// out[q] = table[index[q]] as a [1, 1, k, 1] TILE tensor (slot_gather_refusal(table, index, k) == nullptr).
ttnn::Tensor gather_slots(const Tensor& table, const Tensor& index, uint32_t k);

} // namespace ttggml
