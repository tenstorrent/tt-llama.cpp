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

// The head split and join of an activation with fewer tokens than a tile's rows (decode), as one data-movement program
// that moves rows between tiles. ttnn::reshape between [1, 1, S, H x D] and [1, S, H, D] re-tiles through a row-major
// form, and the per-head column view of a fused projection adds a slice and a padding fill to it.
//   split_head_rows: [1, 1, S, W] -> [1, S, H, Dv]; head h of token t is the Dv columns at col0 + h x head_stride of row t.
//   join_head_rows:  [1, S, H, D] -> [1, 1, S, H x D].
// Refused: S of a tile or more, a host or sharded operand, a dtype other than BFLOAT16 / FLOAT32, a ROW_MAJOR operand, and
// column counts and offsets that are not tile multiples.
namespace ttggml {
using namespace ttnn;

namespace head_rows_device {

struct operation_attributes_t {
    uint32_t join;         // 0 split, 1 join
    uint32_t tokens;       // S
    uint32_t heads;        // H
    uint32_t head_tiles;   // split: source tiles between heads; join: D / 32
    uint32_t col0;         // split: first source tile column
    uint32_t out_tiles;    // split: Dv / 32
};

struct tensor_args_t {
    const Tensor& src;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct HeadRowsProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle dm;
        tt::tt_metal::CoreRangeSet all_cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct HeadRowsDeviceOperation {
    using operation_attributes_t = head_rows_device::operation_attributes_t;
    using tensor_args_t          = head_rows_device::tensor_args_t;
    using spec_return_value_t    = head_rows_device::spec_return_value_t;
    using tensor_return_value_t  = head_rows_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::HeadRowsProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace head_rows_device

// Whether the program takes `src` (device, interleaved, TILE, BFLOAT16 or FLOAT32).
bool head_rows_operand_ok(const Tensor& src);

ttnn::Tensor split_head_rows(const Tensor& src, uint32_t heads, uint32_t head_stride, uint32_t col0, uint32_t width);
ttnn::Tensor join_head_rows(const Tensor& src);

} // namespace ttggml
