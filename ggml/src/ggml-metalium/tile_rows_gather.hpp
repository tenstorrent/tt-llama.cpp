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

// Gathers whole row planes of a row-folded store ([1, R, dim/32, 32] interleaved TILE) into a fresh tensor of the same
// dtype, tile and memory config: result row i is store row index[index_first + i]. A row is a run of tile pages, so the
// copy is exact for every device dtype. The index is a 32-bit ROW_MAJOR device tensor of one page read by the kernel, so a
// captured trace replays the gather over the current pass's index. The program is cached per (rows, pages per row, page
// size, operand specs). Refused: host or sharded operands, a source that is not whole rows of tile pages, an index that is
// not one page of 32-bit values or is shorter than index_first + rows.
namespace ttggml {
using namespace ttnn;

namespace tile_rows_gather_device {

struct operation_attributes_t {
    uint32_t rows;           // rows gathered (the result's rows)
    uint32_t pages_per_row;  // tile pages of one store row
    uint32_t page_bytes;     // the tile page size of the store and the result
    uint32_t index_first;    // first index element read
    uint32_t index_bytes;    // the index page the kernel reads into L1
};

struct tensor_args_t {
    const Tensor& src;    // the store
    const Tensor& index;  // [.., n] UINT32 / INT32 ROW_MAJOR, one page
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct TileRowsGatherProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle dm;
        tt::tt_metal::CoreRangeSet all_cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const operation_attributes_t&,
        const tensor_args_t&,
        tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&,
        const operation_attributes_t&,
        const tensor_args_t&,
        tensor_return_value_t&);
};

} // namespace program

struct TileRowsGatherDeviceOperation {
    using operation_attributes_t = tile_rows_gather_device::operation_attributes_t;
    using tensor_args_t          = tile_rows_gather_device::tensor_args_t;
    using spec_return_value_t    = tile_rows_gather_device::spec_return_value_t;
    using tensor_return_value_t  = tile_rows_gather_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::TileRowsGatherProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static std::tuple<operation_attributes_t, tensor_args_t> invoke(
        const Tensor& src, const Tensor& index, uint32_t index_first, uint32_t rows);
};

} // namespace tile_rows_gather_device

// Rows index[index_first .. index_first + rows) of the folded store `src`, as a fresh [1, rows, dim/32, 32] tensor.
ttnn::Tensor gather_tile_rows(const Tensor& src, const Tensor& index, uint32_t index_first, uint32_t rows);

} // namespace ttggml
