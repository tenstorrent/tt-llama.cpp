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

// Writes rows into a DRAM-interleaved TILE tensor in place, at row numbers read from a device index: the inverse of
// gather_tile_rows, and ggml's SET_ROWS. Written row (i1, i2, i3), i1 < n, is `width` values of `rows` from flat element
// ((i3 * planes2 + i2) * n + i1) * width (ggml order, whatever tile shape `rows` has), and lands at destination row
// r = index[i3 % index_planes][i2 % index_rows][i1] of `view`: `width` values of `dst` from flat element
// offset + r * stride1 + i2 * stride2 + i3 * stride3, which may cross the destination's own rows (a destination view of
// another shape). The index is read unsigned: a row at or past view.rows writes nothing. Rows naming one destination
// row leave an unspecified mix of their values: each row, and each block of 256 values of a longer one, is a work item
// of its own, and the cores run them in no set order. Values move as bytes between tile positions, in segments that
// stay inside one face row on both sides, so a row of one value and a row off the face grid are exact; only the
// written values change, never the other values of a face row nor the tile padding. The index is a 32-bit ROW_MAJOR
// device tensor [1, index_planes, index_rows, n] read by the kernel, so a captured trace replays with the rows the
// current pass uploaded. The program is cached per (written rows, row width, operand specs); the view and the addresses
// are runtime arguments. Refused: an operand that is not DRAM interleaved or a TILE operand padded past the next tile
// (tile_rows_scatter_operand repacks either), tiles other than 32 x 32 of untransposed 16 x 16 faces, unequal or
// non-float dtypes (a block-float face row shares one exponent over its 16 values), a row range or a view outside its
// tensor, more than 2^32 values.
namespace ttggml {
using namespace ttnn;

// The destination rows a scatter addresses, in elements of the destination tensor's ggml order.
struct tile_rows_scatter_view {
    uint32_t rows;     // destination rows: an index at or past it writes nothing
    uint32_t offset;   // first element of row 0
    uint32_t stride1;  // elements between rows
    uint32_t stride2;  // elements between planes of dim 2
    uint32_t stride3;  // elements between planes of dim 3
};

namespace tile_rows_scatter_device {

struct operation_attributes_t {
    uint32_t width;     // values per written row
    uint32_t planes2;   // written planes along dim 2 (the index broadcasts over them)
    uint32_t planes3;   // written planes along dim 3
    tile_rows_scatter_view view;
};

struct tensor_args_t {
    const Tensor& rows;   // the values, in the destination's dtype
    const Tensor& index;  // [1, index_planes, index_rows, n] UINT32 / INT32 ROW_MAJOR
    const Tensor& dst;    // written in place (also the op output)
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct TileRowsScatterProgramFactory {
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

struct TileRowsScatterDeviceOperation {
    using operation_attributes_t = tile_rows_scatter_device::operation_attributes_t;
    using tensor_args_t          = tile_rows_scatter_device::tensor_args_t;
    using spec_return_value_t    = tile_rows_scatter_device::spec_return_value_t;
    using tensor_return_value_t  = tile_rows_scatter_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::TileRowsScatterProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static std::tuple<operation_attributes_t, tensor_args_t> invoke(
        const Tensor& rows, const Tensor& index, const Tensor& dst, uint32_t width, uint32_t planes2, uint32_t planes3,
        const tile_rows_scatter_view& view);
};

} // namespace tile_rows_scatter_device

// `t` as scatter_tile_rows takes its rows and destination: DRAM interleaved, TILE, padded to the next tile only. `t`
// itself when it is so; otherwise a copy moved to DRAM, untilized to its logical shape when padded further, and tilized.
// Its tiles are not changed: 32 x 32 of untransposed 16 x 16 faces are required as they are.
ttnn::Tensor tile_rows_scatter_operand(const Tensor& t);

// Writes the n * planes2 * planes3 rows of `width` values in `rows` into `dst` at the rows `index` names, in place;
// returns `dst`.
ttnn::Tensor scatter_tile_rows(const Tensor& rows, const Tensor& index, Tensor& dst, uint32_t width, uint32_t planes2,
                               uint32_t planes3, const tile_rows_scatter_view& view);

} // namespace ttggml
