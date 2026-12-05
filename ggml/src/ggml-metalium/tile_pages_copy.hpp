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

// Copies `pages` whole pages of one interleaved TILE tensor into another of the same dtype and tile, page src_page + i
// to dst_page + i, in place (the destination is the op's output; its address holds). A page is one tile; the copy is a
// byte copy, so every device dtype moves the same way. ttnn::fill_cache does not serve here: it admits FLOAT32,
// BFLOAT16 and BFLOAT8_B only (not BFLOAT4_B), needs a rank-4 cache and writes one direction; experimental::slice_write
// converts to ROW_MAJOR and returns a new buffer. The expert stack uses this copy to take one expert's matrix out of
// the [.., E, N, K] upload and put its transpose into the [.., E, K, N] stack (metalium_transpose_expert_stack_into).
// The program is cached per (page count, page size, operand specs); page offsets and addresses are runtime arguments.
// Refused: a host or sharded operand, unequal dtypes, a page size that is not the buffer's aligned page size, a range
// past either buffer, and overlapping ranges of one buffer (the relay reads a batch of pages after writing the one
// before it).
// copy_tile_pages_transposed moves every tile of a [1, 1, R, C]-tile tensor to the transposed tile position of a
// [1, 1, C, R]-tile one (page r * C + c to page c * R + r), bytes unchanged: with the destination's tiles flagged
// transposed it holds the source's values in the other order. Either operand may be DRAM-sharded in this mode.
// copy_tile_blocks_transposed does the same with runs of `block` consecutive pages (the split-K weight store: the
// [N tiles, S] grid of K-group runs of a [1, 1, N, K] upload to the [S, N tiles] grid of [1, S, N, K / S]).
// copy_tile_runs_gathered reads runs at two strides and writes them back to back (a per-head view of a fused projection).
namespace ttggml {
using namespace ttnn;

namespace tile_pages_copy_device {

struct operation_attributes_t {
    uint32_t src_page;     // first page read from the source
    uint32_t dst_page;     // first page written in the destination
    uint32_t pages;        // pages copied
    uint32_t page_bytes;   // the page (tile) size of both operands
    uint32_t grid_rows;    // transposed mode: the source's grid rows and columns; 0 for a linear copy
    uint32_t grid_cols;
    uint32_t block_pages;  // transposed and gather modes: the pages of one grid element (run)
    uint32_t inner_runs;   // gather mode: runs per outer step; 0 for the other modes
    uint32_t outer_stride; // gather mode: source pages between outer steps and between inner runs
    uint32_t inner_stride;
};

struct tensor_args_t {
    const Tensor& src;
    const Tensor& dst;     // written in place (also the op output)
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct TilePagesCopyProgramFactory {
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

struct TilePagesCopyDeviceOperation {
    using operation_attributes_t = tile_pages_copy_device::operation_attributes_t;
    using tensor_args_t          = tile_pages_copy_device::tensor_args_t;
    using spec_return_value_t    = tile_pages_copy_device::spec_return_value_t;
    using tensor_return_value_t  = tile_pages_copy_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::TilePagesCopyProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    // The page offsets are runtime arguments: one cached program serves every expert of a stack.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static std::tuple<operation_attributes_t, tensor_args_t> invoke(
        const Tensor& src, uint32_t src_page, const Tensor& dst, uint32_t dst_page, uint32_t pages,
        uint32_t grid_rows = 0, uint32_t grid_cols = 0, uint32_t block_pages = 1, uint32_t inner_runs = 0,
        uint32_t outer_stride = 0, uint32_t inner_stride = 0);
};

} // namespace tile_pages_copy_device

// Copy `pages` pages of `src` from page `src_page` into `dst` from page `dst_page`, in place; returns `dst`.
ttnn::Tensor copy_tile_pages(const Tensor& src, uint32_t src_page, Tensor& dst, uint32_t dst_page, uint32_t pages);

// Every tile of `src` [1, 1, R, C] tiles to its transposed position in `dst` [1, 1, C, R] tiles, in place; returns `dst`.
ttnn::Tensor copy_tile_pages_transposed(const Tensor& src, Tensor& dst);

// Every run of `block` pages of `src`, as a [rows, cols] grid of runs, to its transposed position in `dst`, in place; returns
// `dst`. Both hold rows x cols x block pages.
ttnn::Tensor copy_tile_blocks_transposed(const Tensor& src, Tensor& dst, uint32_t rows, uint32_t cols, uint32_t block);

// `outer` x `inner` runs of `block` pages of `src` into `dst` in run order, in place; returns `dst`. Run (a, b) starts at
// source page first + a * outer_stride + b * inner_stride and lands at destination page (a * inner + b) * block. A
// column range of every head of a [1, 1, S, H x D] tile grid as the head-major [1, H, S, Dv] (outer H) or the
// token-major [1, 1, S, H x Dv] (outer S / 32) rows.
ttnn::Tensor copy_tile_runs_gathered(const Tensor& src, Tensor& dst, uint32_t first, uint32_t outer, uint32_t inner,
                                     uint32_t outer_stride, uint32_t inner_stride, uint32_t block);

} // namespace ttggml
