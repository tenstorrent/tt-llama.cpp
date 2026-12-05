// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// The rows of a one-tile-row TILE tensor ([1, 1, R, W], R <= 32, BFLOAT16 or FLOAT32, DRAM interleaved) copied into a
// ROW_MAJOR tensor [1, 1, R, Wp] of its dtype, Wp = W padded to whole tiles: each core reads the face rows of its tiles that
// hold the R rows, not the tile padding. A graph output of that form (the decode logits) is copied so in the graph's pass, so its
// readback after a trace replay is one read of the rows (metalium_stage_output_rows).
namespace ttggml {
using namespace ttnn;

namespace tile_row_readback_device {

struct operation_attributes_t {
    uint32_t rows;  // R
};

struct tensor_args_t {
    const Tensor & src;  // [1, 1, R, W] TILE
    const Tensor & dst;  // [1, 1, R, Wp] ROW_MAJOR, written in place (also the op output)
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

namespace program {

struct TileRowReadbackProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle dm;
        std::vector<CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
    static cached_program_t create(const operation_attributes_t &, const tensor_args_t &, tensor_return_value_t &);
    static void override_runtime_arguments(cached_program_t &, const operation_attributes_t &, const tensor_args_t &,
                                           tensor_return_value_t &);
};

}  // namespace program

struct TileRowReadbackDeviceOperation {
    using operation_attributes_t = tile_row_readback_device::operation_attributes_t;
    using tensor_args_t = tile_row_readback_device::tensor_args_t;
    using spec_return_value_t = tile_row_readback_device::spec_return_value_t;
    using tensor_return_value_t = tile_row_readback_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::TileRowReadbackProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_hit(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_miss(const operation_attributes_t &, const tensor_args_t &);
    static spec_return_value_t compute_output_specs(const operation_attributes_t &, const tensor_args_t &);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t &, const tensor_args_t &);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t &, const tensor_args_t &);
};

}  // namespace tile_row_readback_device

// Whether tile_row_readback takes `src`.
bool tile_row_readback_takes(const Tensor & src);

// src's rows into dst (ROW_MAJOR, src's rows padded to whole tiles, src's dtype, DRAM interleaved); returns dst. One program.
Tensor tile_row_readback(const Tensor & src, const Tensor & dst);

}  // namespace ttggml
