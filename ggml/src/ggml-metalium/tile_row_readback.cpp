// SPDX-License-Identifier: MIT

#include "tile_row_readback.hpp"

#include <algorithm>
#include <vector>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include <tt-metalium/tensor_accessor_args.hpp>
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {

namespace {

constexpr uint32_t MAX_CORES = 64;
constexpr uint32_t SCRATCH = 64 * 1024;  // a core's L1 for a batch of tiles

}  // namespace

bool tile_row_readback_takes(const Tensor & src) {
    const auto & shape = src.logical_shape();
    return src.storage_type() == ttnn::StorageType::DEVICE && src.layout() == Layout::TILE && src.memory_config().is_dram() &&
        !src.is_sharded() && (src.dtype() == DataType::BFLOAT16 || src.dtype() == DataType::FLOAT32) && shape.rank() >= 2 &&
        shape.volume() == uint64_t(shape[-2]) * shape[-1] && shape[-2] <= 32 &&
        src.tensor_spec().tile().get_height() == 32 && src.tensor_spec().tile().get_width() == 32 && src.device()->num_devices() == 1;
}

namespace tile_row_readback_device {

TileRowReadbackDeviceOperation::program_factory_t TileRowReadbackDeviceOperation::select_program_factory(
    const operation_attributes_t &, const tensor_args_t &) {
    return program::TileRowReadbackProgramFactory{};
}

void TileRowReadbackDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t & a, const tensor_args_t & t) {
    TT_FATAL(tile_row_readback_takes(t.src), "tile_row_readback: the source must be one DRAM tile row of BFLOAT16 or FLOAT32");
    TT_FATAL(t.dst.storage_type() == ttnn::StorageType::DEVICE && t.dst.layout() == Layout::ROW_MAJOR && t.dst.memory_config().is_dram() &&
                 !t.dst.is_sharded() && t.dst.dtype() == t.src.dtype() &&                  t.dst.logical_shape()[-2] == t.src.logical_shape()[-2] && t.dst.logical_shape()[-1] == t.src.padded_shape()[-1],
             "tile_row_readback: the destination must be the source's rows, padded to whole tiles, ROW_MAJOR in DRAM");
    TT_FATAL(a.rows == t.src.logical_shape()[-2], "tile_row_readback: {} rows", a.rows);
}

void TileRowReadbackDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t & a, const tensor_args_t & t) {
    validate_on_program_cache_miss(a, t);
}

TileRowReadbackDeviceOperation::spec_return_value_t TileRowReadbackDeviceOperation::compute_output_specs(
    const operation_attributes_t &, const tensor_args_t & t) {
    return t.dst.tensor_spec();
}

TileRowReadbackDeviceOperation::tensor_return_value_t TileRowReadbackDeviceOperation::create_output_tensors(
    const operation_attributes_t &, const tensor_args_t & t) {
    return t.dst;
}

ttsl::hash::hash_t TileRowReadbackDeviceOperation::compute_program_hash(const operation_attributes_t & a, const tensor_args_t & t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<TileRowReadbackDeviceOperation>, a.rows,
                                                      t.src.tensor_spec(), t.dst.tensor_spec());
}

namespace program {

namespace {

void set_args(Program & prog, const TileRowReadbackProgramFactory::shared_variables_t & v, const tensor_args_t & t) {
    const uint32_t tiles = t.src.padded_shape()[-1] / 32, cores = static_cast<uint32_t>(v.cores.size());
    for (uint32_t c = 0; c < cores; c++) {
        SetRuntimeArgs(prog, v.dm, v.cores[c],
                       {static_cast<uint32_t>(t.src.buffer()->address()), static_cast<uint32_t>(t.dst.buffer()->address()),
                        uint32_t(uint64_t(tiles) * c / cores), uint32_t(uint64_t(tiles) * (c + 1) / cores)});
    }
}

}  // namespace

TileRowReadbackProgramFactory::cached_program_t TileRowReadbackProgramFactory::create(const operation_attributes_t & a,
                                                                                     const tensor_args_t & t, Tensor & dst) {
    Program prog = CreateProgram();
    IDevice * device = t.src.device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t tiles = t.src.padded_shape()[-1] / 32;
    const uint32_t cores = std::min<uint32_t>({MAX_CORES, static_cast<uint32_t>(grid.x * grid.y), tiles});
    std::vector<CoreRange> ranges;
    for (uint32_t c = 0; c < cores; c += grid.x) {
        ranges.emplace_back(CoreCoord(0, c / grid.x), CoreCoord(std::min<uint32_t>(grid.x, cores - c) - 1, c / grid.x));
    }
    const CoreRangeSet all(ranges);
    const uint32_t element = t.src.dtype() == DataType::FLOAT32 ? 4 : 2;
    // per batch: the 64-byte aligned chunks of the rows' face rows (two faces of R rows, a pair of BFLOAT16 rows a chunk), then
    // the rows assembled, 32 values a tile
    const uint32_t chunks = element == 4 ? 2 * a.rows : 2 * ((a.rows + 1) / 2);
    const uint32_t per_tile = chunks * 64 + a.rows * 32 * element;
    const uint32_t batch = std::clamp<uint32_t>(SCRATCH / per_tile, 1, 32);
    const uint32_t scratch = batch * per_tile;
    CreateCircularBuffer(prog, all, CircularBufferConfig(scratch, {{0, tt::DataFormat::UInt32}}).set_page_size(0, scratch));
    std::vector<uint32_t> ct{a.rows, element, batch, static_cast<uint32_t>(t.src.buffer()->page_size()),
                             static_cast<uint32_t>(t.dst.buffer()->page_size())};
    TensorAccessorArgs(*t.src.buffer()).append_to(ct);
    TensorAccessorArgs(*dst.buffer()).append_to(ct);
    DataMovementConfig dm;
    dm.processor = DataMovementProcessor::RISCV_0;
    dm.noc = NOC::RISCV_0_default;
    dm.compile_args = ct;
    shared_variables_t v;
    v.dm = CreateMetaliumKernel(prog, "tile_row_readback_dm", all, dm);
    v.cores = corerange_to_cores(all, cores, true);
    set_args(prog, v, t);
    return {std::move(prog), std::move(v)};
}

void TileRowReadbackProgramFactory::override_runtime_arguments(cached_program_t & cached, const operation_attributes_t &,
                                                               const tensor_args_t & t, Tensor &) {
    set_args(cached.program, cached.shared_variables, t);
}

}  // namespace program

}  // namespace tile_row_readback_device

Tensor tile_row_readback(const Tensor & src, const Tensor & dst) {
    tile_row_readback_device::operation_attributes_t attrs{src.logical_shape()[-2]};
    tile_row_readback_device::tensor_args_t args{src, dst};
    return ttnn::device_operation::detail::launch<tile_row_readback_device::TileRowReadbackDeviceOperation>(attrs, args);
}

}  // namespace ttggml
