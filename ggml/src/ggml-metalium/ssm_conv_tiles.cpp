// SPDX-License-Identifier: MIT

#include "ssm_conv_tiles.hpp"

#include <vector>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace ssm_conv_tiles_device {

namespace {

constexpr uint32_t tile_rows = tt::constants::TILE_HEIGHT;

void check_operand(const Tensor& t, const char* name) {
    TT_FATAL(t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
                 t.layout() == Layout::TILE && t.dtype() == DataType::BFLOAT16 && t.logical_shape().rank() == 4,
             "ssm_conv_tiles: {} must be a rank-4 BFLOAT16 TILE tensor, DRAM interleaved (got {} {} {})", name,
             t.logical_shape(), t.dtype(), t.layout());
    const Tile tile = t.tensor_spec().tile();
    TT_FATAL(tile.get_height() == 32 && tile.get_width() == 32, "ssm_conv_tiles: {} must be in 32 x 32 tiles", name);
}

} // namespace

SsmConvTilesDeviceOperation::program_factory_t SsmConvTilesDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::SsmConvTilesProgramFactory{};
}

void SsmConvTilesDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    check_operand(t.x, "x");
    check_operand(t.history, "the history");
    check_operand(t.weights, "the weights");
    const auto x = t.x.logical_shape(), h = t.history.logical_shape(), w = t.weights.logical_shape();
    TT_FATAL(a.taps >= 2 && a.taps <= 4, "ssm_conv_tiles: {} taps (2 to 4: the taps' products share one DST half)", a.taps);
    TT_FATAL(x[0] == 1 && x[3] % 32 == 0 && x[2] >= 1, "ssm_conv_tiles: x must be [1, B, T, C], C a multiple of 32 (got {})", x);
    TT_FATAL(h[0] == 1 && h[1] == x[1] && h[2] == a.taps - 1 && h[3] == x[3],
             "ssm_conv_tiles: the history must be [1, {}, {}, {}] (got {})", x[1], a.taps - 1, x[3], h);
    TT_FATAL(w[0] == 1 && w[1] == 1 && w[2] == a.taps && w[3] == x[3],
             "ssm_conv_tiles: the weights must be [1, 1, {}, {}] (got {})", a.taps, x[3], w);
    TT_FATAL(a.output_dtype == DataType::BFLOAT16 || a.output_dtype == DataType::FLOAT32,
             "ssm_conv_tiles: output dtype {} (BFLOAT16 or FLOAT32)", a.output_dtype);
}

void SsmConvTilesDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

SsmConvTilesDeviceOperation::spec_return_value_t SsmConvTilesDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return TensorSpec(t.x.logical_shape(), TensorLayout(a.output_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

SsmConvTilesDeviceOperation::tensor_return_value_t SsmConvTilesDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t SsmConvTilesDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<SsmConvTilesDeviceOperation>, a.taps, a.silu, a.output_dtype, a.fidelity, t.x.tensor_spec(),
        t.history.tensor_spec(), t.weights.tensor_spec());
}

namespace program {

SsmConvTilesProgramFactory::cached_program_t SsmConvTilesProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    const auto padded = t.x.padded_shape();
    const uint32_t seqs = padded[1], rows = padded[2] / tile_rows, cols = padded[3] / tile_rows;
    const uint32_t valid_rows = t.x.logical_shape()[2] - (rows - 1) * tile_rows;   // tokens in each sequence's last tile row

    IDevice* device = t.x.device();
    auto [num_cores, all_cores, core_group_1, core_group_2, tiles_1, tiles_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), seqs * rows * cols);

    const tt::DataFormat x_format = datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat out_format = datatype_to_dataformat_converter(a.output_dtype);
    const uint32_t x_bytes = tt::tile_size(x_format), out_bytes = tt::tile_size(out_format);
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, 2 * a.taps, x_format, x_bytes);   // the taps' shifted tiles, double-buffered
    make_cb(CB::c_1, 2, x_format, x_bytes);            // the strip's tap rows
    make_cb(CB::c_2, 3, x_format, x_bytes);            // reader: the tile above, this tile, the history staging
    make_cb(CB::c_16, 2, out_format, out_bytes);

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.history.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.weights.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    KernelHandle reader = CreateMetaliumKernel(program, "ssm_conv_tiles_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"taps", a.taps}, {"row_tiles", rows}, {"col_tiles", cols}, {"valid_rows", valid_rows},
                               {"tile_bytes", x_bytes}}});
    KernelHandle writer = CreateMetaliumKernel(program, "ssm_conv_tiles_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"row_tiles", rows}, {"col_tiles", cols}, {"tile_bytes", out_bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "ssm_conv_tiles_compute", all_cores, ComputeConfig{
        .math_fidelity = a.fidelity, .fp32_dest_acc_en = true, .math_approx_mode = false,
        .named_compile_args = {{"taps", a.taps}, {"row_tiles", rows}, {"silu", a.silu ? 1u : 0u}}});

    uint32_t first = 0;
    for (const CoreCoord& core : corerange_to_cores(all_cores, num_cores)) {
        const uint32_t last = first + (core_group_1.contains(core) ? tiles_1 : tiles_2);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(t.history.buffer()->address()), static_cast<uint32_t>(t.weights.buffer()->address()), first,
            last});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{first, last});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), first, last});
        first = last;
    }
    return {std::move(program), shared_variables_t{reader, writer, all_cores}};
}

void SsmConvTilesProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreRange& range : vars.all_cores.ranges()) {
        for (const CoreCoord& core : range) {
            auto& reader = GetRuntimeArgs(program, vars.reader, core);
            reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
            reader[1] = static_cast<uint32_t>(t.history.buffer()->address());
            reader[2] = static_cast<uint32_t>(t.weights.buffer()->address());
            GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
        }
    }
}

} // namespace program

} // namespace ssm_conv_tiles_device

ttnn::Tensor ssm_conv_tiles(const Tensor& x, const Tensor& history, const Tensor& weights, uint32_t taps, bool silu,
                            DataType output_dtype, MathFidelity fidelity) {
    return ttnn::device_operation::detail::launch<ssm_conv_tiles_device::SsmConvTilesDeviceOperation>(
        ssm_conv_tiles_device::operation_attributes_t{taps, silu, output_dtype, fidelity},
        ssm_conv_tiles_device::tensor_args_t{x, history, weights});
}

} // namespace ttggml
