// SPDX-License-Identifier: MIT

#include "eltwise_chain.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "tt-metalium/circular_buffer_constants.h"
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

namespace {
tt::DataFormat format_of(DataType dtype) {
    return dtype == DataType::FLOAT32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
}

uint32_t tile_bytes_of(DataType dtype) { return dtype == DataType::FLOAT32 ? 4096u : 2048u; }
} // namespace

namespace eltwise_chain_device {

namespace {

constexpr uint32_t cb_out = 16;   // the inputs are CBs 0 .. inputs - 1 (kernels/eltwise_chain_*.cpp)

uint32_t ceil_tiles(uint32_t n) { return (n + 31) / 32; }

// An input's tile grid: rows and columns of tiles of its last two dims, and its leading dims as one batch.
struct grid {
    uint32_t batch, ht, wt;
};

grid grid_of(const Tensor& t) {
    const auto s = t.logical_shape();
    const uint32_t rank = s.rank();
    uint32_t batch = 1;
    for (uint32_t d = 0; d + 2 < rank; ++d) {
        batch *= s[d];
    }
    return {batch, ceil_tiles(rank >= 2 ? s[-2] : 1), ceil_tiles(s[-1])};
}

grid grid_of(const ttnn::Shape& s) {
    return {s[0] * s[1], ceil_tiles(s[2]), ceil_tiles(s[3])};
}

} // namespace

EltwiseChainDeviceOperation::program_factory_t EltwiseChainDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::EltwiseChainProgramFactory{};
}

void EltwiseChainDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    TT_FATAL(!t.inputs.empty() && t.inputs.size() <= eltwise_chain_max_inputs, "eltwise_chain: {} inputs (1 to {})",
             t.inputs.size(), eltwise_chain_max_inputs);
    TT_FATAL(a.out_register < eltwise_chain_max_registers && a.out_shape.rank() == 4, "eltwise_chain: bad output register or rank");
    const grid out = grid_of(a.out_shape);
    for (const Tensor& in : t.inputs) {
        TT_FATAL(in.storage_type() == StorageType::DEVICE && in.buffer() != nullptr && !in.is_sharded() && in.buffer()->is_dram() &&
                     in.layout() == Layout::TILE && (in.dtype() == DataType::FLOAT32 || in.dtype() == DataType::BFLOAT16),
                 "eltwise_chain: an input must be a TILE DRAM interleaved FLOAT32 or BFLOAT16 tensor (got {} {})", in.dtype(),
                 in.layout());
        const Tile tile = in.tensor_spec().tile();
        TT_FATAL(tile.get_height() == 32 && tile.get_width() == 32, "eltwise_chain: an input must be in 32 x 32 tiles (got {} x {})",
                 tile.get_height(), tile.get_width());
        const grid g = grid_of(in);
        TT_FATAL((g.batch == 1 || g.batch == out.batch) && (g.ht == 1 || g.ht == out.ht) && (g.wt == 1 || g.wt == out.wt),
                 "eltwise_chain: input tile grid {} x {} x {} does not broadcast to {} x {} x {}", g.batch, g.ht, g.wt, out.batch,
                 out.ht, out.wt);
    }
}

void EltwiseChainDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

EltwiseChainDeviceOperation::spec_return_value_t EltwiseChainDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t&) {
    return TensorSpec(a.out_shape, TensorLayout(a.out_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

EltwiseChainDeviceOperation::tensor_return_value_t EltwiseChainDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.inputs.front().device());
}

ttsl::hash::hash_t EltwiseChainDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    ttsl::hash::hash_t h = ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<EltwiseChainDeviceOperation>, a.body, a.out_register, a.out_dtype, a.out_shape, t.inputs.size());
    for (const Tensor& in : t.inputs) {
        h = ttsl::hash::hash_objects_with_default_seed(h, in.tensor_spec());
    }
    return h;
}

namespace program {

EltwiseChainProgramFactory::cached_program_t EltwiseChainProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    IDevice* device = output.device();
    const grid out = grid_of(a.out_shape);
    const uint32_t tiles = out.batch * out.ht * out.wt;
    auto [num_cores, all_cores, core_group_1, core_group_2, tiles_1, tiles_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), tiles);

    const uint32_t n = static_cast<uint32_t>(t.inputs.size());
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    std::unordered_map<std::string, uint32_t> reader_args = {{"inputs", n}};
    std::vector<uint32_t> reader_accessors;
    std::vector<uint32_t> shape_args = {out.ht, out.wt};
    for (uint32_t i = 0; i < eltwise_chain_max_inputs; ++i) {
        const Tensor& in = t.inputs[i < n ? i : 0];
        const std::string p = "in" + std::to_string(i);
        if (i >= n) {
            reader_args[p + "_page"] = 2048;   // named for the reader's unused input branches, which still compile
            shape_args.insert(shape_args.end(), {1u, 1u, 1u});
        } else {
            const uint32_t bytes = tile_bytes_of(in.dtype());
            CreateCircularBuffer(program, all_cores,
                CircularBufferConfig(2 * bytes, {{i, format_of(in.dtype())}}).set_page_size(i, bytes));
            if (in.dtype() == DataType::FLOAT32) {
                unpack_to_dest[i] = UnpackToDestMode::UnpackToDestFp32;   // exact FLOAT32 into DEST (the FPU path reads TF32)
            }
            const grid g = grid_of(in);
            reader_args[p + "_page"] = bytes;
            shape_args.insert(shape_args.end(), {g.batch, g.ht, g.wt});
        }
        // the page size is a runtime argument (TensorAccessor's third), so the binary does not change with the shape
        RuntimePageSizeAccessorArgs(*in.buffer()).append_to(reader_accessors);
    }
    const uint32_t out_bytes = tile_bytes_of(a.out_dtype);
    CreateCircularBuffer(program, all_cores,
        CircularBufferConfig(2 * out_bytes, {{cb_out, format_of(a.out_dtype)}}).set_page_size(cb_out, out_bytes));
    std::vector<uint32_t> writer_accessors;
    RuntimePageSizeAccessorArgs(*output.buffer()).append_to(writer_accessors);

    KernelHandle reader = CreateMetaliumKernel(program, "eltwise_chain_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = reader_args});
    KernelHandle writer = CreateMetaliumKernel(program, "eltwise_chain_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"page", out_bytes}}});
    std::map<std::string, std::string> defines = {{"ELTWISE_CHAIN_BODY", a.body}};
    bool mixed = false;
    for (const Tensor& in : t.inputs) {
        mixed = mixed || in.dtype() != t.inputs.front().dtype();
    }
    if (mixed) {
        defines["ELTWISE_CHAIN_RECONFIG"] = "1";
    }
    KernelHandle compute = CreateMetaliumKernel(program, "eltwise_chain_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false, .defines = defines,
        .named_compile_args = {{"inputs", n}, {"out_register", a.out_register}}});

    std::vector<CoreCoord> cores = corerange_to_cores(all_cores, num_cores);
    uint32_t first = 0;
    for (const CoreCoord& core : cores) {
        const uint32_t count = core_group_1.contains(core) ? tiles_1 : tiles_2;
        std::vector<uint32_t> args;
        for (uint32_t i = 0; i < eltwise_chain_max_inputs; ++i) {
            args.push_back(static_cast<uint32_t>(t.inputs[i < n ? i : 0].buffer()->address()));
        }
        args.push_back(first);
        args.push_back(count);
        args.insert(args.end(), shape_args.begin(), shape_args.end());
        SetRuntimeArgs(program, reader, core, args);
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), first, count});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{count});
        first += count;
    }
    return {std::move(program), shared_variables_t{reader, writer, std::move(cores)}};
}

void EltwiseChainProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    const uint32_t n = static_cast<uint32_t>(t.inputs.size());
    for (const CoreCoord& core : vars.cores) {
        auto& reader = GetRuntimeArgs(program, vars.reader, core);
        for (uint32_t i = 0; i < eltwise_chain_max_inputs; ++i) {
            reader[i] = static_cast<uint32_t>(t.inputs[i < n ? i : 0].buffer()->address());
        }
        GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
    }
}

} // namespace program

} // namespace eltwise_chain_device

ttnn::Tensor eltwise_chain(const eltwise_chain_device::operation_attributes_t& attributes,
                           const eltwise_chain_device::tensor_args_t& tensors) {
    return ttnn::device_operation::detail::launch<eltwise_chain_device::EltwiseChainDeviceOperation>(attributes, tensors);
}

namespace row_reduce_chain_device {

namespace {
constexpr uint32_t cb_x = 0, cb_scaler = 1, cb_sum = 2, cb_pre = 3, cb_out = 16;

struct rgrid {
    uint32_t rows;   // batch x tile rows: the units
    uint32_t wt;
};

rgrid rgrid_of(const Tensor& x) {
    const auto s = x.logical_shape();
    return {s[0] * s[1] * ((s[2] + 31) / 32), (s[3] + 31) / 32};
}
} // namespace

RowReduceChainDeviceOperation::program_factory_t RowReduceChainDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::RowReduceChainProgramFactory{};
}

void RowReduceChainDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const Tensor& x = t.x;
    TT_FATAL(x.storage_type() == StorageType::DEVICE && x.buffer() != nullptr && !x.is_sharded() && x.buffer()->is_dram() &&
                 x.layout() == Layout::TILE && (x.dtype() == DataType::FLOAT32 || x.dtype() == DataType::BFLOAT16) &&
                 x.logical_shape().rank() == 4,
             "row_reduce_chain: x must be a rank-4 TILE DRAM interleaved FLOAT32 or BFLOAT16 tensor");
    const Tile tile = x.tensor_spec().tile();
    TT_FATAL(tile.get_height() == 32 && tile.get_width() == 32, "row_reduce_chain: x must be in 32 x 32 tiles");
    TT_FATAL(rgrid_of(x).wt <= row_reduce_chain_max_width_tiles && a.width == x.logical_shape()[3],
             "row_reduce_chain: {} tiles wide (at most {})", rgrid_of(x).wt, row_reduce_chain_max_width_tiles);
}

void RowReduceChainDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

RowReduceChainDeviceOperation::spec_return_value_t RowReduceChainDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const auto s = t.x.logical_shape();
    return TensorSpec(ttnn::Shape({s[0], s[1], s[2], 1}), TensorLayout(a.out_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

RowReduceChainDeviceOperation::tensor_return_value_t RowReduceChainDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t RowReduceChainDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<RowReduceChainDeviceOperation>, a.pre, a.pre_register,
        a.post, a.post_register, a.out_dtype, a.width, t.x.tensor_spec());
}

namespace program {

RowReduceChainProgramFactory::cached_program_t RowReduceChainProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    IDevice* device = output.device();
    const rgrid g = rgrid_of(t.x);
    auto [num_cores, all_cores, core_group_1, core_group_2, units_1, units_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), g.rows);

    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    const uint32_t x_bytes = tile_bytes_of(t.x.dtype());
    auto make_cb = [&](uint32_t index, uint32_t tiles, DataType dtype) {
        const uint32_t bytes = tile_bytes_of(dtype);
        CreateCircularBuffer(program, all_cores,
            CircularBufferConfig(tiles * bytes, {{index, format_of(dtype)}}).set_page_size(index, bytes));
    };
    const bool square = a.pre == "load<BroadcastType::NONE>(0, 0); square_tile_init(); square_tile(0); ";
    make_cb(cb_x, std::max<uint32_t>(2, a.pre.empty() || square ? g.wt : 2), t.x.dtype());
    make_cb(cb_scaler, 1, DataType::BFLOAT16);
    make_cb(cb_sum, 1, DataType::FLOAT32);
    make_cb(cb_pre, g.wt, DataType::FLOAT32);
    make_cb(cb_out, 2, a.out_dtype);
    // x straight to DEST for the prologue; where there is none the FPU reduce reads x itself, which an unpack-to-DEST CB breaks
    if (t.x.dtype() == DataType::FLOAT32 && !a.pre.empty() && !square) {
        unpack_to_dest[cb_x] = UnpackToDestMode::UnpackToDestFp32;
    }
    // the post steps read the sums through SrcA (TF32): an unpack-to-DEST CB after the FPU reduce read back garbage

    std::vector<uint32_t> reader_accessors;
    RuntimePageSizeAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    RuntimePageSizeAccessorArgs(*output.buffer()).append_to(writer_accessors);
    KernelHandle reader = CreateMetaliumKernel(program, "row_reduce_chain_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"x_bytes", x_bytes}, {"x_f32", t.x.dtype() == DataType::FLOAT32 ? 1u : 0u}}});
    KernelHandle writer = CreateMetaliumKernel(program, "row_reduce_chain_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"page", tile_bytes_of(a.out_dtype)}}});
    std::map<std::string, std::string> defines = {{"ROW_REDUCE_POST", a.post}};
    // a prologue that is x squared runs on the FPU (ROW_REDUCE_SQUARE); any other on the SFPU (ROW_REDUCE_PRE)
    if (square) {
        defines["ROW_REDUCE_SQUARE"] = "1";
    } else if (!a.pre.empty()) {
        defines["ROW_REDUCE_PRE"] = a.pre;
    }
    KernelHandle compute = CreateMetaliumKernel(program, "row_reduce_chain_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false, .defines = defines,
        .named_compile_args = {{"pre_register", a.pre_register}, {"post_register", a.post_register}}});

    std::vector<CoreCoord> cores = corerange_to_cores(all_cores, num_cores);
    uint32_t first = 0;
    const uint32_t valid = a.width % 32;   // columns of the last tile that hold x (0: all)
    for (const CoreCoord& core : cores) {
        const uint32_t count = core_group_1.contains(core) ? units_1 : units_2;
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()), first, count, g.wt, valid});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), first, count});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{count, g.wt});
        first += count;
    }
    return {std::move(program), shared_variables_t{reader, writer, std::move(cores)}};
}

void RowReduceChainProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreCoord& core : vars.cores) {
        GetRuntimeArgs(program, vars.reader, core)[0] = static_cast<uint32_t>(t.x.buffer()->address());
        GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
    }
}

} // namespace program

} // namespace row_reduce_chain_device

ttnn::Tensor row_reduce_chain(const row_reduce_chain_device::operation_attributes_t& attributes,
                              const row_reduce_chain_device::tensor_args_t& tensors) {
    return ttnn::device_operation::detail::launch<row_reduce_chain_device::RowReduceChainDeviceOperation>(attributes, tensors);
}

} // namespace ttggml
