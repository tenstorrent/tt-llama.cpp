// SPDX-License-Identifier: MIT

// The moe_situ path: the SITU expert activation (moe-situ.hpp) over a fused gate_up product as one program
// (moe_situ.hpp). Per op it is two slices, three scales and a tanh per half, a sigmoid and two multiplies.

#include "moe_situ.hpp"

#include <bit>
#include <utility>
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

namespace {

constexpr uint32_t tile_side = tt::constants::TILE_HEIGHT;

// P's tile rows (every dim but the last, padded) and its tile columns
std::pair<uint32_t, uint32_t> tile_grid(const Tensor& t) {
    const auto padded = t.padded_shape();
    uint64_t rows = 1;
    for (size_t d = 0; d + 1 < padded.rank(); ++d) {
        rows *= padded[d];
    }
    return {static_cast<uint32_t>(rows / tile_side), static_cast<uint32_t>(padded[-1] / tile_side)};
}

} // namespace

const char * moe_situ_operand_refusal(const Tensor& p, bool slab) {
    if (p.storage_type() != StorageType::DEVICE || p.buffer() == nullptr || p.is_sharded() || !p.buffer()->is_dram() ||
        p.layout() != Layout::TILE ||
        (p.dtype() != DataType::BFLOAT16 && p.dtype() != DataType::FLOAT32 && p.dtype() != DataType::BFLOAT8_B) ||
        p.tensor_spec().tile().get_height() != tile_side || p.tensor_spec().tile().get_width() != tile_side) {
        return "P must be BFLOAT16, BFLOAT8_B or FLOAT32 32 x 32 tiles, DRAM interleaved";
    }
    const auto ls = p.logical_shape();
    if (ls.rank() < 2 || ls[-1] % 64 != 0 || p.padded_shape()[-1] != ls[-1]) {
        return "P's last dim must be two halves of whole tiles";
    }
    if (slab && (ls.rank() != 4 || ls[0] != 1 || ls[1] < 1 || ls[1] > tile_side || ls[2] != 1 ||
                 p.padded_shape()[2] != tile_side || p.dtype() == DataType::BFLOAT8_B)) {
        return "a slab P is [1, k <= 32, 1, 2n] BFLOAT16 or FLOAT32";
    }
    return nullptr;
}

namespace moe_situ_device {

MoeSituDeviceOperation::program_factory_t MoeSituDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::MoeSituProgramFactory{};
}

void MoeSituDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = moe_situ_operand_refusal(t.product, a.slab);
    TT_FATAL(refusal == nullptr && (a.out_dtype == DataType::BFLOAT16 || a.out_dtype == DataType::FLOAT32),
             "moe_situ: {} (P {} {}, out {})", refusal ? refusal : "the output must be BFLOAT16 or FLOAT32",
             t.product.logical_shape(), t.product.dtype(), a.out_dtype);
}

void MoeSituDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

MoeSituDeviceOperation::spec_return_value_t MoeSituDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    ttnn::Shape shape = t.product.logical_shape();
    shape[-1] = shape[-1] / 2;
    return TensorSpec(shape, TensorLayout(a.out_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

MoeSituDeviceOperation::tensor_return_value_t MoeSituDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.product.device());
}

ttsl::hash::hash_t MoeSituDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<MoeSituDeviceOperation>,
        std::bit_cast<uint32_t>(a.gate_in), std::bit_cast<uint32_t>(a.gate_out), a.up_tanh, std::bit_cast<uint32_t>(a.up_in),
        std::bit_cast<uint32_t>(a.up_out), a.out_dtype, a.slab, t.product.tensor_spec());
}

namespace program {

MoeSituProgramFactory::cached_program_t MoeSituProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    const auto [rows, cols] = tile_grid(t.product);
    const uint32_t half = cols / 2;

    IDevice* device = t.product.device();
    // slab: a unit is a tile column of every slot (rows is k there)
    const uint32_t slots = a.slab ? static_cast<uint32_t>(t.product.logical_shape()[1]) : 0;
    auto [num_cores, all_cores, core_group_1, core_group_2, units_1, units_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), a.slab ? half : rows * half);

    const tt::DataFormat p_format = datatype_to_dataformat_converter(t.product.dtype());
    const tt::DataFormat o_format = datatype_to_dataformat_converter(a.out_dtype);
    const uint32_t p_bytes = tt::tile_size(p_format), o_bytes = tt::tile_size(o_format);
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, 2, p_format, p_bytes);    // gate tiles
    make_cb(CB::c_1, 2, p_format, p_bytes);    // up tiles
    make_cb(CB::c_16, 2, o_format, o_bytes);
    if (a.slab) {
        make_cb(CB::c_2, 1, tt::DataFormat::UInt32, slots * 4 * 64);   // reader: the 64 B windows of the slots' row 0
        make_cb(CB::c_3, 1, o_format, o_bytes);                        // writer: a slot's output tile, rows past 0 zero
    }

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.product.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (p_format == tt::DataFormat::Float32) {
        unpack_to_dest[CB::c_0] = UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest[CB::c_1] = UnpackToDestMode::UnpackToDestFp32;
    }

    const uint32_t p_esize = p_format == tt::DataFormat::Float32 ? 4 : 2, o_esize = o_format == tt::DataFormat::Float32 ? 4 : 2;
    KernelHandle reader = a.slab
        ? CreateMetaliumKernel(program, "moe_situ_slab_reader", all_cores, DataMovementConfig{
              .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
              .named_compile_args = {{"half_tiles", half}, {"tile_bytes", p_bytes}, {"slots", slots}, {"esize", p_esize}}})
        : CreateMetaliumKernel(program, "moe_situ_reader", all_cores, DataMovementConfig{
              .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
              .named_compile_args = {{"half_tiles", half}, {"tile_bytes", p_bytes}}});
    KernelHandle writer = a.slab
        ? CreateMetaliumKernel(program, "moe_situ_slab_writer", all_cores, DataMovementConfig{
              .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
              .named_compile_args = {{"half_tiles", half}, {"tile_bytes", o_bytes}, {"slots", slots}, {"esize", o_esize}}})
        : CreateMetaliumKernel(program, "moe_situ_writer", all_cores, DataMovementConfig{
              .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
              .named_compile_args = {{"tile_bytes", o_bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "moe_situ_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"gate_in", std::bit_cast<uint32_t>(a.gate_in)}, {"gate_out", std::bit_cast<uint32_t>(a.gate_out)},
                               {"up_tanh", a.up_tanh ? 1u : 0u}, {"up_in", std::bit_cast<uint32_t>(a.up_in)},
                               {"up_out", std::bit_cast<uint32_t>(a.up_out)}}});

    uint32_t first = 0;
    for (const CoreCoord& core : corerange_to_cores(all_cores, num_cores)) {
        const uint32_t last = first + (core_group_1.contains(core) ? units_1 : units_2);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.product.buffer()->address()), first, last});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), first, last});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{last - first});
        first = last;
    }
    return {std::move(program), shared_variables_t{reader, writer, all_cores}};
}

void MoeSituProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreRange& range : vars.all_cores.ranges()) {
        for (const CoreCoord& core : range) {
            GetRuntimeArgs(program, vars.reader, core)[0] = static_cast<uint32_t>(t.product.buffer()->address());
            GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
        }
    }
}

} // namespace program

} // namespace moe_situ_device

ttnn::Tensor moe_situ(const Tensor& product, const moe_situ_device::operation_attributes_t& attributes) {
    return ttnn::device_operation::detail::launch<moe_situ_device::MoeSituDeviceOperation>(
        attributes, moe_situ_device::tensor_args_t{product});
}

} // namespace ttggml
