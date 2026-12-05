// SPDX-License-Identifier: MIT

// The heads_gate path: an attention output gated per element (heads-gate.hpp) as one program (heads_gate.hpp). Per op it is
// the heads' row relayout and the gated multiply (two programs).

#include "heads_gate.hpp"

#include <algorithm>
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
constexpr uint32_t tiles_per_core = 4;

bool float_tiles(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32) &&
        t.tensor_spec().tile().get_height() == tile_side && t.tensor_spec().tile().get_width() == tile_side;
}

bool one_plane(const ttnn::Shape& s) {
    for (size_t d = 0; d + 2 < s.rank(); ++d) {
        if (s[d] != 1) {
            return false;
        }
    }
    return s.rank() >= 2;
}

} // namespace

const char * heads_gate_operand_refusal(const Tensor& heads, const Tensor& gate) {
    if (!float_tiles(heads) || !float_tiles(gate) || heads.dtype() != gate.dtype()) {
        return "heads and gate must be FLOAT32 or BFLOAT16 32 x 32 tiles of one dtype, DRAM interleaved";
    }
    const auto hs = heads.logical_shape(), gs = gate.logical_shape();
    if (!one_plane(hs) || !one_plane(gs) || hs[-2] < 1 || hs[-2] > tile_side || hs[-1] % tile_side != 0 || gs[-2] != 1 ||
        gs[-1] != hs[-2] * hs[-1]) {
        return "heads must be one [H, D] plane (H at most 32, D a multiple of 32), the gate one row of H D";
    }
    return nullptr;
}

namespace heads_gate_device {

HeadsGateDeviceOperation::program_factory_t HeadsGateDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::HeadsGateProgramFactory{};
}

void HeadsGateDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t& t) {
    const char * refusal = heads_gate_operand_refusal(t.heads, t.gate);
    TT_FATAL(refusal == nullptr, "heads_gate: {}", refusal ? refusal : "");
}

void HeadsGateDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

HeadsGateDeviceOperation::spec_return_value_t HeadsGateDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return TensorSpec(ttnn::Shape({1, 1, 1, t.gate.logical_shape()[-1]}),
                      TensorLayout(t.gate.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

HeadsGateDeviceOperation::tensor_return_value_t HeadsGateDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.gate.device());
}

ttsl::hash::hash_t HeadsGateDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<HeadsGateDeviceOperation>, a.heads,
                                                      t.heads.tensor_spec(), t.gate.tensor_spec());
}

namespace program {

HeadsGateProgramFactory::cached_program_t HeadsGateProgramFactory::create(
    const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    const uint32_t D = t.heads.logical_shape()[-1];
    const uint32_t n_tiles = t.gate.logical_shape()[-1] / tile_side;
    const uint32_t n_cores = (n_tiles + tiles_per_core - 1) / tiles_per_core;
    const CoreCoord grid = t.gate.device()->compute_with_storage_grid_size();
    TT_FATAL(n_cores <= grid.x * grid.y, "heads_gate: {} cores over a {} x {} grid", n_cores, grid.x, grid.y);
    const CoreRangeSet all_cores = num_cores_to_corerangeset(n_cores, grid, true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, n_cores, true);

    const tt::DataFormat format = datatype_to_dataformat_converter(t.gate.dtype());
    const uint32_t bytes = tt::tile_size(format), elem = format == tt::DataFormat::Float32 ? 4u : 2u;
    auto make_cb = [&](CB index, uint32_t pages, uint32_t page) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(pages * page, {{index, format}}).set_page_size(index, page));
    };
    make_cb(CB::c_0, 2, bytes);     // x tiles (the head's values in row 0)
    make_cb(CB::c_1, 2, bytes);     // gate tiles
    make_cb(CB::c_2, 1, 256);       // two 64 B chunks (64-aligned inside)
    make_cb(CB::c_16, 2, bytes);
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (format == tt::DataFormat::Float32) {
        unpack_to_dest[CB::c_0] = UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest[CB::c_1] = UnpackToDestMode::UnpackToDestFp32;
    }

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.heads.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.gate.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);
    KernelHandle reader = CreateMetaliumKernel(program, "heads_gate_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"bytes", bytes}, {"elem", elem}, {"d_tiles", D / tile_side}}});
    KernelHandle writer = CreateMetaliumKernel(program, "heads_gate_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"bytes", bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "heads_gate_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false});
    for (uint32_t i = 0; i < n_cores; ++i) {
        const uint32_t first = i * tiles_per_core, count = std::min(n_tiles, first + tiles_per_core) - first;
        SetRuntimeArgs(program, reader, cores[i], std::vector<uint32_t>{static_cast<uint32_t>(t.heads.buffer()->address()),
            static_cast<uint32_t>(t.gate.buffer()->address()), first, count});
        SetRuntimeArgs(program, writer, cores[i], std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()),
            first, count});
        SetRuntimeArgs(program, compute, cores[i], std::vector<uint32_t>{count});
    }
    return {std::move(program), shared_variables_t{reader, writer, cores}};
}

void HeadsGateProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreCoord& core : vars.cores) {
        auto& reader = GetRuntimeArgs(program, vars.reader, core);
        reader[0] = static_cast<uint32_t>(t.heads.buffer()->address());
        reader[1] = static_cast<uint32_t>(t.gate.buffer()->address());
        GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
    }
}

} // namespace program

} // namespace heads_gate_device

ttnn::Tensor heads_gate(const Tensor& heads, const Tensor& gate) {
    return ttnn::device_operation::detail::launch<heads_gate_device::HeadsGateDeviceOperation>(
        heads_gate_device::operation_attributes_t{heads.logical_shape()[-2]},
        heads_gate_device::tensor_args_t{heads, gate});
}

} // namespace ttggml
