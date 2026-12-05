// SPDX-License-Identifier: MIT

// The mm_probe debugging op (mm_probe.hpp): one core, one output tile, the tile product under a chosen init sequence.

#include "mm_probe.hpp"

#include <vector>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace mm_probe_device {

MmProbeDeviceOperation::program_factory_t MmProbeDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::MmProbeProgramFactory{};
}

void MmProbeDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t& t) {
    TT_FATAL(t.x.layout() == Layout::TILE && t.w.layout() == Layout::TILE && t.x.logical_shape()[-2] == 32 &&
             t.w.logical_shape()[-2] == 32 && t.x.logical_shape()[-1] == t.w.logical_shape()[-1] &&
             t.x.logical_shape()[-1] % 32 == 0 && t.x.logical_shape()[-1] <= 128, "mm_probe: x and w [32, K], K <= 128");
}

void MmProbeDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

MmProbeDeviceOperation::spec_return_value_t MmProbeDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t&) {
    return TensorSpec(ttnn::Shape({1, 1, 32, 32}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

MmProbeDeviceOperation::tensor_return_value_t MmProbeDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t MmProbeDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<MmProbeDeviceOperation>, a.variant,
                                                      t.x.tensor_spec(), t.w.tensor_spec());
}

namespace program {

MmProbeProgramFactory::cached_program_t MmProbeProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    const uint32_t k_tiles = t.x.logical_shape()[-1] / 32;
    const CoreCoord core{0, 0};
    const CoreRangeSet cores(CoreRange(core, core));
    const tt::DataFormat x_format = datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat w_format = datatype_to_dataformat_converter(t.w.dtype());
    const tt::DataFormat f32 = tt::DataFormat::Float32;
    const uint32_t x_bytes = tt::tile_size(x_format), w_bytes = tt::tile_size(w_format), f_bytes = tt::tile_size(f32);
    auto make_cb = [&](CB index, uint32_t pages, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, cores, CircularBufferConfig(pages * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, k_tiles, x_format, x_bytes);   // in0: x's K tiles
    make_cb(CB::c_1, k_tiles, w_format, w_bytes);   // in1: w's K tiles (or their transposes)
    make_cb(CB::c_2, 1, f32, f_bytes);              // zeros (FP32, unpack to dest), for the post-op variant
    make_cb(CB::c_3, 1, tt::DataFormat::Float16_b, tt::tile_size(tt::DataFormat::Float16_b));   // zeros (BFLOAT16)
    make_cb(CB::c_16, 1, f32, f_bytes);
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest[CB::c_2] = UnpackToDestMode::UnpackToDestFp32;

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.w.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);
    KernelHandle reader = CreateMetaliumKernel(program, "mm_probe_reader", cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"k_tiles", k_tiles}, {"x_bytes", x_bytes}, {"w_bytes", w_bytes},
                               {"w_elem", w_format == f32 ? 4u : 2u}, {"variant", a.variant}}});
    KernelHandle writer = CreateMetaliumKernel(program, "mm_probe_writer", cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"bytes", f_bytes}}});
    CreateMetaliumKernel(program, "mm_probe_compute", cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = (a.variant & 8u) == 0, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false, .named_compile_args = {{"k_tiles", k_tiles}, {"variant", a.variant}}});
    SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
        static_cast<uint32_t>(t.w.buffer()->address())});
    SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address())});
    return {std::move(program), shared_variables_t{reader, writer, {core}}};
}

void MmProbeProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    auto& reader = GetRuntimeArgs(program, vars.reader, vars.cores[0]);
    reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
    reader[1] = static_cast<uint32_t>(t.w.buffer()->address());
    GetRuntimeArgs(program, vars.writer, vars.cores[0])[0] = static_cast<uint32_t>(output.buffer()->address());
}

} // namespace program

} // namespace mm_probe_device

ttnn::Tensor mm_probe(const Tensor& x, const Tensor& w, uint32_t variant) {
    return ttnn::device_operation::detail::launch<mm_probe_device::MmProbeDeviceOperation>(
        mm_probe_device::operation_attributes_t{variant}, mm_probe_device::tensor_args_t{x, w});
}

} // namespace ttggml
