// SPDX-License-Identifier: MIT

// The gdn_gated_norm path: RMS_NORM(x) x weight x SILU(z) (or SIGMOID(z) under gdn_heads_sigmoid_gate) over a chunked
// GDN core's head-major FLOAT32 output, written as the token rows the out-projection reads, as one program
// (ggml_metalium_gdn_heads_norm). Apart, the output is rounded to the view's dtype, normed, z split into heads, multiplied
// and the heads joined back: five programs.

#include "gdn_gated_norm.hpp"

#include <bit>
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
constexpr uint32_t max_cb_bytes = 512 * 1024;

// Tiles per circular buffer for a row of `cols` tiles; the refusal's L1 count and the factory both read it.
struct cb_tiles {
    uint32_t x, gamma, z, inv_rms, out;
};
cb_tiles cb_tiles_for(uint32_t cols) {
    return {2 * cols, cols, 2 * cols, 1, 2 * cols};
}

bool tiles_in_dram(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32) &&
        t.tensor_spec().tile().get_height() == tile_side && t.tensor_spec().tile().get_width() == tile_side;
}

} // namespace

const char * gdn_gated_norm_operand_refusal(const Tensor& x, const Tensor& z, const Tensor& gamma) {
    if (!tiles_in_dram(x) || !tiles_in_dram(z) || !tiles_in_dram(gamma) || x.dtype() != DataType::FLOAT32) {
        return "x must be FLOAT32 and z and gamma BFLOAT16 or FLOAT32 32 x 32 tiles, DRAM interleaved";
    }
    const auto xs = x.logical_shape(), zs = z.logical_shape(), gs = gamma.logical_shape();
    if (xs.rank() != 4 || zs.rank() != 4 || gs.rank() != 4 || xs[0] != 1 || zs[0] != 1 || zs[1] != 1 || gs[0] != 1 ||
        gs[1] != 1 || gs[2] != 1) {
        return "x must be head-major [1, H, T, S], z token rows [1, 1, T, H x S] and gamma [1, 1, 1, S]";
    }
    const uint32_t H = xs[1], T = xs[2], S = xs[3];
    if (T % tile_side != 0 || S % tile_side != 0 || zs[2] != T || zs[3] != H * S || gs[3] != S || x.padded_shape() != xs ||
        z.padded_shape()[2] != T || z.padded_shape()[3] != H * S) {
        return "x [H, T, S], z [T, H x S] and gamma [S] must agree, T and S multiples of 32";
    }
    // a FLOAT32 output bounds both output dtypes
    const cb_tiles n = cb_tiles_for(S / tile_side);
    const uint32_t f32_bytes = tt::tile_size(tt::DataFormat::Float32);
    if ((n.x + n.inv_rms + n.out) * f32_bytes + n.gamma * tt::tile_size(datatype_to_dataformat_converter(gamma.dtype())) +
            n.z * tt::tile_size(datatype_to_dataformat_converter(z.dtype())) > max_cb_bytes) {
        return "a head's row of tiles does not fit the L1 budget";
    }
    return nullptr;
}

namespace gdn_gated_norm_device {

GdnGatedNormDeviceOperation::program_factory_t GdnGatedNormDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::GdnGatedNormProgramFactory{};
}

void GdnGatedNormDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = gdn_gated_norm_operand_refusal(t.x, t.z, t.gamma);
    TT_FATAL(refusal == nullptr && (a.out_dtype == DataType::BFLOAT16 || a.out_dtype == DataType::FLOAT32),
             "gdn_gated_norm: {} (x {} {}, z {} {}, gamma {} {}, out {})", refusal ? refusal : "the output must be BFLOAT16 or FLOAT32",
             t.x.logical_shape(), t.x.dtype(), t.z.logical_shape(), t.z.dtype(), t.gamma.logical_shape(), t.gamma.dtype(),
             a.out_dtype);
}

void GdnGatedNormDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

GdnGatedNormDeviceOperation::spec_return_value_t GdnGatedNormDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return TensorSpec(t.z.logical_shape(), TensorLayout(a.out_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

GdnGatedNormDeviceOperation::tensor_return_value_t GdnGatedNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t GdnGatedNormDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<GdnGatedNormDeviceOperation>,
                                                      std::bit_cast<uint32_t>(a.eps), a.out_dtype, a.sigmoid_gate, t.x.tensor_spec(),
                                                      t.z.tensor_spec(), t.gamma.tensor_spec());
}

namespace program {

GdnGatedNormProgramFactory::cached_program_t GdnGatedNormProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    const auto xs = t.x.logical_shape();
    const uint32_t heads = xs[1], rows = xs[2] / tile_side, cols = xs[3] / tile_side;

    IDevice* device = t.x.device();
    auto [num_cores, all_cores, core_group_1, core_group_2, units_1, units_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), rows * heads);

    const tt::DataFormat f32 = tt::DataFormat::Float32;
    const tt::DataFormat z_format = datatype_to_dataformat_converter(t.z.dtype());
    const tt::DataFormat g_format = datatype_to_dataformat_converter(t.gamma.dtype());
    const tt::DataFormat o_format = datatype_to_dataformat_converter(a.out_dtype);
    const uint32_t f32_bytes = tt::tile_size(f32), z_bytes = tt::tile_size(z_format), g_bytes = tt::tile_size(g_format),
                   o_bytes = tt::tile_size(o_format);
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    const cb_tiles n = cb_tiles_for(cols);
    make_cb(CB::c_0, n.x, f32, f32_bytes);           // a unit's x tiles, held through both passes, the next unit's behind
    make_cb(CB::c_1, n.gamma, g_format, g_bytes);    // gamma, values in row 0, held for the run
    make_cb(CB::c_2, n.z, z_format, z_bytes);        // a unit's z tiles
    make_cb(CB::c_3, n.inv_rms, f32, f32_bytes);     // the unit's rsqrt(mean square + eps), in column 0
    make_cb(CB::c_16, n.out, o_format, o_bytes);

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.z.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.gamma.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    // FLOAT32 operands go to the destination unpacked as FP32 (no TF32 source register on the way)
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest[CB::c_0] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[CB::c_3] = UnpackToDestMode::UnpackToDestFp32;
    if (g_format == f32) {
        unpack_to_dest[CB::c_1] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (z_format == f32) {
        unpack_to_dest[CB::c_2] = UnpackToDestMode::UnpackToDestFp32;
    }

    KernelHandle reader = CreateMetaliumKernel(program, "gdn_gated_norm_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"heads", heads}, {"rows", rows}, {"col_tiles", cols}, {"x_tile_bytes", f32_bytes},
                               {"z_tile_bytes", z_bytes}, {"gamma_tile_bytes", g_bytes}}});
    KernelHandle writer = CreateMetaliumKernel(program, "gdn_gated_norm_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"col_tiles", cols}, {"tile_bytes", o_bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "gdn_gated_norm_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"col_tiles", cols}, {"inv_width", std::bit_cast<uint32_t>(1.0f / (cols * tile_side))},
                               {"eps", std::bit_cast<uint32_t>(a.eps)}, {"sigmoid_gate", a.sigmoid_gate ? 1u : 0u}}});

    uint32_t first = 0;
    for (const CoreCoord& core : corerange_to_cores(all_cores, num_cores)) {
        const uint32_t last = first + (core_group_1.contains(core) ? units_1 : units_2);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(t.z.buffer()->address()), static_cast<uint32_t>(t.gamma.buffer()->address()), first, last});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{first, last});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), first, last});
        first = last;
    }
    return {std::move(program), shared_variables_t{reader, writer, all_cores}};
}

void GdnGatedNormProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreRange& range : vars.all_cores.ranges()) {
        for (const CoreCoord& core : range) {
            auto& reader = GetRuntimeArgs(program, vars.reader, core);
            reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
            reader[1] = static_cast<uint32_t>(t.z.buffer()->address());
            reader[2] = static_cast<uint32_t>(t.gamma.buffer()->address());
            GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
        }
    }
}

} // namespace program

} // namespace gdn_gated_norm_device

ttnn::Tensor gdn_gated_norm(const Tensor& x, const Tensor& z, const Tensor& gamma, float eps, DataType out_dtype, bool sigmoid_gate) {
    return ttnn::device_operation::detail::launch<gdn_gated_norm_device::GdnGatedNormDeviceOperation>(
        gdn_gated_norm_device::operation_attributes_t{eps, out_dtype, sigmoid_gate},
        gdn_gated_norm_device::tensor_args_t{x, z, gamma});
}

} // namespace ttggml
