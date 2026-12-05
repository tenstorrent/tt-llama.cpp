// SPDX-License-Identifier: MIT

// The hc_pre_rows path: one token's gated DSV4_HC_PRE whose gate is the reshape of one row (hc_pre_flat_gate's form) as one
// program, ttggml::hc_pre_rows. hc_pre_flat_gate runs it as a pick matmul, the sigmoid-gated multiply and a mean matmul.

#include "hc_pre_rows.hpp"

#include "ggml-metalium-internal.hpp"
#include "compute-policy.hpp"

#include <algorithm>
#include <bit>
#include <vector>

#include <fmt/format.h>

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
constexpr uint32_t max_tiles = 3;
constexpr uint64_t l1_limit_bytes = 1024 * 1024;

bool float_tiles_in_dram(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32) &&
        t.tensor_spec().tile().get_height() == tile_side && t.tensor_spec().tile().get_width() == tile_side;
}

// A rectangle of gx x gy cores, core k (row-major) taking tile columns [col0(k), col0(k) + width(k)), at most max_tiles.
struct pre_rows_plan {
    uint32_t gx = 0, gy = 0, per = 0, extra = 0;
    uint32_t group() const { return gx * gy; }
    uint32_t col0(uint32_t k) const { return k * per + std::min(k, extra); }
    uint32_t width(uint32_t k) const { return per + (k < extra ? 1 : 0); }
    uint32_t max_width() const { return per + (extra > 0 ? 1 : 0); }
};

pre_rows_plan plan_of(const Tensor& x, uint32_t n_cols) {
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    pre_rows_plan p;
    const uint32_t want = (n_cols + 1) / 2;
    p.gx = std::min<uint32_t>(grid.x, want);
    p.gy = std::min<uint32_t>(grid.y, (want + p.gx - 1) / p.gx);
    if (p.group() > n_cols) {
        p.gy = std::max<uint32_t>(1, n_cols / p.gx);
    }
    if (p.group() == 0) {
        return pre_rows_plan{};
    }
    p.per = n_cols / p.group();
    p.extra = n_cols % p.group();
    if (p.per == 0 || p.max_width() > max_tiles) {
        return pre_rows_plan{};
    }
    return p;
}

} // namespace

const char * hc_pre_rows_operand_refusal(const Tensor& x, const Tensor& gate, uint32_t hc) {
    if (!float_tiles_in_dram(x) || !float_tiles_in_dram(gate)) {
        return "x and the gate row must be BFLOAT16 or FLOAT32 32 x 32 tiles, DRAM interleaved";
    }
    if (x.device()->arch() != tt::ARCH::BLACKHOLE) {
        return "the program's SFPU column reduce is built for Blackhole";
    }
    if (hc < 2 || hc > tile_side) {
        return "the streams must number 2 to 32";
    }
    const auto xs = x.logical_shape(), gs = gate.logical_shape();
    const uint32_t n = xs[-1];
    if (xs.rank() != 4 || xs[0] != 1 || xs[1] != 1 || xs[2] != hc || n % tile_side != 0 || x.padded_shape()[2] != tile_side ||
        gs.rank() != 4 || gs[0] != 1 || gs[1] != 1 || gs[2] != 1 || gs[3] != hc * n || gate.padded_shape()[2] != tile_side ||
        gate.padded_shape()[3] != hc * n) {
        return "x must be [1, 1, hc, n] and the gate one row [1, 1, 1, hc x n], n a multiple of 32";
    }
    const pre_rows_plan plan = plan_of(x, n / tile_side);
    if (plan.group() == 0) {
        return "the columns do not split over a rectangle of cores at most 3 tiles a core";
    }
    const uint64_t xb = tt::tile_size(datatype_to_dataformat_converter(x.dtype()));
    const uint64_t gb = tt::tile_size(datatype_to_dataformat_converter(gate.dtype()));
    if (plan.max_width() * (2 * xb + gb + hc * gb) + 2 * gb > l1_limit_bytes) {
        return "a core's held tiles exceed its L1 share";
    }
    return nullptr;
}

namespace hc_pre_rows_device {

HcPreRowsDeviceOperation::program_factory_t HcPreRowsDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::HcPreRowsProgramFactory{};
}

void HcPreRowsDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = hc_pre_rows_operand_refusal(t.x, t.gate, a.hc);
    TT_FATAL(refusal == nullptr, "hc_pre_rows: {} (x {} {}, gate {} {})", refusal ? refusal : "", t.x.logical_shape(), t.x.dtype(),
             t.gate.logical_shape(), t.gate.dtype());
}

void HcPreRowsDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

HcPreRowsDeviceOperation::spec_return_value_t HcPreRowsDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return TensorSpec(ttnn::Shape({1, 1, 1, t.x.logical_shape()[-1]}),
                      TensorLayout(t.x.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

HcPreRowsDeviceOperation::tensor_return_value_t HcPreRowsDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t HcPreRowsDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<HcPreRowsDeviceOperation>, a.hc,
                                                      std::bit_cast<uint32_t>(a.scale), t.x.tensor_spec(), t.gate.tensor_spec());
}

namespace program {

HcPreRowsProgramFactory::cached_program_t HcPreRowsProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    IDevice* device = t.x.device();
    const uint32_t n = t.x.logical_shape()[-1], cols = n / tile_side;
    const pre_rows_plan plan = plan_of(t.x, cols);
    const uint32_t group = plan.group();
    const CoreRange rect({0, 0}, {plan.gx - 1, plan.gy - 1});
    const CoreRangeSet all_cores(rect);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, group, true);

    const tt::DataFormat x_format = datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat g_format = datatype_to_dataformat_converter(t.gate.dtype());
    const uint32_t x_bytes = tt::tile_size(x_format), g_bytes = tt::tile_size(g_format);
    const uint32_t w = plan.max_width();
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, w, x_format, x_bytes);                          // x's tiles of the core's columns
    make_cb(CB::c_1, w, g_format, g_bytes);                          // per column tile, the gate's stream s in row s
    make_cb(CB::c_2, 2, g_format, g_bytes);                          // the masks: the stream rows, row 0
    make_cb(CB::c_3, w * a.hc, g_format, g_bytes);                  // reader scratch: the gate row's tiles as stored
    make_cb(CB::c_16, w, x_format, x_bytes);

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.gate.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (x_format == tt::DataFormat::Float32) {
        unpack_to_dest[CB::c_0] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (g_format == tt::DataFormat::Float32) {
        unpack_to_dest[CB::c_1] = UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest[CB::c_2] = UnpackToDestMode::UnpackToDestFp32;
    }

    KernelHandle reader = CreateMetaliumKernel(program, "hc_pre_rows_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"hc", a.hc}, {"cols", cols}, {"x_tile_bytes", x_bytes}, {"gate_tile_bytes", g_bytes},
                               {"gate_elem_bytes", g_format == tt::DataFormat::Float32 ? 4u : 2u}}});
    KernelHandle writer = CreateMetaliumKernel(program, "hc_pre_rows_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"tile_bytes", x_bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "hc_pre_rows_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .dst_full_sync_en = true,
        .unpack_to_dest_mode = unpack_to_dest, .math_approx_mode = false, .named_compile_args = {{"scale", std::bit_cast<uint32_t>(a.scale)}}});

    for (uint32_t k = 0; k < group; ++k) {
        const CoreCoord& core = cores[k];
        const uint32_t col0 = plan.col0(k), width = plan.width(k);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(t.gate.buffer()->address()), col0, width});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{width});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), col0, width});
    }
    return {std::move(program), shared_variables_t{reader, writer, cores}};
}

void HcPreRowsProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreCoord& core : vars.cores) {
        auto& reader = GetRuntimeArgs(program, vars.reader, core);
        reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
        reader[1] = static_cast<uint32_t>(t.gate.buffer()->address());
        GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
    }
}

} // namespace program

} // namespace hc_pre_rows_device

Tensor hc_pre_rows(const Tensor& x, const Tensor& gate, uint32_t hc, float scale) {
    return ttnn::device_operation::detail::launch<hc_pre_rows_device::HcPreRowsDeviceOperation>(
        hc_pre_rows_device::operation_attributes_t{hc, scale}, hc_pre_rows_device::tensor_args_t{x, gate});
}

} // namespace ttggml
