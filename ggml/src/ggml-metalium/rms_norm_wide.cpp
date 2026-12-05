// SPDX-License-Identifier: MIT

// The RMS norm of a tensor of few tile rows (a prefill ubatch's activations) over the whole grid (the prefill_norm_wide
// path; rms_norm_wide.hpp): ttnn's interleaved norm gives each tile row to one core, so a 512-token [512, 5120] norm runs
// on 16 cores, each through a whole row. Here each core takes a tile row's column chunk: one program writes the chunks'
// FP32 row sums of squares, a second sums a row's partials and normalises the chunk.

#include "rms_norm_wide.hpp"

#include "ggml-metalium-internal.hpp"
#include "compute-policy.hpp"
#include "utils.hpp"

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

#include <fmt/format.h>

#include <bit>
#include <set>
#include <cstdlib>

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace rms_norm_wide_device {

namespace {

constexpr uint32_t tile = tt::constants::TILE_HEIGHT;

void check_operand(const Tensor& t, const char* name) {
    TT_FATAL(t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
                 t.layout() == Layout::TILE && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32),
             "rms_norm_wide: {} must be a BFLOAT16 or FLOAT32 TILE tensor, DRAM interleaved (got {} {} {})", name, t.logical_shape(),
             t.dtype(), t.layout());
    TT_FATAL(t.tensor_spec().tile().get_height() == tile && t.tensor_spec().tile().get_width() == tile,
             "rms_norm_wide: {} must be in 32 x 32 tiles", name);
}

void check_split(const split_t& s, const Tensor& x) {
    const auto p = x.padded_shape();
    TT_FATAL(p[-1] == s.width * tile && x.physical_volume() == (uint64_t) s.rows * tile * p[-1] && s.chunks >= 1 && s.chunks <= s.width,
             "rms_norm_wide: the split {} x {} tiles in {} chunks does not match x {}", s.rows, s.width, s.chunks, p);
}

uint32_t chunk_tiles(const split_t& s) {
    return (s.width + s.chunks - 1) / s.chunks;
}

CoreRangeSet split_units(IDevice* device, const split_t& s, CoreRangeSet& g1, CoreRangeSet& g2, uint32_t& n1, uint32_t& n2,
                         uint32_t& cores) {
    auto [num, all, group_1, group_2, units_1, units_2] = split_work_to_cores(device->compute_with_storage_grid_size(), s.rows * s.chunks);
    g1 = group_1;
    g2 = group_2;
    n1 = units_1;
    n2 = units_2;
    cores = num;
    return all;
}

void make_cb(Program& program, const CoreRangeSet& cores, tt::CBIndex index, uint32_t tiles, DataType dtype) {
    const tt::DataFormat format = datatype_to_dataformat_converter(dtype);
    const uint32_t bytes = tt::tile_size(format);
    CreateCircularBuffer(program, cores, CircularBufferConfig(tiles * bytes, {{index, format}}).set_page_size(index, bytes));
}

uint32_t tile_bytes(DataType dtype) {
    return tt::tile_size(datatype_to_dataformat_converter(dtype));
}

} // namespace

StatsDeviceOperation::program_factory_t StatsDeviceOperation::select_program_factory(const operation_attributes_t&,
                                                                                      const tensor_args_t&) {
    return program::StatsProgramFactory{};
}

void StatsDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    check_operand(t.x, "x");
    check_split(a.split, t.x);
    if (t.residual.has_value()) {
        check_operand(*t.residual, "the residual");
        TT_FATAL(t.residual->padded_shape() == t.x.padded_shape() && t.residual->dtype() == t.x.dtype(),
                 "rms_norm_wide: the residual must match x ({} {} vs {} {})", t.residual->padded_shape(), t.residual->dtype(),
                 t.x.padded_shape(), t.x.dtype());
    }
}

void StatsDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

StatsDeviceOperation::spec_return_value_t StatsDeviceOperation::compute_output_specs(const operation_attributes_t& a,
                                                                                    const tensor_args_t& t) {
    const auto shape = t.x.logical_shape();
    spec_return_value_t specs{TensorSpec(ttnn::Shape({1, 1, a.split.rows * tile, a.split.chunks * tile}),
                                         TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG))};
    if (t.residual.has_value()) {
        specs.push_back(TensorSpec(shape, TensorLayout(t.x.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)));
    }
    return specs;
}

StatsDeviceOperation::tensor_return_value_t StatsDeviceOperation::create_output_tensors(const operation_attributes_t& a,
                                                                                       const tensor_args_t& t) {
    tensor_return_value_t out;
    for (const TensorSpec& spec : compute_output_specs(a, t)) {
        out.push_back(create_device_tensor(spec, t.x.device()));
    }
    return out;
}

ttsl::hash::hash_t StatsDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<StatsDeviceOperation>, a.split.rows, a.split.width,
                                                      a.split.chunks, t.x.tensor_spec(), t.residual.has_value());
}

ApplyDeviceOperation::program_factory_t ApplyDeviceOperation::select_program_factory(const operation_attributes_t&,
                                                                                      const tensor_args_t&) {
    return program::ApplyProgramFactory{};
}

void ApplyDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    check_operand(t.x, "x");
    check_split(a.split, t.x);
    TT_FATAL(t.partials.dtype() == DataType::FLOAT32 && t.partials.padded_shape()[-1] == a.split.chunks * tile &&
                 t.partials.physical_volume() == (uint64_t) a.split.rows * tile * a.split.chunks * tile,
             "rms_norm_wide: the partials must be FLOAT32 [{} x {}] (got {} {})", a.split.rows * tile, a.split.chunks * tile,
             t.partials.padded_shape(), t.partials.dtype());
    if (t.weight.has_value()) {
        check_operand(*t.weight, "the weight");
        TT_FATAL(t.weight->padded_shape()[-1] == t.x.padded_shape()[-1] && t.weight->physical_volume() == (uint64_t) tile * t.x.padded_shape()[-1],
                 "rms_norm_wide: the weight must be one tile row of x's width (got {})", t.weight->padded_shape());
    }
    TT_FATAL(a.output_dtype == DataType::BFLOAT16 || a.output_dtype == DataType::FLOAT32, "rms_norm_wide: output dtype {}",
             a.output_dtype);
}

void ApplyDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

ApplyDeviceOperation::spec_return_value_t ApplyDeviceOperation::compute_output_specs(const operation_attributes_t& a,
                                                                                    const tensor_args_t& t) {
    return TensorSpec(t.x.logical_shape(), TensorLayout(a.output_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

ApplyDeviceOperation::tensor_return_value_t ApplyDeviceOperation::create_output_tensors(const operation_attributes_t& a,
                                                                                       const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t ApplyDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<ApplyDeviceOperation>, a.split.rows, a.split.width,
                                                      a.split.chunks, std::bit_cast<uint32_t>(a.eps), a.n, a.output_dtype,
                                                      t.x.tensor_spec(), t.weight.has_value(), t.weight.has_value() ? t.weight->dtype() : t.x.dtype());
}

FusedDeviceOperation::program_factory_t FusedDeviceOperation::select_program_factory(const operation_attributes_t&,
                                                                                      const tensor_args_t&) {
    return program::FusedProgramFactory{};
}

void FusedDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    check_operand(t.x, "x");
    check_split(a.split, t.x);
    check_operand(t.residual, "the residual");
    TT_FATAL(t.residual.padded_shape() == t.x.padded_shape() && t.residual.dtype() == t.x.dtype(),
             "rms_norm_wide: the residual must match x ({} {} vs {} {})", t.residual.padded_shape(), t.residual.dtype(),
             t.x.padded_shape(), t.x.dtype());
    if (t.weight.has_value()) {
        check_operand(*t.weight, "the weight");
        TT_FATAL(t.weight->padded_shape()[-1] == t.x.padded_shape()[-1] && t.weight->physical_volume() == (uint64_t) tile * t.x.padded_shape()[-1],
                 "rms_norm_wide: the weight must be one tile row of x's width (got {})", t.weight->padded_shape());
    }
    const auto grid = t.x.device()->compute_with_storage_grid_size();
    TT_FATAL(a.split.chunks <= RMS_NORM_WIDE_FUSED_MAX_CHUNKS && (uint64_t) a.split.rows * a.split.chunks <= (uint64_t) grid.x * grid.y,
             "rms_norm_wide: the one-pass form takes one unit a core and at most {} chunks a row ({} rows x {} chunks on {} cores)",
             RMS_NORM_WIDE_FUSED_MAX_CHUNKS, a.split.rows, a.split.chunks, grid.x * grid.y);
    TT_FATAL(a.output_dtype == DataType::BFLOAT16 || a.output_dtype == DataType::FLOAT32, "rms_norm_wide: output dtype {}",
             a.output_dtype);
}

void FusedDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

FusedDeviceOperation::spec_return_value_t FusedDeviceOperation::compute_output_specs(const operation_attributes_t& a,
                                                                                    const tensor_args_t& t) {
    return {TensorSpec(t.x.logical_shape(), TensorLayout(t.x.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
            TensorSpec(t.x.logical_shape(), TensorLayout(a.output_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG))};
}

FusedDeviceOperation::tensor_return_value_t FusedDeviceOperation::create_output_tensors(const operation_attributes_t& a,
                                                                                       const tensor_args_t& t) {
    tensor_return_value_t out;
    for (const TensorSpec& spec : compute_output_specs(a, t)) {
        out.push_back(create_device_tensor(spec, t.x.device()));
    }
    return out;
}

ttsl::hash::hash_t FusedDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<FusedDeviceOperation>, a.split.rows, a.split.width,
                                                      a.split.chunks, std::bit_cast<uint32_t>(a.eps), a.n, a.output_dtype,
                                                      t.x.tensor_spec(), t.weight.has_value(), t.weight.has_value() ? t.weight->dtype() : t.x.dtype());
}

namespace program {

FusedProgramFactory::cached_program_t FusedProgramFactory::create(const fused_attributes_t& a, const fused_tensors_t& t,
                                                                  std::vector<Tensor>& out) {
    Program program = CreateProgram();
    const split_t& s = a.split;
    const bool weighted = t.weight.has_value();
    const uint32_t most = chunk_tiles(s);
    const uint32_t units = s.rows * s.chunks;
    IDevice* device = t.x.device();
    const auto grid = device->compute_with_storage_grid_size();
    std::vector<CoreCoord> cores = grid_to_cores(units, grid.x, grid.y, true);
    std::set<CoreRange> ranges;
    for (const CoreCoord& core : cores) {
        ranges.insert(CoreRange(core));
    }
    const CoreRangeSet all(ranges);
    const DataType xd = t.x.dtype();
    make_cb(program, all, tt::CBIndex::c_0, most, xd);
    make_cb(program, all, tt::CBIndex::c_1, most, xd);
    make_cb(program, all, tt::CBIndex::c_2, 1, DataType::BFLOAT16);
    make_cb(program, all, tt::CBIndex::c_3, s.chunks, DataType::FLOAT32);
    make_cb(program, all, tt::CBIndex::c_4, most, xd);
    if (weighted) {
        make_cb(program, all, tt::CBIndex::c_5, most, t.weight->dtype());
        // the products of the whole chunk are formed before the weight pass reads them
        make_cb(program, all, tt::CBIndex::c_8, most, DataType::FLOAT32);
    }
    make_cb(program, all, tt::CBIndex::c_6, most, DataType::FLOAT32);
    make_cb(program, all, tt::CBIndex::c_7, 1, DataType::FLOAT32);
    make_cb(program, all, tt::CBIndex::c_16, 2, xd);
    make_cb(program, all, tt::CBIndex::c_17, 1, DataType::FLOAT32);
    make_cb(program, all, tt::CBIndex::c_18, 2, a.output_dtype);
    const uint32_t sem = CreateSemaphore(program, all, 0);

    const Tensor& w = weighted ? *t.weight : t.x;
    std::vector<uint32_t> reader_args, writer_args;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_args);
    TensorAccessorArgs(*t.residual.buffer()).append_to(reader_args);
    TensorAccessorArgs(*w.buffer()).append_to(reader_args);
    TensorAccessorArgs(*out[0].buffer()).append_to(writer_args);
    TensorAccessorArgs(*out[1].buffer()).append_to(writer_args);
    const uint32_t weight_flag = weighted ? 1u : 0u;
    KernelHandle reader = CreateMetaliumKernel(program, "rms_norm_wide_fused_reader", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_args,
        .named_compile_args = {{"width_tiles", s.width}, {"chunks", s.chunks}, {"weighted", weight_flag},
                               {"x_bytes", tile_bytes(xd)}, {"w_bytes", tile_bytes(w.dtype())}}});
    KernelHandle writer = CreateMetaliumKernel(program, "rms_norm_wide_fused_writer", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_args,
        .named_compile_args = {{"width_tiles", s.width}, {"chunks", s.chunks}, {"s_bytes", tile_bytes(xd)},
                               {"out_bytes", tile_bytes(a.output_dtype)}, {"part_bytes", tile_bytes(DataType::FLOAT32)},
                               {"sem_id", sem}}});
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest[tt::CBIndex::c_3] = UnpackToDestMode::UnpackToDestFp32;
    KernelHandle compute = CreateMetaliumKernel(program, "rms_norm_wide_fused_compute", all, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"width_tiles", s.width}, {"chunks", s.chunks}, {"weighted", weight_flag},
                               {"inv_n", std::bit_cast<uint32_t>(1.0f / static_cast<float>(a.n))},
                               {"eps", std::bit_cast<uint32_t>(a.eps)}}});

    for (uint32_t u = 0; u < units; ++u) {
        const CoreCoord& core = cores[u];
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(t.residual.buffer()->address()), static_cast<uint32_t>(w.buffer()->address()), u});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{u});
        std::vector<uint32_t> wargs{static_cast<uint32_t>(out[0].buffer()->address()), static_cast<uint32_t>(out[1].buffer()->address()), u};
        const uint32_t row = u / s.chunks;
        for (uint32_t k = 0; k < s.chunks; ++k) {
            const CoreCoord peer = device->worker_core_from_logical_core(cores[row * s.chunks + k]);
            wargs.push_back(static_cast<uint32_t>(peer.x));
            wargs.push_back(static_cast<uint32_t>(peer.y));
        }
        SetRuntimeArgs(program, writer, core, wargs);
    }
    return {std::move(program), shared_variables_t{reader, writer, std::move(cores)}};
}

void FusedProgramFactory::override_runtime_arguments(cached_program_t& cached, const fused_attributes_t&, const fused_tensors_t& t,
                                                     std::vector<Tensor>& out) {
    auto& program = cached.program;
    const auto& vars = cached.shared_variables;
    const Tensor& w = t.weight.has_value() ? *t.weight : t.x;
    for (const CoreCoord& core : vars.cores) {
        auto& reader = GetRuntimeArgs(program, vars.reader, core);
        reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
        reader[1] = static_cast<uint32_t>(t.residual.buffer()->address());
        reader[2] = static_cast<uint32_t>(w.buffer()->address());
        auto& writer = GetRuntimeArgs(program, vars.writer, core);
        writer[0] = static_cast<uint32_t>(out[0].buffer()->address());
        writer[1] = static_cast<uint32_t>(out[1].buffer()->address());
    }
}

StatsProgramFactory::cached_program_t StatsProgramFactory::create(const stats_attributes_t& a, const stats_tensors_t& t,
                                                                  std::vector<Tensor>& out) {
    Program program = CreateProgram();
    const split_t& s = a.split;
    const bool residual = t.residual.has_value();
    const uint32_t most = chunk_tiles(s);
    CoreRangeSet g1, g2;
    uint32_t n1 = 0, n2 = 0, cores = 0;
    const CoreRangeSet all = split_units(t.x.device(), s, g1, g2, n1, n2, cores);
    const DataType xd = t.x.dtype();
    make_cb(program, all, tt::CBIndex::c_0, residual ? 2 : most, xd);
    if (residual) {
        make_cb(program, all, tt::CBIndex::c_1, 2, xd);
        make_cb(program, all, tt::CBIndex::c_3, most, xd);
        make_cb(program, all, tt::CBIndex::c_16, 2, xd);
    }
    make_cb(program, all, tt::CBIndex::c_2, 1, DataType::BFLOAT16);
    make_cb(program, all, tt::CBIndex::c_4, most, DataType::FLOAT32);
    make_cb(program, all, tt::CBIndex::c_17, 2, DataType::FLOAT32);

    const Tensor& r = residual ? *t.residual : t.x;
    const Tensor& sum = residual ? out[1] : t.x;
    std::vector<uint32_t> reader_args, writer_args;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_args);
    TensorAccessorArgs(*r.buffer()).append_to(reader_args);
    TensorAccessorArgs(*sum.buffer()).append_to(writer_args);
    TensorAccessorArgs(*out[0].buffer()).append_to(writer_args);
    const uint32_t res = residual ? 1u : 0u;
    KernelHandle reader = CreateMetaliumKernel(program, "rms_norm_wide_stats_reader", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_args,
        .named_compile_args = {{"width_tiles", s.width}, {"chunks", s.chunks}, {"residual", res}, {"x_bytes", tile_bytes(xd)},
                               {"r_bytes", tile_bytes(r.dtype())}}});
    KernelHandle writer = CreateMetaliumKernel(program, "rms_norm_wide_stats_writer", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_args,
        .named_compile_args = {{"width_tiles", s.width}, {"chunks", s.chunks}, {"residual", res}, {"s_bytes", tile_bytes(sum.dtype())},
                               {"part_bytes", tile_bytes(DataType::FLOAT32)}}});
    KernelHandle compute = CreateMetaliumKernel(program, "rms_norm_wide_stats_compute", all, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .math_approx_mode = false,
        .named_compile_args = {{"width_tiles", s.width}, {"chunks", s.chunks}, {"residual", res}}});

    uint32_t first = 0;
    for (const CoreCoord& core : corerange_to_cores(all, cores)) {
        const uint32_t last = first + (g1.contains(core) ? n1 : n2);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(r.buffer()->address()), first, last});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{first, last});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(sum.buffer()->address()),
            static_cast<uint32_t>(out[0].buffer()->address()), first, last});
        first = last;
    }
    return {std::move(program), shared_variables_t{reader, writer, all}};
}

void StatsProgramFactory::override_runtime_arguments(cached_program_t& cached, const stats_attributes_t&, const stats_tensors_t& t,
                                                     std::vector<Tensor>& out) {
    auto& program = cached.program;
    const auto& vars = cached.shared_variables;
    const bool residual = t.residual.has_value();
    const Tensor& r = residual ? *t.residual : t.x;
    const Tensor& sum = residual ? out[1] : t.x;
    for (const CoreRange& range : vars.all_cores.ranges()) {
        for (const CoreCoord& core : range) {
            auto& reader = GetRuntimeArgs(program, vars.reader, core);
            reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
            reader[1] = static_cast<uint32_t>(r.buffer()->address());
            auto& writer = GetRuntimeArgs(program, vars.writer, core);
            writer[0] = static_cast<uint32_t>(sum.buffer()->address());
            writer[1] = static_cast<uint32_t>(out[0].buffer()->address());
        }
    }
}

ApplyProgramFactory::cached_program_t ApplyProgramFactory::create(const apply_attributes_t& a, const apply_tensors_t& t, Tensor& out) {
    Program program = CreateProgram();
    const split_t& s = a.split;
    const bool weighted = t.weight.has_value();
    CoreRangeSet g1, g2;
    uint32_t n1 = 0, n2 = 0, cores = 0;
    const CoreRangeSet all = split_units(t.x.device(), s, g1, g2, n1, n2, cores);
    make_cb(program, all, tt::CBIndex::c_0, 2, t.x.dtype());
    make_cb(program, all, tt::CBIndex::c_1, s.chunks, DataType::FLOAT32);
    if (weighted) {
        make_cb(program, all, tt::CBIndex::c_2, 2, t.weight->dtype());
        make_cb(program, all, tt::CBIndex::c_4, 2, DataType::FLOAT32);
    }
    make_cb(program, all, tt::CBIndex::c_3, 1, DataType::FLOAT32);
    make_cb(program, all, tt::CBIndex::c_16, 2, a.output_dtype);

    const Tensor& w = weighted ? *t.weight : t.x;
    std::vector<uint32_t> reader_args, writer_args;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_args);
    TensorAccessorArgs(*t.partials.buffer()).append_to(reader_args);
    TensorAccessorArgs(*w.buffer()).append_to(reader_args);
    TensorAccessorArgs(*out.buffer()).append_to(writer_args);
    const uint32_t weight_flag = weighted ? 1u : 0u;
    KernelHandle reader = CreateMetaliumKernel(program, "rms_norm_wide_apply_reader", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_args,
        .named_compile_args = {{"width_tiles", s.width}, {"chunks", s.chunks}, {"weighted", weight_flag},
                               {"x_bytes", tile_bytes(t.x.dtype())}, {"part_bytes", tile_bytes(DataType::FLOAT32)},
                               {"w_bytes", tile_bytes(w.dtype())}}});
    KernelHandle writer = CreateMetaliumKernel(program, "rms_norm_wide_apply_writer", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_args,
        .named_compile_args = {{"width_tiles", s.width}, {"chunks", s.chunks}, {"out_bytes", tile_bytes(a.output_dtype)}}});
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest[tt::CBIndex::c_1] = UnpackToDestMode::UnpackToDestFp32;
    KernelHandle compute = CreateMetaliumKernel(program, "rms_norm_wide_apply_compute", all, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"width_tiles", s.width}, {"chunks", s.chunks}, {"weighted", weight_flag},
                               {"inv_n", std::bit_cast<uint32_t>(1.0f / static_cast<float>(a.n))},
                               {"eps", std::bit_cast<uint32_t>(a.eps)}}});

    uint32_t first = 0;
    for (const CoreCoord& core : corerange_to_cores(all, cores)) {
        const uint32_t last = first + (g1.contains(core) ? n1 : n2);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(t.partials.buffer()->address()), static_cast<uint32_t>(w.buffer()->address()), first, last});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{first, last});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(out.buffer()->address()), first, last});
        first = last;
    }
    return {std::move(program), shared_variables_t{reader, writer, all}};
}

void ApplyProgramFactory::override_runtime_arguments(cached_program_t& cached, const apply_attributes_t&, const apply_tensors_t& t,
                                                     Tensor& out) {
    auto& program = cached.program;
    const auto& vars = cached.shared_variables;
    const Tensor& w = t.weight.has_value() ? *t.weight : t.x;
    for (const CoreRange& range : vars.all_cores.ranges()) {
        for (const CoreCoord& core : range) {
            auto& reader = GetRuntimeArgs(program, vars.reader, core);
            reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
            reader[1] = static_cast<uint32_t>(t.partials.buffer()->address());
            reader[2] = static_cast<uint32_t>(w.buffer()->address());
            GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(out.buffer()->address());
        }
    }
}

} // namespace program

} // namespace rms_norm_wide_device

namespace {

rms_norm_wide_device::split_t split_of(const Tensor& x, uint32_t chunks) {
    const uint32_t width = x.padded_shape()[-1] / tt::constants::TILE_WIDTH;
    const uint32_t rows = static_cast<uint32_t>(x.physical_volume() / x.padded_shape()[-1] / tt::constants::TILE_HEIGHT);
    return {rows, width, chunks};
}

} // namespace

std::vector<Tensor> rms_norm_wide_stats(const Tensor& x, const std::optional<const Tensor>& residual, uint32_t chunks) {
    return ttnn::device_operation::detail::launch<rms_norm_wide_device::StatsDeviceOperation>(
        rms_norm_wide_device::stats_attributes_t{split_of(x, chunks)}, rms_norm_wide_device::stats_tensors_t{x, residual});
}

std::vector<Tensor> rms_norm_wide_fused(const Tensor& x, const Tensor& residual, const std::optional<const Tensor>& weight, float eps,
                                        uint32_t chunks) {
    return ttnn::device_operation::detail::launch<rms_norm_wide_device::FusedDeviceOperation>(
        rms_norm_wide_device::fused_attributes_t{split_of(x, chunks), eps, static_cast<uint32_t>(x.logical_shape()[-1]), x.dtype()},
        rms_norm_wide_device::fused_tensors_t{x, residual, weight});
}

Tensor rms_norm_wide_apply(const Tensor& x, const Tensor& partials, const std::optional<const Tensor>& weight, float eps,
                           DataType output_dtype, uint32_t chunks) {
    return ttnn::device_operation::detail::launch<rms_norm_wide_device::ApplyDeviceOperation>(
        rms_norm_wide_device::apply_attributes_t{split_of(x, chunks), eps, static_cast<uint32_t>(x.logical_shape()[-1]), output_dtype},
        rms_norm_wide_device::apply_tensors_t{x, partials, weight});
}

} // namespace ttggml

namespace {

thread_local ggml_metalium_rms_norm_wide_pending * t_pending = nullptr;

// GGML_METALIUM_PREFILL_NORM_WIDE_FUSED: unset follows the prefill_norm_wide_fused verdict.
ggml_metalium_arch_switch fused_switch() {
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_PREFILL_NORM_WIDE_FUSED");
    return setting;
}

ggml_metalium_arch_switch wide_switch() {
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_PREFILL_NORM_WIDE");
    return setting;
}

bool interleaved_dram(const ttnn::Tensor & t) {
    using tt::tt_metal::BufferType;
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;
    using tt::tt_metal::TensorMemoryLayout;
    return t.storage_type() == ttnn::StorageType::DEVICE && t.layout() == Layout::TILE && !t.is_sharded() &&
        t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED && t.memory_config().buffer_type() == BufferType::DRAM &&
        t.tensor_spec().tile().get_height() == tt::constants::TILE_HEIGHT && t.tensor_spec().tile().get_width() == tt::constants::TILE_WIDTH &&
        (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32);
}

// x is the held sum itself: the same device buffer, read with the same shape and dtype.
bool holds_sum_of(const ggml_metalium_rms_norm_wide_pending & held, const ttnn::Tensor & x) {
    return held.sum.has_value() && held.sum->is_allocated() && held.sum->device() == x.device() && held.sum->buffer() == x.buffer() &&
        held.sum->logical_shape() == x.logical_shape() && held.sum->padded_shape() == x.padded_shape() && held.sum->dtype() == x.dtype();
}

// The column chunks a row x takes on the wide norm, or 0 where the path is off or refuses it (`take` marks the path taken).
uint32_t wide_chunks(ttnn::IDevice * device, const ttnn::Tensor & x, bool take) {
    if (wide_switch() == ggml_metalium_arch_switch::off || !interleaved_dram(x) || x.logical_shape()[-1] % tt::constants::TILE_WIDTH != 0) {
        return 0;
    }
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t cores = static_cast<uint32_t>(grid.x * grid.y);
    const uint32_t width_tiles = x.padded_shape()[-1] / tt::constants::TILE_WIDTH;
    const uint32_t row_tiles = static_cast<uint32_t>(x.physical_volume() / x.padded_shape()[-1] / tt::constants::TILE_HEIGHT);
    const char * refusal = ggml_metalium_prefill_norm_wide_refusal(row_tiles, width_tiles, cores);
    if (refusal != nullptr) {
        metalium_log_once(fmt::format("RMS norm {} x {} tiles: not wide: {}", row_tiles, width_tiles, refusal));
        return 0;
    }
    std::vector<ggml_metalium_arch_path> unmarked;
    std::optional<ggml_metalium_taken_collector_scope> quiet;
    if (!take) {
        quiet.emplace(unmarked);
    }
    const char * reason = nullptr;
    if (!ggml_metalium_prefill_norm_wide_admits(wide_switch(), metalium_device_admission(device), &reason)) {
        return 0;
    }
    const uint32_t chunks = ggml_metalium_prefill_norm_wide_chunks(row_tiles, width_tiles, cores);
    metalium_log_once(fmt::format("RMS norm {} x {} tiles: wide, {} chunks a row over {} cores (interleaved: {})", row_tiles,
                                  width_tiles, chunks, std::min(row_tiles * chunks, cores), std::min(row_tiles, cores)));
    return chunks;
}

} // namespace

ggml_metalium_rms_norm_wide_graph_scope::ggml_metalium_rms_norm_wide_graph_scope(ggml_metalium_rms_norm_wide_pending & pending)
    : pending_(pending), outer_(t_pending) {
    t_pending = &pending_;
}

ggml_metalium_rms_norm_wide_graph_scope::~ggml_metalium_rms_norm_wide_graph_scope() {
    pending_.clear();
    t_pending = outer_;
}

std::optional<ttnn::Tensor> ggml_metalium_rms_norm_wide_add(ttnn::IDevice * device, const ttnn::Tensor & a, const ttnn::Tensor & b) {
    if (t_pending == nullptr || !interleaved_dram(b) || b.padded_shape() != a.padded_shape() || b.logical_shape() != a.logical_shape() ||
        b.dtype() != a.dtype()) {
        return std::nullopt;
    }
    const uint32_t chunks = wide_chunks(device, a, true);
    if (chunks == 0) {
        return std::nullopt;
    }
    ggml_metalium_rms_norm_wide_pending & held = *t_pending;
    held.clear();
    std::vector<ttnn::Tensor> stats = ttggml::rms_norm_wide_stats(a, b, chunks);
    held.sum = stats[1];
    held.partials = stats[0];
    held.chunks = chunks;
    return stats[1];
}

std::optional<ttnn::Tensor> ggml_metalium_rms_norm_wide_add_norm(ttnn::IDevice * device, const ttnn::Tensor & a,
                                                                 const ttnn::Tensor & b, float eps,
                                                                 const std::optional<const ttnn::Tensor> & weight) {
    if (t_pending == nullptr || !interleaved_dram(b) || b.padded_shape() != a.padded_shape() || b.logical_shape() != a.logical_shape() ||
        b.dtype() != a.dtype() ||
        (weight.has_value() && (!interleaved_dram(*weight) || weight->logical_shape()[-1] != a.logical_shape()[-1] ||
                                weight->physical_volume() != (uint64_t) weight->padded_shape()[-1] * tt::constants::TILE_HEIGHT))) {
        return std::nullopt;
    }
    const uint32_t chunks = wide_chunks(device, a, false);
    if (chunks == 0 || chunks > ttggml::RMS_NORM_WIDE_FUSED_MAX_CHUNKS) {
        return std::nullopt;
    }
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t row_tiles = static_cast<uint32_t>(a.physical_volume() / a.padded_shape()[-1] / tt::constants::TILE_HEIGHT);
    if ((uint64_t) row_tiles * chunks > (uint64_t) grid.x * grid.y ||
        ggml_metalium_prefill_norm_wide_fused_refusal(fused_switch(), metalium_device_admission(device)) != nullptr) {
        return std::nullopt;
    }
    wide_chunks(device, a, true);
    ggml_metalium_rms_norm_wide_pending & held = *t_pending;
    held.clear();
    std::vector<ttnn::Tensor> out = ttggml::rms_norm_wide_fused(a, b, weight, eps, chunks);
    held.sum = out[0];
    held.normed = out[1];
    held.eps = eps;
    if (weight.has_value()) {
        held.weight = *weight;
    }
    return out[0];
}

std::optional<ttnn::Tensor> ggml_metalium_rms_norm_wide(ttnn::IDevice * device, const ttnn::Tensor & x, float eps,
                                                        const std::optional<const ttnn::Tensor> & weight) {
    if (weight.has_value() && (!interleaved_dram(*weight) || weight->logical_shape()[-1] != x.logical_shape()[-1] ||
                               weight->physical_volume() != (uint64_t) weight->padded_shape()[-1] * tt::constants::TILE_HEIGHT)) {
        return std::nullopt;
    }
    if (t_pending != nullptr && holds_sum_of(*t_pending, x)) {
        ggml_metalium_rms_norm_wide_pending & held = *t_pending;
        if (held.normed.has_value() && held.eps == eps && held.weight.has_value() == weight.has_value() &&
            (!weight.has_value() || held.weight->buffer() == weight->buffer())) {
            const ttnn::Tensor normed = *held.normed;
            held.clear();
            return normed;
        }
        if (held.partials.has_value()) {
            const ttnn::Tensor partials = *held.partials;
            const uint32_t chunks = held.chunks;
            held.clear();
            return ttggml::rms_norm_wide_apply(x, partials, weight, eps, x.dtype(), chunks);
        }
        held.clear();   // the norm of the sum asks another eps or weight: run the two programs on the sum as written
    }
    const uint32_t chunks = wide_chunks(device, x, true);
    if (chunks == 0) {
        return std::nullopt;
    }
    const std::vector<ttnn::Tensor> stats = ttggml::rms_norm_wide_stats(x, std::nullopt, chunks);
    return ttggml::rms_norm_wide_apply(x, stats[0], weight, eps, x.dtype(), chunks);
}
