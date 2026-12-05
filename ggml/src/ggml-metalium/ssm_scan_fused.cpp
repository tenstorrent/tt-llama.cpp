// SPDX-License-Identifier: MIT

#include "ssm_scan_fused.hpp"

#include <algorithm>
#include <string>
#include <tuple>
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

namespace ssm_scan_fused_device {

namespace {

constexpr uint32_t tile_bytes = ggml_metalium_ssm_scan_fused_tile_bytes;
constexpr uint32_t dram_read_alignment = 64;   // the reader's DRAM block

// The program's circular buffers, at the indices the kernels name. The SFPU reads the state, x, dt, A, dt', dA, B, C
// and the carry, which unpack to DEST in FP32; the reduce reads its own four through srcA / srcB; the reader's and the
// writer's scratch are never pushed. The sizes are the plan's (ggml_metalium_ssm_scan_fused_l1_bytes).
struct circular_buffer {
    tt::CBIndex index;
    uint32_t tiles;
    bool fp32_to_dest;
};

std::vector<circular_buffer> circular_buffers(const operation_attributes_t & a, uint32_t units_max) {
    using CB = tt::CBIndex;
    const bool store = a.form == ggml_metalium_ssm_scan_state_form::store;
    const uint32_t tiles_per_unit = a.d_state / 32, group_tiles = store ? 1 : tiles_per_unit;
    std::vector<circular_buffer> cbs = {
        {CB::c_0, 2 * tiles_per_unit, true},    // state, a unit twice (the first token)
        {CB::c_1, 2 * tiles_per_unit, true},    // x columns, a unit twice
        {CB::c_2, 1, true},                     // dt column
        {CB::c_3, 1, true},                     // A column
        {CB::c_4, 1, true},                     // dt' column
        {CB::c_5, 1, true},                     // dA column
        {CB::c_6, group_tiles, true},           // B rows
        {CB::c_7, group_tiles, true},           // C rows
        {CB::c_8, tiles_per_unit, false},       // selectors
        {CB::c_9, 1, false},                    // ones column
        {CB::c_10, tiles_per_unit, false},      // P = S' * C
        {CB::c_11, 1, false},                   // Q
        {CB::c_16, 2, false},                   // new state
        {CB::c_17, 2, false},                   // y column
        {CB::c_24, 1, false},                   // reader: DRAM block staging
        {CB::c_25, ggml_metalium_ssm_scan_fused_value_tiles(units_max, a.d_state), false},   // reader: a token's values
        {CB::c_26, store ? units_max : 1, false},                                          // writer: y rows
        {CB::c_27, ggml_metalium_ssm_scan_fused_index_tiles(a.seqs, units_max), false},     // reader: ids, A
        {CB::c_28, 1, false},                                                               // reader: row reads of x, B, C
        {CB::c_13, 1, true},                    // the gate form: y before the gate
        {CB::c_14, 2, true},                    // the gate form: x and z columns
        {CB::c_15, 1, true},                    // the gate form: D column
    };
    if (a.tokens > 1) {
        cbs.push_back({CB::c_12, units_max * tiles_per_unit, true});   // the carry: every unit's state between tokens
    }
    return cbs;
}

// The elements each operand spans for one token: x (d_inner), dt and A (n_head), B and C (n_group x d_state), the ids
// (one per sequence).
std::array<uint64_t, operand_count> operand_extents(const operation_attributes_t& a) {
    const uint64_t d_inner = uint64_t(a.head_dim) * a.n_head, rows = uint64_t(a.n_group) * a.d_state;
    return {d_inner, a.n_head, a.n_head, rows, rows, a.seqs};
}

std::array<const Tensor*, operand_count> operands(const tensor_args_t& t) {
    return {&t.x, &t.dt, &t.A, &t.B, &t.C, &t.ids};
}

constexpr std::array<const char*, operand_count> operand_names = {"x", "dt", "a", "b", "c", "ids"};

// How the reader addresses an operand (kernels/ssm_scan_fused_reader.cpp, operand_layout and locate).
void add_operand_layout(std::unordered_map<std::string, uint32_t>& args, const char* name, const Tensor& t, uint32_t first,
                        uint32_t token_stride, uint32_t seq_stride) {
    const auto& shape = t.logical_shape();
    const std::string prefix(name);
    args[prefix + "_elem"] = t.element_size();
    args[prefix + "_tiled"] = t.layout() == Layout::TILE ? 1 : 0;
    args[prefix + "_ne0"] = shape[-1];
    args[prefix + "_ne1"] = shape.rank() >= 2 ? shape[-2] : 1;
    args[prefix + "_first"] = first;
    args[prefix + "_token"] = token_stride;
    args[prefix + "_seq"] = seq_stride;
    args[prefix + "_page"] = static_cast<uint32_t>(t.buffer()->aligned_page_size());
}

} // namespace

SsmScanFusedDeviceOperation::program_factory_t SsmScanFusedDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::SsmScanFusedProgramFactory{};
}

void SsmScanFusedDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const uint32_t d_inner = a.head_dim * a.n_head, tiles_per_unit = a.d_state / 32;
    const bool store = a.form == ggml_metalium_ssm_scan_state_form::store;
    TT_FATAL(a.d_state >= 32 && a.d_state % 32 == 0 && 32 % tiles_per_unit == 0 && a.head_dim % 32 == 0 &&
                 a.n_group >= 1 && a.n_head % a.n_group == 0,
             "ssm_scan_fused: d_state {} (a multiple of 32 whose 32-value count divides 32), head_dim {} (a multiple of 32), "
             "n_head {} over n_group {}",
             a.d_state, a.head_dim, a.n_head, a.n_group);
    TT_FATAL(a.tokens >= 1 && a.seqs >= 1 && a.snapshots >= 1 && (!store || (a.seqs == 1 && a.snapshots == 1 && a.tokens < 32)),
             "ssm_scan_fused: {} tokens x {} sequences at {} snapshots (the store form: one sequence, one snapshot, under 32 "
             "tokens)", a.tokens, a.seqs, a.snapshots);
    TT_FATAL(!a.gate || (store && a.tokens == 1 && a.seqs == 1), "ssm_scan_fused: the gate form is one token of one sequence in a store");
    if (a.gate) {
        for (const auto & [operand, first, extent, name] : {std::tuple<const Tensor*, uint32_t, uint64_t, const char*>{&t.z, a.z_first,
                 uint64_t(a.head_dim) * a.n_head, "z"}, {&t.D, a.d_first, a.n_head, "D"}}) {
            TT_FATAL(operand->storage_type() == StorageType::DEVICE && operand->buffer() != nullptr && !operand->is_sharded() &&
                         operand->layout() == Layout::TILE &&
                         (operand->dtype() == DataType::BFLOAT16 || operand->dtype() == DataType::FLOAT32) &&
                         uint64_t(first) + extent <= operand->logical_volume(),
                     "ssm_scan_fused: the gate's {} must be an interleaved BFLOAT16 / FLOAT32 TILE tensor holding {} elements from {}",
                     name, extent, first);
        }
    }
    const auto extents = operand_extents(a);
    const auto inputs = operands(t);
    for (uint32_t i = 0; i < operand_count; ++i) {
        const Tensor& operand = *inputs[i];
        TT_FATAL(operand.storage_type() == StorageType::DEVICE && operand.buffer() != nullptr && !operand.is_sharded(),
                 "ssm_scan_fused: operand {} must be an interleaved device tensor", operand_names[i]);
        const bool ids = i == operand_ids;
        const DataType dtype = operand.dtype();
        TT_FATAL(ids ? (dtype == DataType::UINT32 || dtype == DataType::INT32)
                     : (dtype == DataType::BFLOAT16 || dtype == DataType::FLOAT32),
                 "ssm_scan_fused: operand {} has dtype {}", operand_names[i], dtype);
        TT_FATAL(operand.layout() == Layout::TILE || (ids && operand.layout() == Layout::ROW_MAJOR),
                 "ssm_scan_fused: operand {} must be TILE (the ids may be ROW_MAJOR)", operand_names[i]);
        const Tile tile = operand.tensor_spec().tile();
        TT_FATAL(operand.layout() != Layout::TILE || (tile.get_height() == 32 && tile.get_width() == 32),
                 "ssm_scan_fused: operand {} must be in 32 x 32 tiles", operand_names[i]);
        const uint64_t last = uint64_t(a.first[i]) + uint64_t(a.seqs - 1) * a.seq_stride[i] +
                              uint64_t(a.tokens - 1) * a.token_stride[i] + extents[i];
        TT_FATAL(last <= operand.logical_volume(), "ssm_scan_fused: operand {} elements up to {} exceed its {}", operand_names[i],
                 last, operand.logical_volume());
    }
    const Tensor& state = t.state;
    TT_FATAL(state.storage_type() == StorageType::DEVICE && state.buffer() != nullptr && !state.is_sharded() &&
                 state.layout() == Layout::TILE,
             "ssm_scan_fused: the state must be an interleaved TILE device tensor");
    const auto s = state.logical_shape();
    if (store) {
        TT_FATAL(state.dtype() == DataType::FLOAT32 && s.rank() == 4 && s[0] == 1 && a.store_row < s[1] &&
                     uint64_t(s[2]) * s[3] == uint64_t(d_inner) * a.d_state && s[3] == 32,
                 "ssm_scan_fused: the store must be the FLOAT32 row fold [1, rows, {} / 32, 32] holding row {} (got {} {})",
                 uint64_t(d_inner) * a.d_state, a.store_row, s, state.dtype());
    } else {
        TT_FATAL((state.dtype() == DataType::BFLOAT16 || state.dtype() == DataType::FLOAT32) && s.rank() == 4 &&
                     s[1] == a.n_head && s[2] == a.head_dim && s[3] == a.d_state,
                 "ssm_scan_fused: a plain state must be [rows, {}, {}, {}] BFLOAT16 or FLOAT32 (got {} {})",
                 a.n_head, a.head_dim, a.d_state, s, state.dtype());
    }
    TT_FATAL(state.buffer()->aligned_page_size() % dram_read_alignment == 0,
             "ssm_scan_fused: the state's pages ({} B) are not whole DRAM read blocks", state.buffer()->aligned_page_size());
}

void SsmScanFusedDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

SsmScanFusedDeviceOperation::spec_return_value_t SsmScanFusedDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t&) {
    const uint32_t rows = a.form == ggml_metalium_ssm_scan_state_form::store
        ? a.tokens : a.tokens * a.seqs + a.snapshots * a.seqs * a.d_state;
    return TensorSpec(
        ttnn::Shape({1, 1, rows, a.head_dim * a.n_head}),
        TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), a.output_mem_config));
}

SsmScanFusedDeviceOperation::tensor_return_value_t SsmScanFusedDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.state.device());
}

ttsl::hash::hash_t SsmScanFusedDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<SsmScanFusedDeviceOperation>, a.d_state, a.head_dim, a.n_head, a.n_group, a.tokens, a.seqs,
        a.snapshots, a.form, a.first, a.token_stride, a.seq_stride, a.fidelity, a.output_mem_config, a.gate, a.z_first, a.d_first,
        t.x.tensor_spec(), t.dt.tensor_spec(), t.A.tensor_spec(), t.B.tensor_spec(), t.C.tensor_spec(), t.ids.tensor_spec(),
        t.state.tensor_spec(), t.z.tensor_spec(), t.D.tensor_spec());
}

namespace program {

SsmScanFusedProgramFactory::cached_program_t SsmScanFusedProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    const bool plain = a.form == ggml_metalium_ssm_scan_state_form::plain;
    const uint32_t d_inner = a.head_dim * a.n_head, units = d_inner / 32, tiles_per_unit = a.d_state / 32;

    IDevice* device = t.state.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_1, units_per_core_2] = split_work_to_cores(grid, units);
    const uint32_t units_max = ggml_metalium_ssm_scan_fused_units_max(units, static_cast<uint32_t>(grid.x * grid.y));
    TT_FATAL(units_per_core_1 == units_max, "ssm_scan_fused: the split gives a core {} units where the plan counted {}",
             units_per_core_1, units_max);

    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    uint64_t l1_bytes = 0;
    for (const circular_buffer& cb : circular_buffers(a, units_max)) {
        CreateCircularBuffer(program, all_cores,
            CircularBufferConfig(cb.tiles * tile_bytes, {{cb.index, tt::DataFormat::Float32}}).set_page_size(cb.index, tile_bytes));
        if (cb.fp32_to_dest) {
            unpack_to_dest[cb.index] = UnpackToDestMode::UnpackToDestFp32;
        }
        l1_bytes += uint64_t(cb.tiles) * tile_bytes;
    }
    TT_FATAL(l1_bytes == ggml_metalium_ssm_scan_fused_l1_bytes(tiles_per_unit, a.form, a.tokens, a.seqs, units_max),
             "ssm_scan_fused: the circular buffers ({} B) are not the footprint the plan checked", l1_bytes);

    const auto inputs = operands(t);
    // One token of one sequence with x, B and C each read as runs of 32 that start a tile row: their runs are two face-row
    // reads each, into one tile of staging (the core's x units, its groups' B and C runs), not the element gather.
    auto rows_of = [&](uint32_t i) {
        const auto& shape = inputs[i]->logical_shape();
        return inputs[i]->layout() == Layout::TILE && a.first[i] % 32 == 0 &&
               (shape[-1] % 32 == 0 || inputs[i]->logical_volume() == uint64_t(shape[-1]));
    };
    const uint32_t heads_max = (units_max * 32 + a.head_dim - 1) / a.head_dim + 1;
    const uint32_t groups_max = std::min(a.n_group, heads_max);
    const auto& z_shape = t.z.logical_shape();
    const bool z_rows = !a.gate || (t.z.layout() == Layout::TILE && a.z_first % 32 == 0 &&
                                    (z_shape[-1] % 32 == 0 || t.z.logical_volume() == uint64_t(z_shape[-1])));
    const bool rows = a.tokens == 1 && a.seqs == 1 && rows_of(operand_x) && rows_of(operand_b) && rows_of(operand_c) && z_rows &&
                      (a.gate ? 4 : 2) * units_max + 4 * groups_max * tiles_per_unit < tile_bytes / dram_read_alignment;
    std::unordered_map<std::string, uint32_t> reader_args = {
        {"d_state", a.d_state}, {"head_dim", a.head_dim}, {"heads_per_group", a.n_head / a.n_group},
        {"tokens", a.tokens}, {"seqs", a.seqs},
        {"state_plain", plain ? 1u : 0u}, {"state_elem", t.state.element_size()},
        {"state_rows", plain ? t.state.logical_shape()[0] : t.state.logical_shape()[1]},
        {"units_per_row", units}, {"state_page", static_cast<uint32_t>(t.state.buffer()->aligned_page_size())},
        {"rows", rows ? 1u : 0u}, {"gate", a.gate ? 1u : 0u},
    };
    std::vector<uint32_t> reader_accessors;
    for (uint32_t i = 0; i < operand_count; ++i) {
        add_operand_layout(reader_args, operand_names[i], *inputs[i], a.first[i], a.token_stride[i], a.seq_stride[i]);
        TensorAccessorArgs(*inputs[i]->buffer()).append_to(reader_accessors);
    }
    TensorAccessorArgs(*t.state.buffer()).append_to(reader_accessors);
    add_operand_layout(reader_args, "z", t.z, a.z_first, 0, 0);
    add_operand_layout(reader_args, "d", t.D, a.d_first, 0, 0);
    TensorAccessorArgs(*t.z.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.D.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);
    TensorAccessorArgs(*t.state.buffer()).append_to(writer_accessors);

    KernelHandle reader = CreateMetaliumKernel(program, "ssm_scan_fused_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = reader_args});
    KernelHandle writer = CreateMetaliumKernel(program, "ssm_scan_fused_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"d_state", a.d_state}, {"d_inner", d_inner}, {"state_plain", plain ? 1u : 0u},
                               {"tokens", a.tokens}, {"seqs", a.seqs}, {"snapshots", a.snapshots}}});
    KernelHandle compute = CreateMetaliumKernel(program, "ssm_scan_fused_compute", all_cores, ComputeConfig{
        .math_fidelity = a.fidelity, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"d_state", a.d_state}, {"head_dim", a.head_dim}, {"heads_per_group", a.n_head / a.n_group},
                               {"state_plain", plain ? 1u : 0u}, {"tokens", a.tokens}, {"seqs", a.seqs},
                               {"snapshots", a.snapshots}, {"gate", a.gate ? 1u : 0u}}});

    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, num_cores);
    uint32_t unit_first = 0;
    for (const CoreCoord& core : cores) {
        const uint32_t unit_last = unit_first + (core_group_1.contains(core) ? units_per_core_1 : units_per_core_2);
        std::vector<uint32_t> reader_runtime;
        for (const Tensor* operand : inputs) {
            reader_runtime.push_back(static_cast<uint32_t>(operand->buffer()->address()));
        }
        reader_runtime.insert(reader_runtime.end(),
            {static_cast<uint32_t>(t.state.buffer()->address()), unit_first, unit_last,
             static_cast<uint32_t>(t.z.buffer()->address()), static_cast<uint32_t>(t.D.buffer()->address())});
        SetRuntimeArgs(program, reader, core, reader_runtime);
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{unit_first, unit_last});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()),
            static_cast<uint32_t>(t.state.buffer()->address()), a.store_row, unit_first, unit_last});
        unit_first = unit_last;
    }
    return {std::move(program), shared_variables_t{reader, writer, all_cores}};
}

void SsmScanFusedProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    const auto inputs = operands(t);
    for (const CoreRange& range : vars.all_cores.ranges()) {
        for (const CoreCoord& core : range) {
            auto& reader = GetRuntimeArgs(program, vars.reader, core);
            for (uint32_t i = 0; i < operand_count; ++i) {
                reader[i] = static_cast<uint32_t>(inputs[i]->buffer()->address());
            }
            reader[operand_count] = static_cast<uint32_t>(t.state.buffer()->address());
            reader[operand_count + 3] = static_cast<uint32_t>(t.z.buffer()->address());
            reader[operand_count + 4] = static_cast<uint32_t>(t.D.buffer()->address());
            auto& writer = GetRuntimeArgs(program, vars.writer, core);
            writer[0] = static_cast<uint32_t>(output.buffer()->address());
            writer[1] = static_cast<uint32_t>(t.state.buffer()->address());
            writer[2] = a.store_row;
        }
    }
}

} // namespace program

} // namespace ssm_scan_fused_device

ttnn::Tensor ssm_scan_fused(
    const ssm_scan_fused_device::operation_attributes_t& attributes,
    const ssm_scan_fused_device::tensor_args_t& tensors) {
    return ttnn::device_operation::detail::launch<ssm_scan_fused_device::SsmScanFusedDeviceOperation>(attributes, tensors);
}

} // namespace ttggml
