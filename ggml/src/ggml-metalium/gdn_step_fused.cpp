// SPDX-License-Identifier: MIT

#include "gdn_step_fused.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "impl/program/program_impl.hpp"
#include "tt-metalium/circular_buffer_constants.h"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/circular_buffer.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace {

constexpr uint32_t tile_bytes = ggml_metalium_ssm_scan_fused_tile_bytes;
constexpr uint32_t dram_read_alignment = 64;   // the reader's DRAM blocks and pages

// A circular buffer of a fused GDN program, at the index its kernels name, in FLOAT32 tiles; the compute unpacks the
// ones it reads to DEST in FP32.
struct circular_buffer {
    tt::CBIndex index;
    uint32_t tiles;
    bool fp32_to_dest;
};

// The buffers on every core of the program; returns their bytes and sets the unpack mode of the ones the compute reads.
uint64_t create_circular_buffers(Program & program, const CoreRangeSet & cores, const std::vector<circular_buffer> & buffers,
                                 std::vector<UnpackToDestMode> & unpack_to_dest) {
    unpack_to_dest.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    uint64_t l1_bytes = 0;
    for (const circular_buffer & cb : buffers) {
        CreateCircularBuffer(program, cores,
            CircularBufferConfig(cb.tiles * tile_bytes, {{cb.index, tt::DataFormat::Float32}}).set_page_size(cb.index, tile_bytes));
        if (cb.fp32_to_dest) {
            unpack_to_dest[cb.index] = UnpackToDestMode::UnpackToDestFp32;
        }
        l1_bytes += uint64_t(cb.tiles) * tile_bytes;
    }
    return l1_bytes;
}

// How the reader addresses an operand (kernels/gdn_step_fused_reader.cpp, operand_layout and locate).
void add_operand_layout(std::unordered_map<std::string, uint32_t>& args, const char* name, const Tensor& t, uint32_t first) {
    const auto& shape = t.logical_shape();
    const std::string prefix(name);
    args[prefix + "_elem"] = t.element_size();
    args[prefix + "_tiled"] = t.layout() == Layout::TILE ? 1 : 0;
    args[prefix + "_ne0"] = shape[-1];
    args[prefix + "_ne1"] = shape.rank() >= 2 ? shape[-2] : 1;
    args[prefix + "_first"] = first;
    args[prefix + "_page"] = static_cast<uint32_t>(t.buffer()->aligned_page_size());
}

// An operand of a fused GDN program: an interleaved device tensor in 32 x 32 tiles, BFLOAT16 or FLOAT32, holding the
// operand's `extent` elements from `first`.
void validate_operand(const Tensor & operand, const char * name, uint32_t first, uint64_t extent) {
    TT_FATAL(operand.storage_type() == StorageType::DEVICE && operand.buffer() != nullptr && !operand.is_sharded(),
             "gdn fused program: operand {} must be an interleaved device tensor", name);
    TT_FATAL(operand.dtype() == DataType::BFLOAT16 || operand.dtype() == DataType::FLOAT32,
             "gdn fused program: operand {} has dtype {}", name, operand.dtype());
    const Tile tile = operand.tensor_spec().tile();
    TT_FATAL(operand.layout() == Layout::TILE && tile.get_height() == 32 && tile.get_width() == 32,
             "gdn fused program: operand {} must be in 32 x 32 tiles", name);
    TT_FATAL(uint64_t(first) + extent <= operand.logical_volume(), "gdn fused program: operand {} elements up to {} exceed its {}",
             name, uint64_t(first) + extent, operand.logical_volume());
}

// A store's row fold [1, rows, width / 32, 32] FLOAT32 in whole FLOAT32 tile pages, holding row `row`.
void validate_row_fold(const Tensor & store, const char * name, uint64_t width, uint32_t row) {
    const auto s = store.logical_shape();
    TT_FATAL(store.storage_type() == StorageType::DEVICE && store.buffer() != nullptr && !store.is_sharded() &&
                 store.layout() == Layout::TILE && store.dtype() == DataType::FLOAT32 && s.rank() == 4 && s[0] == 1 &&
                 row < s[1] && uint64_t(s[2]) * s[3] == width && s[3] == 32,
             "gdn fused program: the {} must be the FLOAT32 row fold [1, rows, {} / 32, 32] holding row {} (got {} {})", name,
             width, row, s, store.dtype());
    TT_FATAL(store.buffer()->aligned_page_size() == tile_bytes && tile_bytes % dram_read_alignment == 0,
             "gdn fused program: the {}'s pages ({} B) are not whole FLOAT32 tiles", name, store.buffer()->aligned_page_size());
}

} // namespace

namespace gdn_step_fused_device {

namespace {

// The step program's circular buffers. The SFPU reads the state, the raw and normalized q and k rows, g, beta, v, the
// terms of a sum, the sums, the inverse norm, the decay, the decayed state and delta; the reader's and the writer's
// scratch are never pushed: the element gather's DRAM blocks and its values, the units' store pages and the row runs'
// blocks (each with a tile of room to start 64 B aligned), the output rows, and the writer's store pages of a unit. The
// sizes are the plan's (ggml_metalium_gdn_step_fused_l1_bytes).
std::vector<circular_buffer> circular_buffers(uint32_t k_blocks, uint32_t heads_max, uint32_t units_max, uint32_t value_tiles,
                                              bool kda) {
    using CB = tt::CBIndex;
    return {
        {CB::c_0, 2 * k_blocks, true},    // state tiles, a unit twice
        {CB::c_1, k_blocks, true},        // the head's raw q rows
        {CB::c_2, k_blocks, true},        // the head's raw k rows
        {CB::c_3, kda ? k_blocks : 1, true},    // g column (the KDA gate: g rows, k block b in row 0 of tile b)
        {CB::c_4, 1, true},               // beta column
        {CB::c_5, 2, true},               // v column, a unit twice
        {CB::c_7, k_blocks, true},        // the terms of a sum over k
        {CB::c_8, 1, true},               // a sum
        {CB::c_9, 1, true},               // the inverse norm
        {CB::c_10, k_blocks, true},       // normalized q rows
        {CB::c_11, k_blocks, true},       // normalized k rows
        {CB::c_12, kda ? k_blocks : 1, true},   // decay column (the KDA gate: decay rows)
        {CB::c_13, k_blocks, true},       // decayed state
        {CB::c_14, 1, true},              // delta column
        {CB::c_16, 2, false},             // new state
        {CB::c_17, 2, false},             // output column
        {CB::c_24, 1, false},             // reader: the element gather's DRAM blocks
        {CB::c_25, value_tiles, false},   // reader: the values
        {CB::c_26, 1, false},             // writer: an output row and a zero row
        {CB::c_27, ggml_metalium_gdn_step_fused_page_tiles(units_max, k_blocks), false},   // reader: the units' store pages
        {CB::c_28, ggml_metalium_gdn_step_fused_row_tiles(heads_max, units_max, k_blocks), false},   // reader: the row runs' blocks
        {CB::c_29, ggml_metalium_gdn_step_fused_page_tiles(1, k_blocks), false},           // writer: a unit's store pages
    };
}

// The elements each operand spans: q and k (key_heads x head_width), v (value_heads x head_width), g and beta (value_heads).
std::array<uint64_t, operand_count> operand_extents(const operation_attributes_t& a) {
    const uint64_t keys = uint64_t(a.key_heads) * a.head_width, values = uint64_t(a.value_heads) * a.head_width;
    return {keys, keys, values, a.kda ? values : a.value_heads, a.value_heads};
}

std::array<const Tensor*, operand_count> operands(const tensor_args_t& t) {
    return {&t.q, &t.k, &t.v, &t.g, &t.beta};
}

constexpr std::array<const char*, operand_count> operand_names = {"q", "k", "v", "g", "beta"};

} // namespace

GdnStepFusedDeviceOperation::program_factory_t GdnStepFusedDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::GdnStepFusedProgramFactory{};
}

void GdnStepFusedDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const uint32_t k_blocks = a.head_width / 32;
    TT_FATAL(a.head_width >= 32 && a.head_width % 32 == 0 && 32 % k_blocks == 0 && a.key_heads >= 1 && a.value_heads >= 1 &&
                 a.value_heads % a.key_heads == 0,
             "gdn_step_fused: head width {} (a multiple of 32 whose 32-value count divides 32), {} value heads over {} key heads",
             a.head_width, a.value_heads, a.key_heads);
    const auto extents = operand_extents(a);
    const auto inputs = operands(t);
    for (uint32_t i = 0; i < operand_count; ++i) {
        validate_operand(*inputs[i], operand_names[i], a.first[i], extents[i]);
    }
    validate_row_fold(t.state, "store", uint64_t(a.head_width) * a.head_width * a.value_heads, a.store_row);
}

void GdnStepFusedDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

GdnStepFusedDeviceOperation::spec_return_value_t GdnStepFusedDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t&) {
    return TensorSpec(
        ttnn::Shape({1, 1, a.value_heads, a.head_width}),
        TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), a.output_mem_config));
}

GdnStepFusedDeviceOperation::tensor_return_value_t GdnStepFusedDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.state.device());
}

ttsl::hash::hash_t GdnStepFusedDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<GdnStepFusedDeviceOperation>, a.head_width, a.value_heads, a.key_heads, a.first,
        std::bit_cast<uint32_t>(a.q_eps), std::bit_cast<uint32_t>(a.k_eps), std::bit_cast<uint32_t>(a.q_root_eps),
        std::bit_cast<uint32_t>(a.k_root_eps), a.kda, a.output_mem_config, t.q.tensor_spec(),
        t.k.tensor_spec(), t.v.tensor_spec(), t.g.tensor_spec(), t.beta.tensor_spec(), t.state.tensor_spec());
}

namespace program {

GdnStepFusedProgramFactory::cached_program_t GdnStepFusedProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    const uint32_t k_blocks = a.head_width / 32, units = a.value_heads * k_blocks;
    const uint32_t store_pages = a.head_width * a.head_width * a.value_heads / (32 * 32);

    IDevice* device = t.state.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_1, units_per_core_2] = split_work_to_cores(grid, units);
    const uint32_t units_max = ggml_metalium_ssm_scan_fused_units_max(units, static_cast<uint32_t>(grid.x * grid.y));
    TT_FATAL(units_per_core_1 == units_max, "gdn_step_fused: the split gives a core {} units where the plan counted {}",
             units_per_core_1, units_max);
    const uint32_t heads_max = ggml_metalium_gdn_step_fused_heads_max(units_max, k_blocks);
    const uint32_t value_tiles = ggml_metalium_gdn_step_fused_value_tiles(heads_max, units_max, a.head_width, a.kda);

    std::vector<UnpackToDestMode> unpack_to_dest;
    const uint64_t l1_bytes =
        create_circular_buffers(program, all_cores, circular_buffers(k_blocks, heads_max, units_max, value_tiles, a.kda), unpack_to_dest);
    TT_FATAL(l1_bytes == ggml_metalium_gdn_step_fused_l1_bytes(k_blocks, heads_max, units_max, a.kda),
             "gdn_step_fused: the circular buffers ({} B) are not the footprint the plan checked", l1_bytes);

    const auto inputs = operands(t);
    std::unordered_map<std::string, uint32_t> reader_args = {
        {"head_width", a.head_width}, {"key_heads", a.key_heads}, {"heads_max", heads_max}, {"store_pages", store_pages},
        {"store_page", static_cast<uint32_t>(t.state.buffer()->aligned_page_size())},
    };
    std::vector<uint32_t> reader_accessors;
    for (uint32_t i = 0; i < operand_count; ++i) {
        add_operand_layout(reader_args, operand_names[i], *inputs[i], a.first[i]);
        TensorAccessorArgs(*inputs[i]->buffer()).append_to(reader_accessors);
    }
    TensorAccessorArgs(*t.state.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);
    TensorAccessorArgs(*t.state.buffer()).append_to(writer_accessors);

    std::map<std::string, std::string> kda_defines;
    if (a.kda) {
        kda_defines["GDN_KDA"] = "1";
    }
    KernelHandle reader = CreateMetaliumKernel(program, "gdn_step_fused_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .defines = kda_defines, .named_compile_args = reader_args});
    KernelHandle writer = CreateMetaliumKernel(program, "gdn_step_fused_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"head_width", a.head_width}, {"value_heads", a.value_heads}, {"store_pages", store_pages}}});
    KernelHandle compute = CreateMetaliumKernel(program, "gdn_step_fused_compute", all_cores, ComputeConfig{
        .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest, .math_approx_mode = false, .defines = kda_defines,
        .named_compile_args = {{"head_width", a.head_width}, {"q_eps", std::bit_cast<uint32_t>(a.q_eps)},
                               {"k_eps", std::bit_cast<uint32_t>(a.k_eps)},
                               {"q_root_eps", std::bit_cast<uint32_t>(a.q_root_eps)},
                               {"k_root_eps", std::bit_cast<uint32_t>(a.k_root_eps)},
                               {"scale", std::bit_cast<uint32_t>(1.0f / std::sqrt(static_cast<float>(a.head_width)))}}});

    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, num_cores);
    uint32_t unit_first = 0;
    for (const CoreCoord& core : cores) {
        const uint32_t unit_last = unit_first + (core_group_1.contains(core) ? units_per_core_1 : units_per_core_2);
        std::vector<uint32_t> reader_runtime;
        for (const Tensor* operand : inputs) {
            reader_runtime.push_back(static_cast<uint32_t>(operand->buffer()->address()));
        }
        reader_runtime.insert(reader_runtime.end(),
            {static_cast<uint32_t>(t.state.buffer()->address()), a.store_row, unit_first, unit_last});
        SetRuntimeArgs(program, reader, core, reader_runtime);
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{unit_first, unit_last});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()),
            static_cast<uint32_t>(t.state.buffer()->address()), a.store_row, unit_first, unit_last});
        unit_first = unit_last;
    }
    return {std::move(program), shared_variables_t{reader, writer, all_cores}};
}

void GdnStepFusedProgramFactory::override_runtime_arguments(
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
            reader[operand_count + 1] = a.store_row;
            auto& writer = GetRuntimeArgs(program, vars.writer, core);
            writer[0] = static_cast<uint32_t>(output.buffer()->address());
            writer[1] = static_cast<uint32_t>(t.state.buffer()->address());
            writer[2] = a.store_row;
        }
    }
}

} // namespace program

} // namespace gdn_step_fused_device

namespace gdn_layer_fused_device {

namespace {

constexpr uint32_t taps = GGML_METALIUM_GDN_FUSED_LAYER_TAPS;

// The layer program's circular buffers, at the indices the kernels name: the step's (c_0 .. c_17 without the reader's
// g, staging and values) with the raw q / k rows, beta and v the compute's, then the conv taps and kernel taps, the
// kept output columns, the output gate's sums, scale, z and norm weight columns, the writer's rows, and the plain L1 of
// the store pages (the reader's of its units, the writer's of one unit, each with a tile of room to start 64 B aligned),
// the exchange mailbox, the reader's scratch and the window token (never read by the compute). The sizes are the plan's
// (ggml_metalium_gdn_layer_fused_l1_bytes).
std::vector<circular_buffer> circular_buffers(uint32_t k_blocks, uint32_t units_max, uint32_t scratch_tiles) {
    using CB = tt::CBIndex;
    return {
        {CB::c_0, 2 * k_blocks, true},    // state tiles, a unit twice
        {CB::c_1, k_blocks, true},        // the head's raw q rows
        {CB::c_2, k_blocks, true},        // the head's raw k rows
        {CB::c_3, 4, true},               // the head's alpha, dt_bias, A and b columns
        {CB::c_4, 1, true},               // beta column
        {CB::c_5, 1, true},               // v column
        {CB::c_6, 2 * k_blocks, true},    // the head's q / k taps
        {CB::c_7, k_blocks, true},        // the terms of a sum over k
        {CB::c_8, 1, true},               // a sum
        {CB::c_9, 1, true},               // the inverse norm
        {CB::c_10, k_blocks, true},       // normalized q rows
        {CB::c_11, k_blocks, true},       // normalized k rows
        {CB::c_12, 1, true},              // decay column
        {CB::c_13, k_blocks, true},       // decayed state
        {CB::c_14, 1, true},              // delta column
        {CB::c_15, 2 * k_blocks, true},   // the head's q / k kernel taps
        {CB::c_16, 2, false},             // new state
        {CB::c_17, 2, false},             // gated output column
        {CB::c_18, 2, true},              // v taps
        {CB::c_19, 2, true},              // v kernel taps
        {CB::c_20, units_max, true},      // the output columns of the core's units
        {CB::c_21, 1, false},             // the core's sum of o^2 over a head's units
        {CB::c_22, 1, true},              // the head's sums, one per core
        {CB::c_23, 1, true},              // the head's scale
        {CB::c_24, ggml_metalium_gdn_step_fused_page_tiles(units_max, k_blocks), false},   // reader: the units' store pages
        {CB::c_25, ggml_metalium_gdn_step_fused_page_tiles(1, k_blocks), false},           // writer: a unit's store pages
        {CB::c_26, 1, false},             // writer: an output row and a zero row
        {CB::c_27, 2, true},              // z column
        {CB::c_28, 2, true},              // norm weight column
        {CB::c_29, 1, false},             // the exchange mailbox
        {CB::c_30, scratch_tiles, false}, // reader: the layer's reads and new windows
        {CB::c_31, 1, false},             // reader to writer: the new windows are built
    };
}

// The loop's: the layer's c_0 .. c_23 and c_27, c_28, c_31; then the states carried to the next token, the writer's
// region (its row, then a unit's store pages), the mailbox of every token and the reader region (its scratch, then its
// units' store pages). The sizes are the plan's (ggml_metalium_gdn_layer_loop_l1_bytes).
std::vector<circular_buffer> loop_circular_buffers(uint32_t k_blocks, uint32_t heads_max, uint32_t units_max, uint32_t tokens,
                                                   uint32_t windows) {
    using CB = tt::CBIndex;
    std::vector<circular_buffer> buffers = circular_buffers(k_blocks, units_max, 1);
    std::erase_if(buffers, [](const circular_buffer& cb) {
        return cb.index == CB::c_24 || cb.index == CB::c_25 || cb.index == CB::c_26 || cb.index == CB::c_29 || cb.index == CB::c_30;
    });
    buffers.push_back({CB::c_24, units_max * k_blocks, true});
    buffers.push_back({CB::c_25, 1 + ggml_metalium_gdn_step_fused_page_tiles(1, k_blocks), false});
    buffers.push_back({CB::c_29, ggml_metalium_gdn_layer_loop_mailbox_tiles(k_blocks, heads_max, tokens), false});
    buffers.push_back({CB::c_30, ggml_metalium_gdn_layer_loop_reader_tiles(k_blocks, heads_max, units_max, tokens, windows), false});
    return buffers;
}

std::array<uint64_t, operand_count> operand_extents(const operation_attributes_t& a) {
    const uint64_t channels = uint64_t(a.head_width) * (2 * a.key_heads + a.value_heads);
    return {channels, taps * channels, a.value_heads, a.value_heads, a.value_heads, a.value_heads,
            uint64_t(a.head_width) * a.value_heads, a.head_width};
}

// The extents the loop's tokens span: each per-token operand's last token one stride per token past the first.
std::array<uint64_t, operand_count> token_extents(const operation_attributes_t& a) {
    std::array<uint64_t, operand_count> extents = operand_extents(a);
    const uint64_t steps = a.tokens - 1;
    extents[operand_x] += steps * a.x_stride;
    extents[operand_z] += steps * a.z_stride;
    extents[operand_alpha] += steps * a.gate_stride;
    extents[operand_b] += steps * a.gate_stride;
    return extents;
}

std::array<const Tensor*, operand_count> operands(const tensor_args_t& t) {
    return {&t.x, &t.kernel, &t.alpha, &t.b, &t.dt_bias, &t.a, &t.z, &t.w};
}

constexpr std::array<const char*, operand_count> operand_names = {"x", "kernel", "alpha", "b", "dt", "a", "z", "w"};

} // namespace

GdnLayerFusedDeviceOperation::program_factory_t GdnLayerFusedDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::GdnLayerFusedProgramFactory{};
}

void GdnLayerFusedDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const uint32_t k_blocks = a.head_width / 32;
    TT_FATAL(a.head_width >= 32 && a.head_width % 32 == 0 && 32 % k_blocks == 0 && a.key_heads >= 1 && a.value_heads >= 1 &&
                 a.value_heads % a.key_heads == 0,
             "gdn_layer_fused: head width {} (a multiple of 32 whose 32-value count divides 32), {} value heads over {} key heads",
             a.head_width, a.value_heads, a.key_heads);
    TT_FATAL(a.tokens >= 1 && a.tokens <= GGML_METALIUM_GDN_LAYER_LOOP_TOKENS && (a.tokens == 1 || (a.windows >= 1 && a.windows <= a.tokens)),
             "gdn_layer_fused: {} tokens writing {} windows", a.tokens, a.windows);
    TT_FATAL(a.tokens == 1 || (a.x_stride % 32 == 0 && a.z_stride % 32 == 0),
             "gdn_layer_fused: the token strides of x ({}) and z ({}) are not multiples of 32", a.x_stride, a.z_stride);
    const auto extents = operand_extents(a);
    const auto spans = token_extents(a);
    const auto inputs = operands(t);
    for (uint32_t i = 0; i < operand_count; ++i) {
        validate_operand(*inputs[i], operand_names[i], a.first[i], spans[i]);
        // the reader reads x, z and w in runs of 32 elements, from a multiple of 32 in one row of tiles
        const auto shape = inputs[i]->logical_shape();
        const bool runs = i == operand_x || i == operand_z || i == operand_w;
        TT_FATAL(!runs || (a.first[i] % 32 == 0 && (shape[-1] % 32 == 0 || inputs[i]->logical_volume() == shape[-1])),
                 "gdn_layer_fused: operand {} is not read in runs of 32 from a multiple of 32 in one row of tiles (first {}, {})",
                 operand_names[i], a.first[i], shape);
    }
    TT_FATAL(a.first[operand_kernel] == 0 && t.kernel.logical_shape()[-1] == taps,
             "gdn_layer_fused: the conv kernel must be [channels, {}] whole (got {}, first {})", taps, t.kernel.logical_shape(),
             a.first[operand_kernel]);
    validate_row_fold(t.conv_store, "conv store", (taps - 1) * extents[operand_x], a.conv_row);
    validate_row_fold(t.state, "state store", uint64_t(a.head_width) * a.head_width * a.value_heads, a.state_row);
    for (uint32_t i = 0; a.tokens > 1 && i < a.windows; ++i) {
        TT_FATAL(a.window_tokens[i] < a.tokens, "gdn_layer_fused: window {} follows token {} of {}", i, a.window_tokens[i], a.tokens);
        validate_row_fold(t.window_out, "window output", (taps - 1) * extents[operand_x], a.window_rows[i]);
    }
    for (uint32_t i = 0; a.tokens > 1 && i < a.tokens; ++i) {
        if (a.state_rows[i] != none) {
            validate_row_fold(t.state_out, "state output", uint64_t(a.head_width) * a.head_width * a.value_heads, a.state_rows[i]);
        }
    }
    if (a.rows_out) {
        // the writer reaches them through the stores' accessors
        TT_FATAL(a.tokens == 1 && t.window_out.memory_config() == t.conv_store.memory_config() &&
                     t.state_out.memory_config() == t.state.memory_config(),
                 "gdn_layer_fused: the output rows are one token's, in the stores' memory");
        validate_row_fold(t.window_out, "window output", (taps - 1) * extents[operand_x], a.conv_out_row);
        validate_row_fold(t.state_out, "state output", uint64_t(a.head_width) * a.head_width * a.value_heads, a.state_out_row);
    }    // the chain holds a unit's input states until its new states are packed, which the loop's carry has no room for
    TT_FATAL(!a.dest_chain || a.tokens == 1, "gdn_layer_fused: the DEST chain is one token's");
    TT_FATAL(!a.fast_feed || a.tokens == 1, "gdn_layer_fused: the fast feed is one token's");
    TT_FATAL(!a.lean_sfpu || a.tokens == 1, "gdn_layer_fused: the lean SFPU is one token's");
    if (a.conv_taps) {
        const uint32_t pages = a.key_heads * 2 * (a.head_width / 32);
        TT_FATAL(a.tokens == 1 && a.fast_feed && a.reader_rows && t.conv_taps.has_value() &&
                     t.conv_taps->dtype() == DataType::FLOAT32 && t.conv_taps->layout() == Layout::ROW_MAJOR &&
                     t.conv_taps->logical_shape()[-1] == 128 && t.conv_taps->logical_volume() == uint64_t(pages) * 128 &&
                     t.conv_taps->buffer()->aligned_page_size() == 512,
                 "gdn_layer_fused: the conv taps copy is one token's, with the fast feed and reader rows, [{}, 128] FLOAT32 ROW_MAJOR",
                 pages);
    }
}

void GdnLayerFusedDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

GdnLayerFusedDeviceOperation::spec_return_value_t GdnLayerFusedDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t&) {
    return TensorSpec(
        ttnn::Shape({1, a.tokens, a.value_heads, a.head_width}),
        TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), a.output_mem_config));
}

GdnLayerFusedDeviceOperation::tensor_return_value_t GdnLayerFusedDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.state.device());
}

ttsl::hash::hash_t GdnLayerFusedDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<GdnLayerFusedDeviceOperation>, a.head_width, a.value_heads, a.key_heads, a.first,
        std::bit_cast<uint32_t>(a.q_eps), std::bit_cast<uint32_t>(a.k_eps), std::bit_cast<uint32_t>(a.q_root_eps),
        std::bit_cast<uint32_t>(a.k_root_eps), std::bit_cast<uint32_t>(a.norm_eps), a.gate, a.rows_out, a.dest_chain, a.reader_rows, a.fast_feed, a.lean_sfpu, a.conv_taps, a.unit_fused, a.lean_norm, a.qk_relay, a.lean_tail, a.tokens, a.x_stride,
        a.z_stride, a.gate_stride, a.windows, a.output_mem_config, t.x.tensor_spec(), t.kernel.tensor_spec(), t.alpha.tensor_spec(),
        t.b.tensor_spec(), t.dt_bias.tensor_spec(), t.a.tensor_spec(), t.z.tensor_spec(), t.w.tensor_spec(),
        t.conv_store.tensor_spec(), t.state.tensor_spec(), t.window_out.tensor_spec(), t.state_out.tensor_spec());
}

namespace program {

GdnLayerFusedProgramFactory::cached_program_t GdnLayerFusedProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    const uint32_t k_blocks = a.head_width / 32, units = a.value_heads * k_blocks;
    const uint32_t store_pages = a.head_width * a.head_width * a.value_heads / (32 * 32);
    const uint32_t conv_pages = static_cast<uint32_t>(t.conv_store.logical_shape()[2] + 31) / 32;

    IDevice* device = t.state.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_1, units_per_core_2] = split_work_to_cores(grid, units);
    const uint32_t units_max = ggml_metalium_ssm_scan_fused_units_max(units, static_cast<uint32_t>(grid.x * grid.y));
    TT_FATAL(units_per_core_1 == units_max, "gdn_layer_fused: the split gives a core {} units where the plan counted {}",
             units_per_core_1, units_max);
    const uint32_t heads_max = ggml_metalium_gdn_step_fused_heads_max(units_max, k_blocks);
    const bool loop = a.tokens > 1;

    std::vector<UnpackToDestMode> unpack_to_dest;
    const uint64_t l1_bytes = create_circular_buffers(program, all_cores,
        loop ? loop_circular_buffers(k_blocks, heads_max, units_max, a.tokens, a.windows)
             : circular_buffers(k_blocks, units_max, ggml_metalium_gdn_layer_fused_scratch_tiles(k_blocks, heads_max, units_max)),
        unpack_to_dest);
    TT_FATAL(l1_bytes == (loop ? ggml_metalium_gdn_layer_loop_l1_bytes(k_blocks, heads_max, units_max, a.tokens, a.windows)
                               : ggml_metalium_gdn_layer_fused_l1_bytes(k_blocks, heads_max, units_max)),
             "gdn_layer_fused: the circular buffers ({} B) are not the footprint the plan checked", l1_bytes);
    // one count of window reads, and one count of arrived sums per head slot, in consecutive ids
    const uint32_t window_sem = CreateSemaphore(program, all_cores, 0);
    const uint32_t gate_sem = CreateSemaphore(program, all_cores, 0);
    for (uint32_t j = 1; j < heads_max; ++j) {
        TT_FATAL(CreateSemaphore(program, all_cores, 0) == gate_sem + j, "gdn_layer_fused: the head slots' semaphores are not consecutive");
    }
    // The units of each core, and the core of each unit.
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, num_cores);
    std::vector<uint32_t> unit_first(cores.size()), unit_last(cores.size()), core_of(units);
    for (uint32_t c = 0, first = 0; c < cores.size(); ++c) {
        unit_first[c] = first;
        unit_last[c] = first + (core_group_1.contains(cores[c]) ? units_per_core_1 : units_per_core_2);
        for (uint32_t u = unit_first[c]; u < unit_last[c]; ++u) {
            core_of[u] = c;
        }
        first = unit_last[c];
    }
    // The q / k relay: every core's units in one head (the split never straddles a head), the fast feed's conv taps.
    bool one_head_each = true;
    for (uint32_t c = 0; c < cores.size(); ++c) {
        one_head_each &= unit_first[c] / k_blocks == (unit_last[c] - 1) / k_blocks;
    }
    const bool qk_relay = a.qk_relay && !loop && a.fast_feed && a.conv_taps && one_head_each;
    const uint32_t relay_sem = qk_relay ? CreateSemaphore(program, all_cores, 0) : 0;
    // The cores of value head h in core order; key head kh's q / k window is written back by the core of unit 0 of value
    // head kh.
    auto head_cores = [&](uint32_t h) {
        std::vector<uint32_t> list;
        for (uint32_t u = h * k_blocks; u < (h + 1) * k_blocks; ++u) {
            if (list.empty() || list.back() != core_of[u]) {
                list.push_back(core_of[u]);
            }
        }
        return list;
    };

    const auto inputs = operands(t);
    std::unordered_map<std::string, uint32_t> reader_args = {
        {"head_width", a.head_width}, {"key_heads", a.key_heads}, {"heads_max", heads_max}, {"store_pages", store_pages},
        {"store_page", static_cast<uint32_t>(t.state.buffer()->aligned_page_size())}, {"conv_pages", conv_pages},
        {"window_sem", window_sem}, {"gate_sem", gate_sem},
    };
    if (qk_relay) {
        reader_args["relay_sem"] = relay_sem;
    }
    std::vector<uint32_t> reader_accessors;
    for (uint32_t i = 0; i < operand_count; ++i) {
        add_operand_layout(reader_args, operand_names[i], *inputs[i], a.first[i]);
        TensorAccessorArgs(*inputs[i]->buffer()).append_to(reader_accessors);
    }
    TensorAccessorArgs(*t.conv_store.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.state.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);
    TensorAccessorArgs(*t.conv_store.buffer()).append_to(writer_accessors);
    TensorAccessorArgs(*t.state.buffer()).append_to(writer_accessors);
    std::unordered_map<std::string, uint32_t> writer_args = {{"head_width", a.head_width}, {"value_heads", a.value_heads},
        {"store_pages", store_pages}, {"key_heads", a.key_heads}, {"heads_max", heads_max}, {"conv_pages", conv_pages},
        {"window_sem", window_sem}, {"gate_sem", gate_sem}};
    std::map<std::string, std::string> layer = {{"GDN_LAYER", "1"}};
    if (a.rows_out) {
        layer["GDN_ROWS_OUT"] = "1";
    }
    std::map<std::string, std::string> compute_defines = layer;
    if (a.dest_chain) {
        compute_defines["GDN_DEST_CHAIN"] = "1";
    }
    if (a.lean_sfpu && !loop) {
        compute_defines["GDN_LEAN_SFPU"] = "1";
    }
    if (a.lean_norm && !loop && a.dest_chain && a.lean_sfpu && k_blocks == 4) {
        compute_defines["GDN_LEAN_NORM"] = "1";
    }
    // the fused unit reads the lean norm's rep rows
    if (a.unit_fused && a.lean_norm && !loop && a.dest_chain && a.lean_sfpu && k_blocks == 4) {
        compute_defines["GDN_UNIT_FUSED"] = "1";
    }
    if (loop) {
        // the compute's loop too: its defines were copied from the layer's above
        layer["GDN_LOOP"] = "1";
        compute_defines["GDN_LOOP"] = "1";
        TensorAccessorArgs(*t.window_out.buffer()).append_to(writer_accessors);
        TensorAccessorArgs(*t.state_out.buffer()).append_to(writer_accessors);
        for (auto* args : {&reader_args, &writer_args}) {
            args->insert({{"tokens", a.tokens}, {"x_stride", a.x_stride}, {"z_stride", a.z_stride}, {"gate_stride", a.gate_stride},
                          {"windows", a.windows}});
        }
    }
    std::map<std::string, std::string> reader_defines = layer;
    if (a.reader_rows && !loop) {
        reader_defines["GDN_READER_ROWS"] = "1";
    }
    if (a.fast_feed && !loop) {
        reader_defines["GDN_FAST_FEED"] = "1";
    }
    if (qk_relay) {
        reader_defines["GDN_QK_RELAY"] = "1";
    }
    if (a.conv_taps && !loop) {
        compute_defines["GDN_QK_ROWS"] = "1";
        reader_defines["GDN_CONV_TAPS"] = "1";
        TensorAccessorArgs(*t.conv_taps->buffer()).append_to(reader_accessors);
    }
    std::map<std::string, std::string> writer_defines = layer;
    // The lean tail keeps gate(z) and w of the core's units in c_13 (the decayed state's, unused by the DEST chain), two
    // tiles a unit, and z / w come ahead of the exchange into their two-tile CBs: at most two units a core.
    if (a.lean_tail && !loop && a.dest_chain && a.lean_sfpu && 2 * units_max <= k_blocks) {
        for (auto* defines : {&reader_defines, &writer_defines, &compute_defines}) {
            (*defines)["GDN_LEAN_TAIL"] = "1";
        }
    }
    KernelHandle reader = CreateMetaliumKernel(program, loop ? "gdn_layer_loop_reader" : "gdn_step_fused_reader", all_cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
            .defines = reader_defines, .named_compile_args = reader_args});
    KernelHandle writer = CreateMetaliumKernel(program, loop ? "gdn_layer_loop_writer" : "gdn_step_fused_writer", all_cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
            .defines = writer_defines, .named_compile_args = writer_args});
    std::unordered_map<std::string, uint32_t> compute_args = {{"head_width", a.head_width},
        {"q_eps", std::bit_cast<uint32_t>(a.q_eps)}, {"k_eps", std::bit_cast<uint32_t>(a.k_eps)},
        {"q_root_eps", std::bit_cast<uint32_t>(a.q_root_eps)}, {"k_root_eps", std::bit_cast<uint32_t>(a.k_root_eps)},
        {"scale", std::bit_cast<uint32_t>(1.0f / std::sqrt(static_cast<float>(a.head_width)))},
        {"norm_eps", std::bit_cast<uint32_t>(a.norm_eps)}, {"inv_width", std::bit_cast<uint32_t>(1.0f / static_cast<float>(a.head_width))},
        {"output_gate", static_cast<uint32_t>(a.gate)}};
    if (loop) {
        compute_args["tokens"] = a.tokens;
    }
    KernelHandle compute = CreateMetaliumKernel(program, "gdn_step_fused_compute", all_cores, ComputeConfig{
        .fp32_dest_acc_en = true, .dst_full_sync_en = false, .unpack_to_dest_mode = unpack_to_dest, .math_approx_mode = false,
        .defines = compute_defines,
        .named_compile_args = compute_args});

    auto noc = [&](uint32_t c) { return device->worker_core_from_logical_core(cores[c]); };
    std::vector<std::vector<uint32_t>> reader_runtime(cores.size()), writer_runtime(cores.size());
    std::vector<uint32_t> window_reads(cores.size(), 0);
    for (uint32_t c = 0; c < cores.size(); ++c) {
        reader_runtime[c] = {a.conv_row, a.state_row, unit_first[c], unit_last[c]};
        const uint32_t head_first = unit_first[c] / k_blocks, heads = (unit_last[c] - 1) / k_blocks + 1 - head_first;
        for (uint32_t j = 0; j < heads_max; ++j) {
            const uint32_t h = head_first + j, key_head = h % a.key_heads;
            const uint32_t owner = j < heads ? core_of[key_head * k_blocks] : c;
            bool tell = owner != c;
            for (uint32_t earlier = 0; earlier < j; ++earlier) {
                tell &= (head_first + earlier) % a.key_heads != key_head;
            }
            window_reads[owner] += tell ? 1 : 0;
            reader_runtime[c].insert(reader_runtime[c].end(), {static_cast<uint32_t>(noc(owner).x), static_cast<uint32_t>(noc(owner).y),
                tell ? 1u : 0u, j < heads ? static_cast<uint32_t>(head_cores(h).size()) : 0u});
        }
    }
    for (uint32_t c = 0; c < cores.size(); ++c) {
        writer_runtime[c] = {a.conv_row, a.state_row, unit_first[c], unit_last[c], window_reads[c]};
        const uint32_t head_first = unit_first[c] / k_blocks, heads = (unit_last[c] - 1) / k_blocks + 1 - head_first;
        for (uint32_t j = 0; j < heads_max; ++j) {
            const std::vector<uint32_t> list = j < heads ? head_cores(head_first + j) : std::vector<uint32_t>{};
            const auto slot = std::find(list.begin(), list.end(), c);
            writer_runtime[c].insert(writer_runtime[c].end(),
                                     {static_cast<uint32_t>(list.size()), static_cast<uint32_t>(slot - list.begin())});
            for (uint32_t i = 0; i < k_blocks; ++i) {
                const uint32_t peer = i < list.size() ? list[i] : c;
                const uint32_t there = head_first + j - unit_first[peer] / k_blocks;
                writer_runtime[c].insert(writer_runtime[c].end(), {static_cast<uint32_t>(noc(peer).x), static_cast<uint32_t>(noc(peer).y),
                    i < list.size() ? there : 0u});
            }
        }
    }
    // The loop's rows: the reader's window tokens; the writer's output addresses, state rows, window tokens and rows; the
    // compute's tokens whose state the writer writes.
    uint32_t write_mask = 0;
    for (uint32_t i = 0; i < a.tokens; ++i) {
        write_mask |= (loop ? a.state_rows[i] != none : true) ? 1u << i : 0u;
    }
    const uint32_t reader_rows = 10 + static_cast<uint32_t>(reader_runtime.front().size());
    const uint32_t writer_rows = 3 + static_cast<uint32_t>(writer_runtime.front().size());
    for (uint32_t c = 0; c < cores.size(); ++c) {
        std::vector<uint32_t> reader_all;
        for (const Tensor* operand : inputs) {
            reader_all.push_back(static_cast<uint32_t>(operand->buffer()->address()));
        }
        reader_all.insert(reader_all.end(), {static_cast<uint32_t>(t.conv_store.buffer()->address()),
                                             static_cast<uint32_t>(t.state.buffer()->address())});
        reader_all.insert(reader_all.end(), reader_runtime[c].begin(), reader_runtime[c].end());
        std::vector<uint32_t> writer_all = {static_cast<uint32_t>(output.buffer()->address()),
                                            static_cast<uint32_t>(t.conv_store.buffer()->address()),
                                            static_cast<uint32_t>(t.state.buffer()->address())};
        writer_all.insert(writer_all.end(), writer_runtime[c].begin(), writer_runtime[c].end());
        std::vector<uint32_t> compute_all = {unit_first[c], unit_last[c]};
        if (loop) {
            reader_all.insert(reader_all.end(), a.window_tokens.begin(), a.window_tokens.begin() + a.windows);
            writer_all.insert(writer_all.end(), {static_cast<uint32_t>(t.window_out.buffer()->address()),
                                                 static_cast<uint32_t>(t.state_out.buffer()->address())});
            writer_all.insert(writer_all.end(), a.state_rows.begin(), a.state_rows.begin() + a.tokens);
            writer_all.insert(writer_all.end(), a.window_tokens.begin(), a.window_tokens.begin() + a.windows);
            writer_all.insert(writer_all.end(), a.window_rows.begin(), a.window_rows.begin() + a.windows);
            compute_all.push_back(write_mask);
        } else if (a.rows_out) {
            writer_all.insert(writer_all.end(), {static_cast<uint32_t>(t.window_out.buffer()->address()), a.conv_out_row,
                                                 static_cast<uint32_t>(t.state_out.buffer()->address()), a.state_out_row});
        }
        if (!loop && a.conv_taps) {
            reader_all.push_back(static_cast<uint32_t>(t.conv_taps->buffer()->address()));   // at reader_rows
        }
        if (qk_relay) {
            // the owner of key head kh (the core of unit 0 of value head kh): the other cores of the value heads of kh
            std::vector<uint32_t> to;
            const uint32_t h = unit_first[c] / k_blocks;
            if (h < a.key_heads && core_of[h * k_blocks] == c) {
                for (uint32_t d = 0; d < cores.size(); ++d) {
                    if (d != c && (unit_first[d] / k_blocks) % a.key_heads == h) {
                        to.insert(to.end(), {static_cast<uint32_t>(noc(d).x), static_cast<uint32_t>(noc(d).y)});
                    }
                }
            }
            reader_all.push_back(static_cast<uint32_t>(to.size() / 2));
            reader_all.insert(reader_all.end(), to.begin(), to.end());
        }
        SetRuntimeArgs(program, reader, cores[c], reader_all);
        SetRuntimeArgs(program, compute, cores[c], compute_all);
        SetRuntimeArgs(program, writer, cores[c], writer_all);
    }
    return {std::move(program), shared_variables_t{reader, writer, compute, all_cores, reader_rows, writer_rows}};
}

void GdnLayerFusedProgramFactory::override_runtime_arguments(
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
            reader[operand_count] = static_cast<uint32_t>(t.conv_store.buffer()->address());
            reader[operand_count + 1] = static_cast<uint32_t>(t.state.buffer()->address());
            reader[operand_count + 2] = a.conv_row;
            reader[operand_count + 3] = a.state_row;
            auto& writer = GetRuntimeArgs(program, vars.writer, core);
            writer[0] = static_cast<uint32_t>(output.buffer()->address());
            writer[1] = static_cast<uint32_t>(t.conv_store.buffer()->address());
            writer[2] = static_cast<uint32_t>(t.state.buffer()->address());
            writer[3] = a.conv_row;
            writer[4] = a.state_row;
            if (a.tokens == 1 && a.conv_taps) {
                reader[vars.reader_rows] = static_cast<uint32_t>(t.conv_taps->buffer()->address());
            }
            if (a.tokens > 1) {
                uint32_t write_mask = 0;
                for (uint32_t i = 0; i < a.tokens; ++i) {
                    write_mask |= a.state_rows[i] != none ? 1u << i : 0u;
                }
                GetRuntimeArgs(program, vars.compute, core)[2] = write_mask;
                for (uint32_t i = 0; i < a.windows; ++i) {
                    reader[vars.reader_rows + i] = a.window_tokens[i];
                }
                writer[vars.writer_rows] = static_cast<uint32_t>(t.window_out.buffer()->address());
                writer[vars.writer_rows + 1] = static_cast<uint32_t>(t.state_out.buffer()->address());
                for (uint32_t i = 0; i < a.tokens; ++i) {
                    writer[vars.writer_rows + 2 + i] = a.state_rows[i];
                }
                for (uint32_t i = 0; i < a.windows; ++i) {
                    writer[vars.writer_rows + 2 + a.tokens + i] = a.window_tokens[i];
                    writer[vars.writer_rows + 2 + a.tokens + a.windows + i] = a.window_rows[i];
                }
            } else if (a.rows_out) {
                writer[vars.writer_rows] = static_cast<uint32_t>(t.window_out.buffer()->address());
                writer[vars.writer_rows + 1] = a.conv_out_row;
                writer[vars.writer_rows + 2] = static_cast<uint32_t>(t.state_out.buffer()->address());
                writer[vars.writer_rows + 3] = a.state_out_row;
            }
        }
    }
}

} // namespace program

} // namespace gdn_layer_fused_device

ttnn::Tensor gdn_step_fused(
    const gdn_step_fused_device::operation_attributes_t& attributes,
    const gdn_step_fused_device::tensor_args_t& tensors) {
    return ttnn::device_operation::detail::launch<gdn_step_fused_device::GdnStepFusedDeviceOperation>(attributes, tensors);
}

ttnn::Tensor gdn_layer_fused(
    const gdn_layer_fused_device::operation_attributes_t& attributes,
    const gdn_layer_fused_device::tensor_args_t& tensors) {
    return ttnn::device_operation::detail::launch<gdn_layer_fused_device::GdnLayerFusedDeviceOperation>(attributes, tensors);
}

uint64_t gdn_layer_fused_config_bytes(tt::tt_metal::distributed::MeshDevice& mesh, uint32_t head_width, uint32_t value_heads, uint32_t key_heads,
                                      gdn_layer_fused_device::output_gate gate) {
    using namespace gdn_layer_fused_device;
    const auto placeholder = [&mesh](uint32_t height, uint32_t width) {
        return create_device_tensor(
            TensorSpec(ttnn::Shape({1, 1, height, width}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), DRAM_MEMORY_CONFIG)),
            &mesh);
    };
    const uint32_t channels = head_width * (2 * key_heads + value_heads);
    const Tensor x = placeholder(1, channels), kernel = placeholder(channels, taps), heads = placeholder(1, value_heads),
                 z = placeholder(value_heads, head_width), w = placeholder(1, head_width),
                 conv_store = placeholder((taps - 1) * channels / 32, 32),
                 state = placeholder(head_width * head_width * value_heads / 32, 32);
    operation_attributes_t a{};
    a.head_width = head_width;
    a.value_heads = value_heads;
    a.key_heads = key_heads;
    // the normalization upstream's graphs write (llama's build_gdn_l2_norm: the epsilon inside the root), the larger program
    a.q_eps = a.k_eps = 0.0f;
    a.q_root_eps = a.k_root_eps = a.norm_eps = 1e-6f;
    a.gate = gate;
    a.output_mem_config = DRAM_MEMORY_CONFIG;
    const tensor_args_t t{x, kernel, heads, heads, heads, heads, z, w, conv_store, state, conv_store, state};
    Tensor output = GdnLayerFusedDeviceOperation::create_output_tensors(a, t);
    program::GdnLayerFusedProgramFactory::cached_program_t built = program::GdnLayerFusedProgramFactory::create(a, t, output);
    IDevice* device = mesh.get_devices().front();
    // compiled here, not at enqueue: the binary sizes below feed a plan that can still refuse
    built.program.impl().compile(device);
    const uint64_t alignment = tt::tt_metal::hal::get_l1_alignment();
    const auto aligned = [alignment](uint64_t bytes) { return (bytes + alignment - 1) / alignment * alignment; };
    uint64_t bytes = 0;
    for (const KernelHandle kernel_id : {built.shared_variables.reader, built.shared_variables.writer, built.shared_variables.compute}) {
        uint64_t largest = 0;
        for (const CoreRange& range : built.shared_variables.all_cores.ranges()) {
            for (const CoreCoord& core : range) {
                largest = std::max<uint64_t>(largest, GetRuntimeArgs(built.program, kernel_id, core).size());
            }
        }
        bytes += aligned(largest * sizeof(uint32_t));
    }
    const uint32_t heads_max = ggml_metalium_gdn_step_fused_heads_max(
        ggml_metalium_ssm_scan_fused_units_max(value_heads * head_width / 32, static_cast<uint32_t>(mesh.compute_with_storage_grid_size().x *
                                                                                                   mesh.compute_with_storage_grid_size().y)),
        head_width / 32);
    // the window semaphore and one per head slot
    bytes += aligned(uint64_t(heads_max + 1) * alignment);
    uint32_t cb_end = 0;
    for (const auto& cb : built.program.circular_buffers()) {
        for (const uint8_t index : cb->buffer_indices()) {
            cb_end = std::max<uint32_t>(cb_end, index + 1u);
        }
    }
    bytes += aligned(uint64_t(cb_end) * UINT32_WORDS_PER_LOCAL_CIRCULAR_BUFFER_CONFIG * sizeof(uint32_t));
    for (const tt::tt_metal::detail::KernelMeta& meta : built.program.impl().collect_kernel_meta(device)) {
        for (const auto& binary : meta.binary_meta) {
            bytes += aligned(binary.packed_size);
        }
    }
    return bytes;
}

} // namespace ttggml
