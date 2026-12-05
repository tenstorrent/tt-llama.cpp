// SPDX-License-Identifier: MIT

#include "ssm_conv_step.hpp"

#include <bit>
#include <map>
#include <string>
#include <cstdio>
#include <set>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "tt-metalium/circular_buffer_constants.h"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "config.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace ssm_conv_step_device {

namespace {

constexpr uint32_t tile_bytes = 32 * 32 * 4;   // a FLOAT32 tile
constexpr uint32_t staging_tiles = 2;          // the reader's gather: 64 B DRAM blocks (127 of them, a block of room to align)
constexpr uint32_t block_bytes = 64;

// The CBs the kernels name (kernels/ssm_conv_step_*.cpp).
enum cb_index : uint32_t {
    cb_window = 0,     // the window's taps, tap k in tile k, unit r of the core in row r
    cb_kernel = 1,     // the kernel's taps, laid out as the window
    cb_bias = 2,       // the bias, unit r in row r
    cb_dyn = 3,        // the dynamic taps, laid out as the window
    cb_out = 16,       // the core's output rows
    cb_staging = 24,   // reader: the DRAM blocks of a gather round
    cb_values = 25,    // reader: the gathered values
    cb_rolled = 26,    // reader: the rolled windows, K fold rows of 32 values a unit
    cb_tiles = 27,     // writer: a zero-padded output tile per unit
    cb_token = 28,     // reader to writer (split): the staged blocks and gathered words are in L1
};

uint32_t words_per_unit(uint32_t taps) { return 32 * (2 * taps + 1); }   // history K, x, kernel taps, bias: 32 each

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

void validate_operand(const Tensor& operand, const char* name, uint32_t first, uint64_t extent) {
    TT_FATAL(operand.storage_type() == StorageType::DEVICE && operand.buffer() != nullptr && !operand.is_sharded() &&
                 operand.buffer()->is_dram(),
             "ssm_conv_step: operand {} must be a DRAM interleaved device tensor", name);
    TT_FATAL(operand.dtype() == DataType::BFLOAT16 || operand.dtype() == DataType::FLOAT32,
             "ssm_conv_step: operand {} has dtype {} (BFLOAT16 or FLOAT32)", name, operand.dtype());
    const Tile tile = operand.tensor_spec().tile();
    TT_FATAL(operand.layout() != Layout::TILE || (tile.get_height() == 32 && tile.get_width() == 32),
             "ssm_conv_step: operand {} must be in 32 x 32 tiles", name);
    TT_FATAL(operand.buffer()->aligned_page_size() % 64 == 0, "ssm_conv_step: operand {} pages ({} B) are not whole 64 B blocks",
             name, operand.buffer()->aligned_page_size());
    TT_FATAL(uint64_t(first) + extent <= operand.logical_volume(), "ssm_conv_step: operand {} elements up to {} exceed its {}",
             name, uint64_t(first) + extent, operand.logical_volume());
}

// Whether runs of 32 elements from first + 32 u are each one tile row of the operand (read as two face rows).
bool reads_rows(const Tensor& t, uint32_t first) {
    const auto& shape = t.logical_shape();
    return t.layout() == Layout::TILE && first % 32 == 0 && (shape[-1] % 32 == 0 || t.logical_volume() == uint64_t(shape[-1]));
}

// How the reader takes the kernel [C, taps]: 1 as tiles of 32 channels (rows) by the taps (columns), 2 as a page per
// channel, 0 element by element.
uint32_t kernel_mode(const Tensor& t, uint32_t first, uint32_t taps, uint32_t channels) {
    const auto& shape = t.logical_shape();
    if (t.layout() != Layout::TILE || first != 0 || shape[-1] != taps || t.logical_volume() != uint64_t(taps) * channels) {
        return 0;
    }
    const uint32_t ne1 = shape.rank() >= 2 ? shape[-2] : 1;
    return ne1 % 32 == 0 ? 1 : ne1 == 1 ? 2 : 0;
}

// The reader's staging slot of one unit (kernels/ssm_conv_step_reader.cpp, unit_slot).
uint32_t unit_slot_bytes(uint32_t taps, uint32_t mode, uint32_t kernel_elem) {
    const uint32_t kernel = mode == 1 ? 2 * 256 * kernel_elem : mode == 2 ? 32 * block_bytes : 0;
    return (2 * (taps - 1) + 4) * block_bytes + kernel;
}

uint32_t store_width(const Tensor& store) {
    const auto s = store.logical_shape();
    return static_cast<uint32_t>(s[2] * s[3]);
}

} // namespace

SsmConvStepDeviceOperation::program_factory_t SsmConvStepDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::SsmConvStepProgramFactory{};
}

void SsmConvStepDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    TT_FATAL(a.taps >= 2 && a.taps <= 4, "ssm_conv_step: {} taps (2 to 4)", a.taps);
    TT_FATAL(a.channels >= 32 && a.channels % 32 == 0, "ssm_conv_step: {} channels (a positive multiple of 32)", a.channels);
    validate_operand(t.x, "x", a.first[operand_x], a.channels);
    validate_operand(t.kernel, "kernel", a.first[operand_kernel], uint64_t(a.taps) * a.channels);
    if (a.bias) {
        validate_operand(t.bias, "bias", a.first[operand_bias], a.channels);
    }
    if (a.dyn_heads != 0) {
        TT_FATAL(a.channels % a.dyn_heads == 0 && a.taps * a.dyn_heads <= 256, "ssm_conv_step: {} dynamic heads over {} channels",
                 a.dyn_heads, a.channels);
        validate_operand(t.dyn, "dyn", a.first[operand_dyn], uint64_t(a.taps) * a.dyn_heads);
    }
    const auto s = t.store.logical_shape();
    const uint64_t K = a.taps - 1;
    TT_FATAL(t.store.storage_type() == StorageType::DEVICE && t.store.buffer() != nullptr && !t.store.is_sharded() &&
                 t.store.buffer()->is_dram() && t.store.layout() == Layout::TILE && t.store.dtype() == DataType::FLOAT32 &&
                 s.rank() == 4 && s[0] == 1 && s[3] == 32 && a.store_row < s[1] && a.segment % 32 == 0 &&
                 uint64_t(a.segment) + K * a.channels <= uint64_t(s[2]) * s[3],
             "ssm_conv_step: the store must be a FLOAT32 row fold [1, rows, width / 32, 32] holding {} values from element {} "
             "of row {} (got {} {})", K * a.channels, a.segment, a.store_row, s, t.store.dtype());
    TT_FATAL(t.store.buffer()->aligned_page_size() == tile_bytes, "ssm_conv_step: the store's pages ({} B) are not FLOAT32 tiles",
             t.store.buffer()->aligned_page_size());
}

void SsmConvStepDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

SsmConvStepDeviceOperation::spec_return_value_t SsmConvStepDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t&) {
    return TensorSpec(ttnn::Shape({1, 1, 1, a.channels}),
                      TensorLayout(a.out_bf16 ? DataType::BFLOAT16 : DataType::FLOAT32, PageConfig(Layout::TILE),
                                   ttnn::DRAM_MEMORY_CONFIG));
}

SsmConvStepDeviceOperation::tensor_return_value_t SsmConvStepDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.store.device());
}

ttsl::hash::hash_t SsmConvStepDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<SsmConvStepDeviceOperation>, a.taps, a.channels, a.bias, a.silu, a.first, a.segment,
        a.dyn_heads, a.residual, std::bit_cast<uint32_t>(a.scale), a.out_bf16,
        t.x.tensor_spec(), t.kernel.tensor_spec(), t.bias.tensor_spec(), t.store.tensor_spec(), t.dyn.tensor_spec());
}

namespace program {

SsmConvStepProgramFactory::cached_program_t SsmConvStepProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    const uint32_t units = a.channels / 32, K = a.taps - 1;
    IDevice* device = t.store.device();
    auto [num_cores, all_cores, core_group_1, core_group_2, units_1, units_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), units);
    const uint32_t units_max = units_1;
    TT_FATAL(units_max >= 1 && units_max <= 8, "ssm_conv_step: {} units on a core (1 to 8: the reader's gather batch)", units_max);

    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    auto make_cb = [&](uint32_t index, uint32_t bytes, bool to_dest) {
        CreateCircularBuffer(program, all_cores,
            CircularBufferConfig(bytes, {{index, tt::DataFormat::Float32}}).set_page_size(index, bytes < tile_bytes ? bytes : tile_bytes));
        if (to_dest) {
            unpack_to_dest[index] = UnpackToDestMode::UnpackToDestFp32;
        }
    };
    auto round_up = [](uint32_t bytes) { return (bytes + tile_bytes - 1) / tile_bytes * tile_bytes; };
    make_cb(cb_window, a.taps * tile_bytes, true);
    make_cb(cb_kernel, a.taps * tile_bytes, true);
    make_cb(cb_bias, tile_bytes, true);
    make_cb(cb_dyn, a.taps * tile_bytes, true);
    make_cb(cb_out, tile_bytes, false);
    const uint32_t mode = kernel_mode(t.kernel, a.first[operand_kernel], a.taps, a.channels);
    const uint32_t dyn_values = a.taps * a.dyn_heads;
    // the dynamic taps as tile-row runs of 32 (two blocks each) ahead of the gather area, 0: gathered
    const uint32_t dyn_runs = a.dyn_heads != 0 && reads_rows(t.dyn, a.first[operand_dyn]) &&
        (dyn_values <= 32 || (dyn_values % 32 == 0 && dyn_values / 32 <= 8)) ? (dyn_values + 31) / 32 : 0;
    make_cb(cb_staging, round_up(block_bytes + units_max * unit_slot_bytes(a.taps, mode, t.kernel.element_size()) +
                                 dyn_runs * 2 * block_bytes + staging_tiles * tile_bytes), false);
    make_cb(cb_values, round_up(units_max * words_per_unit(a.taps) * 4 + 256 * 4), false);   // + the dynamic taps
    make_cb(cb_rolled, round_up(units_max * K * 128 + 64), false);
    make_cb(cb_tiles, units_max * tile_bytes, false);
    make_cb(cb_token, block_bytes, false);

    // GGML_METALIUM_SSM_CONV_ZERO: the reader's tile rows of no unit, 0 left (default), 1 cleared, 2 poisoned with NaN / Inf
    // (diagnosis: the rows' independence; kernels/ssm_conv_step_reader.cpp)
    static const uint32_t zero_rows = static_cast<uint32_t>(ggml_metalium_env_int("GGML_METALIUM_SSM_CONV_ZERO", 0, 0, 2));
    // GGML_METALIUM_SSM_CONV_PLAN_LOG=1 (diagnosis): each distinct conv step's operand forms once on stderr
    static const bool plan_log = ggml_metalium_env_flag("GGML_METALIUM_SSM_CONV_PLAN_LOG", false);
    if (plan_log) {
        static std::set<std::string> said;
        const std::string line = fmt::format("Metalium conv plan: taps {} channels {} units/core {} kernel_mode {} x_rows {} bias_rows {} "
            "dyn_heads {} dyn_runs {} dyn {} {} first {}", a.taps, a.channels, units_max, mode, reads_rows(t.x, a.first[operand_x]),
            a.bias && reads_rows(t.bias, a.first[operand_bias]), a.dyn_heads, dyn_runs, a.dyn_heads ? fmt::format("{}", t.dyn.logical_shape()) : "-",
            a.dyn_heads ? fmt::format("{}", t.dyn.layout()) : "-", a.first[operand_dyn]);
        if (said.insert(line).second) {
            fprintf(stderr, "%s\n", line.c_str());
        }
    }
    // GGML_METALIUM_SSM_CONV_SPLIT (default 1): the writer RISC builds the kernel, bias and dynamic-taps tiles while the
    // reader builds the window's (0: the reader builds all)
    static const uint32_t split = ggml_metalium_env_flag("GGML_METALIUM_SSM_CONV_SPLIT", true) ? 1u : 0u;
    std::unordered_map<std::string, uint32_t> reader_args = {
        {"taps", a.taps}, {"units_max", units_max}, {"bias", a.bias ? 1u : 0u}, {"zero_rows", zero_rows}, {"split", split},
        {"fold_rows", store_width(t.store) / 32}, {"kernel_mode", mode},
        {"x_rows", reads_rows(t.x, a.first[operand_x]) ? 1u : 0u},
        {"bias_rows", a.bias && reads_rows(t.bias, a.first[operand_bias]) ? 1u : 0u},
        {"dyn_heads", a.dyn_heads}, {"channels", a.channels},
        // the dynamic taps as tile-row runs of 32 (two face-row reads each, at most 8) where they start a tile row and fill whole
        // runs, else gathered element by element
        {"dyn_rows", dyn_runs}};
    add_operand_layout(reader_args, "x", t.x, a.first[operand_x]);
    add_operand_layout(reader_args, "kernel", t.kernel, a.first[operand_kernel]);
    add_operand_layout(reader_args, "bias", t.bias, a.bias ? a.first[operand_bias] : 0);
    add_operand_layout(reader_args, "dyn", t.dyn, a.dyn_heads != 0 ? a.first[operand_dyn] : 0);
    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.kernel.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.bias.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.store.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.dyn.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    // GGML_METALIUM_SSM_CONV_ZONES=1: the kernels' phase zones for the device profiler (diagnosis)
    static const bool zones = ggml_metalium_env_flag("GGML_METALIUM_SSM_CONV_ZONES", false);
    const std::map<std::string, std::string> zone_defines = zones ? std::map<std::string, std::string>{{"SSM_CONV_ZONES", "1"}}
                                                                  : std::map<std::string, std::string>{};
    KernelHandle reader = CreateMetaliumKernel(program, "ssm_conv_step_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .defines = zone_defines, .named_compile_args = reader_args});
    KernelHandle writer = CreateMetaliumKernel(program, "ssm_conv_step_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .defines = zone_defines, .named_compile_args = {{"units_max", units_max}, {"out_bf16", a.out_bf16 ? 1u : 0u}, {"split", split},
            {"taps", a.taps}, {"kernel_mode", mode}, {"kernel_elem", static_cast<uint32_t>(t.kernel.element_size())},
            {"bias", a.bias ? 1u : 0u}, {"dyn_heads", a.dyn_heads}, {"channels", a.channels}, {"zero_rows", zero_rows}}});
    CreateMetaliumKernel(program, "ssm_conv_step_compute", all_cores, ComputeConfig{
        .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest, .math_approx_mode = false,
        .defines = zone_defines, .named_compile_args = {{"taps", a.taps}, {"bias", a.bias ? 1u : 0u}, {"silu", a.silu ? 1u : 0u},
                               {"dyn", a.dyn_heads != 0 ? 1u : 0u}, {"residual", a.residual ? 1u : 0u},
                               {"scaled", a.scale != 1.0f ? 1u : 0u}, {"scale", std::bit_cast<uint32_t>(a.scale)}}});

    const uint32_t fold_first = a.store_row * store_width(t.store) + a.segment;
    uint32_t first = 0;
    for (const CoreCoord& core : corerange_to_cores(all_cores, num_cores)) {
        const uint32_t last = first + (core_group_1.contains(core) ? units_1 : units_2);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(t.kernel.buffer()->address()), static_cast<uint32_t>(t.bias.buffer()->address()),
            static_cast<uint32_t>(t.store.buffer()->address()), fold_first, first, last,
            static_cast<uint32_t>(t.dyn.buffer()->address())});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), first, last});
        first = last;
    }
    return {std::move(program), shared_variables_t{reader, writer, all_cores}};
}

void SsmConvStepProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    const uint32_t fold_first = a.store_row * store_width(t.store) + a.segment;
    for (const CoreRange& range : vars.all_cores.ranges()) {
        for (const CoreCoord& core : range) {
            auto& reader = GetRuntimeArgs(program, vars.reader, core);
            reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
            reader[1] = static_cast<uint32_t>(t.kernel.buffer()->address());
            reader[2] = static_cast<uint32_t>(t.bias.buffer()->address());
            reader[3] = static_cast<uint32_t>(t.store.buffer()->address());
            reader[4] = fold_first;
            reader[7] = static_cast<uint32_t>(t.dyn.buffer()->address());
            GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
        }
    }
}

} // namespace program

} // namespace ssm_conv_step_device

ttnn::Tensor ssm_conv_step(const ssm_conv_step_device::operation_attributes_t& attributes,
                           const ssm_conv_step_device::tensor_args_t& tensors) {
    return ttnn::device_operation::detail::launch<ssm_conv_step_device::SsmConvStepDeviceOperation>(attributes, tensors);
}

} // namespace ttggml
