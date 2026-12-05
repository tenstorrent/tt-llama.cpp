// SPDX-License-Identifier: MIT

// The rel_bias_mask path: the per-head mask of a relative-position bias at one token (rel-bias-mask.hpp) as one program
// (rel_bias_mask.hpp). Per op it is the sinks' subtraction, a permute, the row gather, a permute and the mask's add.

#include "rel_bias_mask.hpp"

#include <bit>
#include <map>
#include <string>
#include <string_view>
#include <vector>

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

namespace {

constexpr uint32_t tile_side = tt::constants::TILE_HEIGHT;
constexpr uint32_t max_table_tiles = 64;
constexpr uint32_t max_ids_row_bytes = 256 * 1024;

bool in_dram(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram();
}

bool float_tiles(const Tensor& t) {
    return in_dram(t) && t.layout() == Layout::TILE && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32) &&
        t.tensor_spec().tile().get_height() == tile_side && t.tensor_spec().tile().get_width() == tile_side;
}

// every dim but the last two is 1
bool one_plane(const ttnn::Shape& s) {
    for (size_t d = 0; d + 2 < s.rank(); ++d) {
        if (s[d] != 1) {
            return false;
        }
    }
    return s.rank() >= 2;
}

} // namespace

const char * rel_bias_mask_operand_refusal(const Tensor& table, const Tensor& sinks, const Tensor& ids, const Tensor& mask) {
    if (!float_tiles(table) || !float_tiles(sinks) || !float_tiles(mask)) {
        return "the table, the sinks and the mask must be FLOAT32 or BFLOAT16 32 x 32 tiles, DRAM interleaved";
    }
    if (!in_dram(ids) || (ids.dtype() != DataType::INT32 && ids.dtype() != DataType::UINT32) ||
        (ids.layout() != Layout::ROW_MAJOR && ids.layout() != Layout::TILE) ||
        (ids.layout() == Layout::TILE && (ids.tensor_spec().tile().get_height() != tile_side ||
                                          ids.tensor_spec().tile().get_width() != tile_side))) {
        return "the ids must be INT32 or UINT32, ROW_MAJOR or 32 x 32 tiles, DRAM interleaved";
    }
    const auto ts = table.logical_shape(), ss = sinks.logical_shape(), is = ids.logical_shape(), ms = mask.logical_shape();
    if (!one_plane(ts) || !one_plane(ss) || !one_plane(is) || !one_plane(ms) || ss[-2] != 1 || is[-2] != 1 || ms[-2] != 1) {
        return "the table must be one [H, P] plane and the sinks, the ids and the mask one row each";
    }
    const uint32_t H = ts[-2], P = ts[-1], n = is[-1];
    if (H == 0 || H > tile_side || ss[-1] != H || ms[-1] != n || n == 0 || n % tile_side != 0 ||
        (P + tile_side - 1) / tile_side > max_table_tiles) {
        return "H must be at most 32, the sinks H wide, the ids and the mask n wide (a multiple of 32), P at most 2048";
    }
    if (ids.layout() == Layout::ROW_MAJOR && (ids.buffer()->num_pages() != 1 || ids.buffer()->page_size() < n * 4 ||
                                              ids.buffer()->page_size() > max_ids_row_bytes)) {
        return "the ROW_MAJOR ids must be one page of at most 256 KiB";
    }
    return nullptr;
}

const char * rel_bias_mask_fold_refusal(const Tensor& w, const Tensor& r, const Tensor& sinks, const Tensor& ids, const Tensor& mask,
                                        uint32_t positions) {
    if (!float_tiles(w) || !float_tiles(r)) {
        return "w and r must be FLOAT32 or BFLOAT16 32 x 32 tiles, DRAM interleaved";
    }
    const auto ws = w.logical_shape(), rs = r.logical_shape();
    if (!one_plane(ws) || !one_plane(rs) || ws[-1] != rs[-1] || ws[-1] == 0 || ws[-1] > tile_side || ws[-2] == 0 ||
        positions < ws[-2] || (ws[-2] + tile_side - 1) / tile_side > max_table_tiles) {
        return "w must be one [Pw, K] plane and r one [H, K] plane, K at most 32, Pw at most the positions and 2048";
    }
    // the table's checks on a [H, positions] stand-in: r's shape stands for its rows
    if (rs[-2] == 0 || rs[-2] > tile_side || sinks.logical_shape()[-1] != rs[-2]) {
        return "H must be at most 32 and the sinks H wide";
    }
    const char * refusal = rel_bias_mask_operand_refusal(r, sinks, ids, mask);
    return refusal != nullptr && std::string_view(refusal).find("P at most") == std::string_view::npos ? refusal : nullptr;
}

namespace rel_bias_mask_device {

RelBiasMaskDeviceOperation::program_factory_t RelBiasMaskDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::RelBiasMaskProgramFactory{};
}

void RelBiasMaskDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = a.fold ? rel_bias_mask_fold_refusal(t.table, t.r, t.sinks, t.ids, t.mask, a.positions)
                                  : rel_bias_mask_operand_refusal(t.table, t.sinks, t.ids, t.mask);
    TT_FATAL(refusal == nullptr && (a.out_dtype == DataType::BFLOAT16 || a.out_dtype == DataType::FLOAT32),
             "rel_bias_mask: {} (table {} {}, sinks {} {}, ids {} {} {}, mask {} {}, out {})",
             refusal ? refusal : "the output must be BFLOAT16 or FLOAT32", t.table.logical_shape(), t.table.dtype(),
             t.sinks.logical_shape(), t.sinks.dtype(), t.ids.logical_shape(), t.ids.dtype(), t.ids.layout(),
             t.mask.logical_shape(), t.mask.dtype(), a.out_dtype);
}

void RelBiasMaskDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

RelBiasMaskDeviceOperation::spec_return_value_t RelBiasMaskDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const uint32_t H = (a.fold ? t.r : t.table).logical_shape()[-2], n = t.ids.logical_shape()[-1];
    const ttnn::Shape shape = a.decode_form ? ttnn::Shape({1, 1, H, n}) : ttnn::Shape({1, H, 1, n});
    return TensorSpec(shape, TensorLayout(a.out_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

RelBiasMaskDeviceOperation::tensor_return_value_t RelBiasMaskDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.table.device());
}

ttsl::hash::hash_t RelBiasMaskDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<RelBiasMaskDeviceOperation>, a.out_dtype,
        a.decode_form, std::bit_cast<uint32_t>(a.decode_scale), a.fold, a.positions,
        t.table.tensor_spec(), t.sinks.tensor_spec(), t.ids.tensor_spec(), t.mask.tensor_spec(), t.r.tensor_spec());
}

namespace program {

RelBiasMaskProgramFactory::cached_program_t RelBiasMaskProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    // folded: `table` is w [Pw, K] (its tiles down the rows), H from r; else the table [H, P] (its tiles across)
    const uint32_t H = (a.fold ? t.r : t.table).logical_shape()[-2], n = t.ids.logical_shape()[-1];
    const uint32_t P = a.fold ? a.positions : t.table.logical_shape()[-1];
    const uint32_t w_rows = a.fold ? t.table.logical_shape()[-2] : 0, K = a.fold ? t.table.logical_shape()[-1] : 0;
    const uint32_t table_tiles = ((a.fold ? w_rows : P) + tile_side - 1) / tile_side, blocks = n / tile_side;
    const bool ids_tiles = t.ids.layout() == Layout::TILE;

    // GGML_METALIUM_REL_BIAS_FAST (default on, =0 off): folded in the decode form, the reader reads only the block's w rows (64 B
    // windows) and writes w^T's k_width rows; the sinks (a column) and the mask (a row) are broadcast on the SFPU, the rows
    // past the heads cleared by a row mask column, in place of three element-wise tiles a block
    static const bool fast_env = ggml_metalium_env_flag("GGML_METALIUM_REL_BIAS_FAST", true);
    const bool fast = fast_env && a.fold && a.decode_form && K <= tile_side;
    IDevice* device = t.table.device();
    auto [num_cores, all_cores, core_group_1, core_group_2, units_1, units_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), blocks);

    const tt::DataFormat f32 = tt::DataFormat::Float32;
    const tt::DataFormat table_format = datatype_to_dataformat_converter(t.table.dtype());
    const tt::DataFormat sinks_format = datatype_to_dataformat_converter(t.sinks.dtype());
    const tt::DataFormat mask_format = datatype_to_dataformat_converter(t.mask.dtype());
    const tt::DataFormat out_format = datatype_to_dataformat_converter(a.out_dtype);
    const uint32_t f32_bytes = tt::tile_size(f32), table_bytes = tt::tile_size(table_format),
                   sinks_bytes = tt::tile_size(sinks_format), mask_bytes = tt::tile_size(mask_format),
                   out_bytes = tt::tile_size(out_format);
    const uint32_t ids_bytes = ids_tiles ? tt::tile_size(tt::DataFormat::UInt32) : static_cast<uint32_t>(t.ids.buffer()->page_size());
    const uint32_t ids_scratch = (ids_bytes + 31) / 32 * 32;
    auto make_cb = [&](CB index, uint32_t pages, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(pages * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, 2, f32, f32_bytes);                    // G: the gathered table values, rows = heads
    make_cb(CB::c_1, 2, f32, f32_bytes);                    // S: each head's sink along its row (fast: down column 0, once)
    make_cb(CB::c_2, 2, f32, f32_bytes);                    // M: the block's mask values down every head's row (fast: row 0)
    if (fast) {
        make_cb(CB::c_3, 1, table_format, tile_side * 128);     // reader scratch: the block's w rows, 64 B windows
        make_cb(CB::c_10, 1, f32, f32_bytes);                   // 1 down column 0 for the heads: the row mask
    } else {
        make_cb(CB::c_3, table_tiles, table_format, table_bytes);   // reader scratch: the table, held for the run
    }
    make_cb(CB::c_4, 1, sinks_format, sinks_bytes);         // reader scratch: the sinks
    make_cb(CB::c_5, 1, tt::DataFormat::UInt32, ids_scratch);   // reader scratch: the ids row or the block's ids tile
    make_cb(CB::c_6, 1, mask_format, mask_bytes);           // reader scratch: the block's mask tile
    make_cb(CB::c_16, 2, out_format, out_bytes);
    make_cb(CB::c_17, 1, out_format, out_bytes);            // writer scratch: an output tile, row 0 per head
    const tt::DataFormat r_format = datatype_to_dataformat_converter(t.r.dtype());
    if (a.fold) {
        const tt::DataFormat bf16 = tt::DataFormat::Float16_b;
        make_cb(CB::c_7, 2, bf16, tt::tile_size(bf16));       // the block's gathered w rows (row c = w[ids[c]]), BFLOAT16
        make_cb(CB::c_8, 1, bf16, tt::tile_size(bf16));       // r as BFLOAT16, rows past H and columns past K zeroed
        make_cb(CB::c_9, 1, r_format, tt::tile_size(r_format));   // reader scratch: r as held
    }

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.table.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.sinks.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.ids.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.mask.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.r.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest[CB::c_0] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[CB::c_1] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[CB::c_2] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[CB::c_10] = UnpackToDestMode::UnpackToDestFp32;

    // GGML_METALIUM_REL_BIAS_ZONES=1: the kernels' phase zones for the device profiler (diagnosis)
    static const bool zones = ggml_metalium_env_flag("GGML_METALIUM_REL_BIAS_ZONES", false);
    const std::map<std::string, std::string> zone_defines = zones ? std::map<std::string, std::string>{{"REL_BIAS_ZONES", "1"}}
                                                                  : std::map<std::string, std::string>{};
    KernelHandle reader = CreateMetaliumKernel(program, "rel_bias_mask_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .defines = zone_defines,
        .named_compile_args = {{"heads", H}, {"positions", P}, {"table_tiles", table_tiles},
                               {"table_bf16", table_format == f32 ? 0u : 1u}, {"sinks_bf16", sinks_format == f32 ? 0u : 1u},
                               {"mask_bf16", mask_format == f32 ? 0u : 1u}, {"ids_tiles", ids_tiles ? 1u : 0u},
                               {"table_bytes", table_bytes}, {"sinks_bytes", sinks_bytes}, {"mask_bytes", mask_bytes},
                               {"ids_bytes", ids_bytes}, {"decode_form", a.decode_form ? 1u : 0u},
                               {"fold", a.fold ? 1u : 0u}, {"w_rows", w_rows}, {"k_width", K},
                               {"r_bytes", static_cast<uint32_t>(tt::tile_size(r_format))}, {"r_bf16", r_format == f32 ? 0u : 1u},
                               {"fast", fast ? 1u : 0u}}});
    KernelHandle writer = CreateMetaliumKernel(program, "rel_bias_mask_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .defines = zone_defines,
        .named_compile_args = {{"heads", H}, {"blocks", blocks}, {"tile_bytes", out_bytes},
                               {"value_bytes", out_format == f32 ? 4u : 2u}, {"decode_form", a.decode_form ? 1u : 0u}}});
    KernelHandle compute = CreateMetaliumKernel(program, "rel_bias_mask_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false, .defines = zone_defines,
        .named_compile_args = {{"decode_form", a.decode_form ? 1u : 0u},
                               {"decode_scale", std::bit_cast<uint32_t>(a.decode_scale)}, {"fold", a.fold ? 1u : 0u},
                               {"fast", fast ? 1u : 0u}}});

    uint32_t first = 0;
    for (const CoreCoord& core : corerange_to_cores(all_cores, num_cores)) {
        const uint32_t last = first + (core_group_1.contains(core) ? units_1 : units_2);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.table.buffer()->address()),
            static_cast<uint32_t>(t.sinks.buffer()->address()), static_cast<uint32_t>(t.ids.buffer()->address()),
            static_cast<uint32_t>(t.mask.buffer()->address()), first, last, static_cast<uint32_t>(t.r.buffer()->address())});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{last - first});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), first, last});
        first = last;
    }
    return {std::move(program), shared_variables_t{reader, writer, all_cores}};
}

void RelBiasMaskProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreRange& range : vars.all_cores.ranges()) {
        for (const CoreCoord& core : range) {
            auto& reader = GetRuntimeArgs(program, vars.reader, core);
            reader[0] = static_cast<uint32_t>(t.table.buffer()->address());
            reader[1] = static_cast<uint32_t>(t.sinks.buffer()->address());
            reader[2] = static_cast<uint32_t>(t.ids.buffer()->address());
            reader[3] = static_cast<uint32_t>(t.mask.buffer()->address());
            reader[6] = static_cast<uint32_t>(t.r.buffer()->address());
            GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
        }
    }
}

} // namespace program

} // namespace rel_bias_mask_device

ttnn::Tensor rel_bias_mask(const Tensor& table, const Tensor& sinks, const Tensor& ids, const Tensor& mask, DataType out_dtype,
                           bool decode_form, float decode_scale) {
    return ttnn::device_operation::detail::launch<rel_bias_mask_device::RelBiasMaskDeviceOperation>(
        rel_bias_mask_device::operation_attributes_t{out_dtype, decode_form, decode_scale, false, 0},
        rel_bias_mask_device::tensor_args_t{table, sinks, ids, mask, table});
}

ttnn::Tensor rel_bias_mask_folded(const Tensor& w, const Tensor& r, const Tensor& sinks, const Tensor& ids, const Tensor& mask,
                                  uint32_t positions, DataType out_dtype, bool decode_form, float decode_scale) {
    return ttnn::device_operation::detail::launch<rel_bias_mask_device::RelBiasMaskDeviceOperation>(
        rel_bias_mask_device::operation_attributes_t{out_dtype, decode_form, decode_scale, true, positions},
        rel_bias_mask_device::tensor_args_t{w, sinks, ids, mask, r});
}

} // namespace ttggml
