// SPDX-License-Identifier: MIT

#include "rope.hpp"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/hal.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include <cmath>
#include <cstring>
#include <tt-metalium/work_split.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

// ---- RoPEDeviceOperation ----

namespace {

// The rotated tensor of the tokens and cache forms: the source shape, or [1, T, heads, D] of a gathered row block.
ttnn::Shape rotated_shape(const rope_device::operation_attributes_t& attrs, const Tensor& src) {
    const uint32_t heads = attrs.gather_heads;
    if (heads != 0 && attrs.form == rope_form::heads) {
        return ttnn::Shape({1, heads, src.logical_shape()[-2], src.logical_shape()[-1] / heads});
    }
    return heads == 0 ? src.logical_shape()
                      : ttnn::Shape({1, src.logical_shape()[-2], heads, src.logical_shape()[-1] / heads});
}

// The rows form (rope_rows_norm). Core (g, p) gathers heads [g x hpc, ..) of the token's flat row as the rows of every head
// tile (a head a 64-byte read per face half: every row of a FLOAT32 tile, every other row of a BFLOAT16 one), takes 1 / rms per
// row, and writes head tiles [p x tpc, ..) of those heads: rows of [1, 1, H, D] (padding rows zero), or of the cache at
// slots[0]. The tables carry the token's cos / sin in every row, so the weight (row 0 of its tiles) folds in by a row
// broadcast and no row of a tile is special.
rope_device::program::RoPEProgramFactory::cached_program_t create_rows_program(
    const rope_device::operation_attributes_t& attrs, const rope_device::tensor_args_t& args, Tensor& output)
{
    tt::tt_metal::Program program{};
    const Tensor& src = args.src;
    const Tensor& tables = args.coefficients;
    const Tensor& weight = *args.weight;
    const ggml_metalium_rope_lowering& lowering = attrs.lowering;
    const bool to_cache = args.cache.has_value();
    const uint32_t H = attrs.gather_heads;
    const uint32_t Dt = lowering.head_cols / 32;
    const uint32_t hpc = attrs.rows_heads_per_core;
    const uint32_t tpc = attrs.rows_tiles_per_core;
    const uint32_t groups = (H + hpc - 1) / hpc;
    const uint32_t parts = (Dt + tpc - 1) / tpc;
    const uint32_t row_step = 32 / rope_rows_norm_max_heads_per_core(src.dtype());

    tt::tt_metal::IDevice* device = src.device();
    const auto grid = device->compute_with_storage_grid_size();
    TT_FATAL(groups * parts <= grid.x * grid.y, "rope_rows_norm: {} cores over a grid of {}", groups * parts, grid.x * grid.y);
    const CoreRangeSet all_cores = tt::tt_metal::num_cores_to_corerangeset(groups * parts, grid, true);

    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_7, tpc, tt::tt_metal::DataType::FLOAT32);   // cos
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_8, tpc, tt::tt_metal::DataType::FLOAT32);   // sin
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_9, Dt, src.dtype());   // the gathered head tiles
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_10, 1, tt::tt_metal::DataType::FLOAT32);   // 1 / rms per row
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_11, Dt, weight.dtype());   // w in row 0
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_13, tpc, tt::tt_metal::DataType::FLOAT32);   // cos x w
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_14, tpc, tt::tt_metal::DataType::FLOAT32);   // sin x w'
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_16, 2, output.dtype());
    const uint32_t slots_bytes = to_cache ? static_cast<uint32_t>(args.slots->buffer()->page_size()) : 0;
    if (to_cache) {
        const uint32_t slots_cb_bytes = (slots_bytes + 63) / 64 * 64;
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_18, slots_cb_bytes, slots_cb_bytes, tt::DataFormat::UInt32);
    }

    std::map<std::string, std::string> reader_defines{{"ROWS_NORM", "1"}};
    std::map<std::string, std::string> writer_defines{{"ROWS_NORM", "1"}};
    std::map<std::string, std::string> compute_defines{{"ROWS_NORM", "1"}, {"NORM", "1"}, {"PARTNER_TILE", "1"}};
    if (to_cache) {
        writer_defines["CACHE_ROWS"] = "1";
    }
    uint32_t inv_d_bits = 0;
    uint32_t eps_bits = 0;
    const float inv_d = 1.0f / static_cast<float>(lowering.head_cols);
    std::memcpy(&inv_d_bits, &inv_d, sizeof(inv_d_bits));
    std::memcpy(&eps_bits, &attrs.norm_eps, sizeof(eps_bits));
    compute_defines["NORM_INV_D_BITS"] = std::to_string(inv_d_bits) + "u";
    compute_defines["NORM_EPS_BITS"] = std::to_string(eps_bits) + "u";
    compute_defines["NORM_TILES"] = std::to_string(Dt);
    compute_defines["PARTNER_MAP"] = std::to_string(*rope_heads_norm_partners(lowering)) + "u";
    compute_defines["POS_SECTIONS"] = std::to_string(lowering.position_rows);

    std::vector<uint32_t> reader_ct;
    TensorAccessorArgs(*src.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*tables.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*weight.buffer()).append_to(reader_ct);
    KernelHandle reader = CreateMetaliumKernel(program, "rope_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0,
        .noc = NOC::RISCV_0_default,
        .compile_args = reader_ct,
        .defines = reader_defines,
        .named_compile_args = {}
    });
    std::vector<uint32_t> writer_ct;
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);
    if (to_cache) {
        TensorAccessorArgs(*args.slots->buffer()).append_to(writer_ct);
    }
    KernelHandle writer = CreateMetaliumKernel(program, "rope_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1,
        .noc = NOC::RISCV_1_default,
        .compile_args = writer_ct,
        .defines = writer_defines,
        .named_compile_args = {}
    });
    // every operand unpacks straight to the fp32 DST (the products and the rotation run on the SFPU)
    std::vector<UnpackToDestMode>
        unpack_to_dest(tt::tt_metal::hal::get_arch_num_circular_buffers(), UnpackToDestMode::Default);
    for (const auto cb : {tt::CBIndex::c_7, tt::CBIndex::c_8, tt::CBIndex::c_9, tt::CBIndex::c_10, tt::CBIndex::c_11,
                          tt::CBIndex::c_13, tt::CBIndex::c_14}) {
        unpack_to_dest[cb] = UnpackToDestMode::UnpackToDestFp32;
    }
    KernelHandle compute = CreateMetaliumKernel(program, "rope_compute", all_cores, ComputeConfig{
        .fp32_dest_acc_en = true,
        .unpack_to_dest_mode = unpack_to_dest,
        .compile_args = {},
        .defines = compute_defines,
        .named_compile_args = {},
    });

    // padding rows of [1, 1, H, D] past the last head are written zero by the cores of the last head group
    const bool zero_rows = !to_cache && H % 32 != 0;
    uint32_t capacity = 0;
    uint32_t capacity_tiles = 0;
    if (to_cache) {
        capacity = static_cast<uint32_t>(output.logical_shape()[2]);
        capacity_tiles = static_cast<uint32_t>(output.padded_shape()[2] / 32);
    }
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, std::nullopt, true);
    for (uint32_t i = 0; i < cores.size(); i++) {
        const uint32_t g = i / parts;
        const uint32_t p = i % parts;
        const uint32_t first_head = g * hpc;
        const uint32_t heads = std::min(hpc, H - first_head);
        const uint32_t tile_begin = p * tpc;
        const uint32_t tile_end = std::min(Dt, tile_begin + tpc);
        SetRuntimeArgs(program, reader, cores[i], std::vector<uint32_t>{
            src.buffer()->address(), tables.buffer()->address(), weight.buffer()->address(), Dt, lowering.active_tiles,
            first_head, heads, tile_begin, tile_end, row_step});
        SetRuntimeArgs(program, compute, cores[i], std::vector<uint32_t>{tile_begin, tile_end});
        std::vector<uint32_t> writer_args{
            output.buffer()->address(), Dt, first_head, heads, tile_begin, tile_end, H,
            zero_rows && g + 1 == groups ? 1u : 0u, row_step};
        if (to_cache) {
            writer_args.insert(writer_args.end(), {static_cast<uint32_t>(args.slots->buffer()->address()), slots_bytes, capacity,
                                                   capacity_tiles});
        }
        SetRuntimeArgs(program, writer, cores[i], writer_args);
    }
    return {std::move(program), rope_device::program::RoPEProgramFactory::shared_variables_t{reader, writer, all_cores}};
}

} // namespace

rope_device::RoPEDeviceOperation::program_factory_t
rope_device::RoPEDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/,
    const tensor_args_t& /*tensor_args*/)
{
    return program::RoPEProgramFactory{};
}

rope_device::RoPEDeviceOperation::spec_return_value_t
rope_device::RoPEDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args)
{
    const auto& src = tensor_args.src;
    if (operation_attributes.form == rope_form::table) {
        const ggml_metalium_rope_lowering& lowering = operation_attributes.lowering;
        const uint32_t rows = (operation_attributes.table_tokens + 31) / 32 * 32;
        return TensorSpec(
            ttnn::Shape({1, 2, rows, lowering.active_tiles * 32}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::FLOAT32, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    }
    if (operation_attributes.form == rope_form::cache ||
        (operation_attributes.form == rope_form::rows && tensor_args.cache.has_value())) {
        return tensor_args.cache->tensor_spec();
    }
    if (operation_attributes.form == rope_form::rows) {
        return TensorSpec(
            ttnn::Shape({1, 1, operation_attributes.gather_heads, operation_attributes.lowering.head_cols}),
            tt::tt_metal::TensorLayout(src.dtype(), tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    }
    return TensorSpec(
        rotated_shape(operation_attributes, src),
        tt::tt_metal::TensorLayout(
            src.dtype(),
            tt::tt_metal::PageConfig(src.layout()),
            operation_attributes.output_mem_config));
}

rope_device::RoPEDeviceOperation::tensor_return_value_t
rope_device::RoPEDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args)
{
    if (operation_attributes.form == rope_form::cache ||
        (operation_attributes.form == rope_form::rows && tensor_args.cache.has_value())) {
        return *tensor_args.cache;
    }
    auto spec = compute_output_specs(operation_attributes, tensor_args);
    return create_device_tensor(spec, tensor_args.src.device());
}

void rope_device::RoPEDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args)
{
    const auto& src_tensor = tensor_args.src;
    const auto& positions = tensor_args.positions;
    const auto& coefficients = tensor_args.coefficients;
    const auto& plan = tensor_args.plan;
    const auto& src_shape = src_tensor.logical_shape();
    const ggml_metalium_rope_lowering& lowering = operation_attributes.lowering;

    if (operation_attributes.form == rope_form::rows) {
        using tt::tt_metal::DataType;
        using tt::tt_metal::Layout;
        const uint32_t heads = operation_attributes.gather_heads;
        const uint32_t D = lowering.head_cols;
        TT_FATAL(heads > 0 && src_shape.rank() == 4 && src_shape[0] == 1 && src_shape[1] == 1 && src_shape[2] == 1 &&
            src_shape[3] == heads * D && src_tensor.layout() == Layout::TILE &&
            src_tensor.storage_type() == ttnn::StorageType::DEVICE && !src_tensor.is_sharded() &&
            (src_tensor.dtype() == DataType::BFLOAT16 || src_tensor.dtype() == DataType::FLOAT32),
            "the rows form takes one interleaved BFLOAT16 or FLOAT32 TILE row [1, 1, 1, {} x {}], got {} {}", heads, D,
            src_tensor.dtype(), src_shape);
        TT_FATAL(D % 32 == 0 && lowering.first_active_tile == 0 && lowering.active_tiles * 32 == D && lowering.active_tiles <= 8 &&
            rope_heads_norm_partners(lowering).has_value(),
            "the rows form rotates the whole head (at most 8 tiles) with whole partner tiles");
        TT_FATAL(coefficients.dtype() == DataType::FLOAT32 && coefficients.layout() == Layout::TILE &&
            coefficients.logical_shape() == ttnn::Shape({1, 2, 32, D}),
            "the rows form reads the one-token tables FLOAT32 TILE [1, 2, 32, {}], got {} {}", D, coefficients.dtype(),
            coefficients.logical_shape());
        TT_FATAL(operation_attributes.norm && tensor_args.weight.has_value(), "the rows form takes the norm weight");
        const Tensor& weight = *tensor_args.weight;
        TT_FATAL(weight.layout() == Layout::TILE && weight.storage_type() == ttnn::StorageType::DEVICE && !weight.is_sharded() &&
            (weight.dtype() == DataType::BFLOAT16 || weight.dtype() == DataType::FLOAT32) && weight.logical_shape()[-1] == D &&
            weight.logical_volume() == D,
            "the norm weight is one interleaved BFLOAT16 or FLOAT32 TILE row of {} values, got {} {}", D, weight.dtype(),
            weight.logical_shape());
        const uint32_t hpc = operation_attributes.rows_heads_per_core;
        const uint32_t tpc = operation_attributes.rows_tiles_per_core;
        TT_FATAL(hpc > 0 && hpc <= rope_rows_norm_max_heads_per_core(src_tensor.dtype()) && tpc > 0 && tpc <= D / 32,
            "the rows form gathers 1 .. {} heads and writes 1 .. {} tiles a core, got {} and {}",
            rope_rows_norm_max_heads_per_core(src_tensor.dtype()), D / 32, hpc, tpc);
        if (tensor_args.cache.has_value()) {
            TT_FATAL(tensor_args.slots.has_value(), "the rows form writes a cache at its slots");
            const Tensor& cache = *tensor_args.cache;
            const Tensor& slots = *tensor_args.slots;
            const auto cache_shape = cache.logical_shape();
            TT_FATAL(cache.dtype() == DataType::BFLOAT16 && cache.layout() == Layout::TILE &&
                cache.storage_type() == ttnn::StorageType::DEVICE && !cache.is_sharded() && cache.memory_config().is_dram() &&
                cache_shape.rank() == 4 && cache_shape[0] == 1 && cache_shape[1] == heads && cache_shape[3] == D,
                "the cache is a BFLOAT16 TILE DRAM-interleaved [1, {}, capacity, {}], got {} {}", heads, D, cache.dtype(), cache_shape);
            TT_FATAL((slots.dtype() == DataType::INT32 || slots.dtype() == DataType::UINT32) && slots.layout() == Layout::ROW_MAJOR &&
                slots.storage_type() == ttnn::StorageType::DEVICE && !slots.is_sharded() && slots.logical_volume() == 1,
                "the slots are one (U)INT32 ROW_MAJOR entry on device, got {} {}", slots.dtype(), slots.logical_shape());
        }
        return;
    }
    TT_FATAL(!operation_attributes.table_replicate ||
        (operation_attributes.form == rope_form::table && operation_attributes.table_tokens == 1),
        "only a one-token table replicates its row");

    if (operation_attributes.form == rope_form::cache) {
        TT_FATAL(tensor_args.cache.has_value() && tensor_args.slots.has_value(), "the cache form takes a cache and its slots");
        const Tensor& cache = *tensor_args.cache;
        const Tensor& slots = *tensor_args.slots;
        const ttnn::Shape rotated = rotated_shape(operation_attributes, src_tensor);
        const auto cache_shape = cache.logical_shape();
        TT_FATAL(src_tensor.dtype() == tt::tt_metal::DataType::BFLOAT16 && cache.dtype() == tt::tt_metal::DataType::BFLOAT16 &&
            cache.layout() == tt::tt_metal::Layout::TILE && cache.storage_type() == ttnn::StorageType::DEVICE &&
            !cache.is_sharded() && cache.memory_config().is_dram(),
            "the cache form takes a BFLOAT16 source and a BFLOAT16 TILE DRAM-interleaved cache, got {} and {}",
            src_tensor.dtype(), cache.dtype());
        TT_FATAL(rotated.rank() == 4 && rotated[0] == 1 && cache_shape.rank() == 4 && cache_shape[0] == 1 &&
            cache_shape[1] == rotated[-2] && cache_shape[3] == rotated[-1] && rotated[-1] % 32 == 0,
            "the cache [1, H, capacity, D] holds the rotated [1, T, H, D] heads (D a tile multiple), got {} and {}",
            cache_shape, rotated);
        TT_FATAL((slots.dtype() == tt::tt_metal::DataType::INT32 || slots.dtype() == tt::tt_metal::DataType::UINT32) &&
            slots.layout() == tt::tt_metal::Layout::ROW_MAJOR && slots.storage_type() == ttnn::StorageType::DEVICE &&
            !slots.is_sharded() && slots.logical_shape()[-1] == rotated[1] && slots.logical_volume() == rotated[1],
            "the slots are one (U)INT32 ROW_MAJOR row of {} entries on device, got {} {}", rotated[1], slots.dtype(),
            slots.logical_shape());
    }
    if (operation_attributes.norm) {
        TT_FATAL(operation_attributes.form == rope_form::tokens || operation_attributes.form == rope_form::cache ||
            (operation_attributes.form == rope_form::heads && operation_attributes.gather_heads != 0),
            "the norm rides the tokens and cache forms and the heads form over a flat source");
        TT_FATAL(lowering.first_active_tile == 0 && lowering.active_tiles * 32 == lowering.head_cols,
            "the norm needs a window over the whole head ({} of {} tiles from {})", lowering.active_tiles,
            lowering.head_cols / 32, lowering.first_active_tile);
        TT_FATAL(tensor_args.weight.has_value(), "the norm takes its weight");
        const Tensor& weight = *tensor_args.weight;
        TT_FATAL(weight.layout() == tt::tt_metal::Layout::TILE && weight.storage_type() == ttnn::StorageType::DEVICE &&
            !weight.is_sharded() && (weight.dtype() == tt::tt_metal::DataType::BFLOAT16 || weight.dtype() == tt::tt_metal::DataType::FLOAT32) &&
            weight.logical_shape()[-1] == lowering.head_cols && weight.logical_volume() == lowering.head_cols,
            "the norm weight is one interleaved BFLOAT16 or FLOAT32 TILE row of {} values, got {} {}", lowering.head_cols,
            weight.dtype(), weight.logical_shape());
    }
    if (operation_attributes.form != rope_form::tokens && operation_attributes.form != rope_form::cache) {
        TT_FATAL(operation_attributes.gather_heads == 0 || (operation_attributes.form == rope_form::heads && operation_attributes.norm),
            "the table and heads forms take no head gather (a heads form over a flat source takes the norm)");
        TT_FATAL(lowering.active_tiles > 0, "a ROPE table needs a rotated window");
        TT_FATAL(operation_attributes.form == rope_form::table || plan.dtype() == tt::tt_metal::DataType::UINT32 && plan.layout() == tt::tt_metal::Layout::ROW_MAJOR &&
            plan.logical_shape()[-1] >= lowering.head_cols / 32 * GGML_METALIUM_ROPE_PLAN_STRIDE,
            "the plan is UINT32 row-major with {} words per tile, got {} {}", GGML_METALIUM_ROPE_PLAN_STRIDE, plan.dtype(), plan.logical_shape());
    }
    if (operation_attributes.form == rope_form::table) {
        const uint32_t n_token = operation_attributes.table_tokens;
        TT_FATAL(n_token > 0 && positions.logical_shape()[-1] == lowering.position_rows * n_token,
            "positions hold {} rows of n_token = {} entries, got {}", lowering.position_rows, n_token, positions.logical_shape());
        TT_FATAL((positions.dtype() == tt::tt_metal::DataType::INT32 || positions.dtype() == tt::tt_metal::DataType::UINT32) &&
            positions.layout() == tt::tt_metal::Layout::ROW_MAJOR && positions.storage_type() == ttnn::StorageType::DEVICE,
            "positions must be (U)INT32 ROW_MAJOR on device");
        TT_FATAL(coefficients.dtype() == tt::tt_metal::DataType::FLOAT32 && coefficients.layout() == tt::tt_metal::Layout::TILE &&
            coefficients.logical_shape()[-2] == 32 && coefficients.logical_shape()[-1] == lowering.head_cols,
            "the coefficient table is one FLOAT32 tile row [1, 1, 32, {}], got {} {}", lowering.head_cols,
            coefficients.dtype(), coefficients.logical_shape());
        return;
    }
    if (operation_attributes.form == rope_form::heads) {
        const auto& tables = coefficients;
        const uint32_t flat_heads = operation_attributes.gather_heads;
        TT_FATAL(src_shape.rank() == 4 && src_shape[0] == 1 && src_shape[-2] % 32 == 0 &&
            src_tensor.layout() == tt::tt_metal::Layout::TILE && src_tensor.storage_type() == ttnn::StorageType::DEVICE &&
            !src_tensor.is_sharded(),
            "the heads form takes an interleaved TILE [1, H, T, D] with T % 32 == 0, got {}", src_shape);
        if (flat_heads != 0) {
            TT_FATAL(src_shape[1] == 1 && src_shape[-1] % flat_heads == 0 && (src_shape[-1] / flat_heads) % 32 == 0 &&
                lowering.head_cols == src_shape[-1] / flat_heads && lowering.first_active_tile == 0 &&
                lowering.active_tiles * 32 == lowering.head_cols && lowering.active_tiles <= 8 && operation_attributes.stream &&
                rope_heads_norm_partners(lowering).has_value(),
                "the heads form over a flat source takes [1, 1, T, {} x D] (D a tile multiple of at most 8 tiles, the whole head "
                "rotated, whole partner tiles, the streaming tables), got {}", flat_heads, src_shape);
        }
        const uint32_t head_width = flat_heads != 0 ? src_shape[-1] / flat_heads : src_shape[-1];
        TT_FATAL(lowering.head_cols == (head_width + 31) / 32 * 32 &&
            lowering.first_active_tile + lowering.active_tiles <= lowering.head_cols / 32,
            "the lowering plans {} head columns, the source has {}", lowering.head_cols, src_shape[-1]);
        TT_FATAL(tables.dtype() == tt::tt_metal::DataType::FLOAT32 && tables.layout() == tt::tt_metal::Layout::TILE &&
            tables.logical_shape() == ttnn::Shape({1, 2, src_shape[-2], lowering.active_tiles * 32}),
            "the tables are FLOAT32 TILE [1, 2, {}, {}], got {} {}", src_shape[-2], lowering.active_tiles * 32,
            tables.dtype(), tables.logical_shape());
        return;
    }

    const uint32_t heads = operation_attributes.gather_heads;
    if (heads != 0) {
        TT_FATAL(src_shape.rank() == 4 && src_shape[0] == 1 && src_shape[1] == 1 &&
            src_shape[-1] % (heads * 32) == 0 && src_tensor.dtype() == tt::tt_metal::DataType::BFLOAT16,
            "Head gather expects a BFLOAT16 row block [1, 1, n_token, {} * head_dim] with head_dim % 32 == 0, got {}",
            heads, src_shape);
    }
    const uint32_t n_token = heads != 0 ? src_shape[-2] : src_shape[-3];
    const uint32_t head_dim = heads != 0 ? src_shape[-1] / heads : src_tensor.padded_shape()[-1];
    TT_FATAL(positions.logical_shape()[-1] == lowering.position_rows * n_token,
        "positions hold {} rows of n_token = {} entries, got {}", lowering.position_rows, n_token, positions.logical_shape());
    TT_FATAL(positions.dtype() == tt::tt_metal::DataType::INT32 ||
        positions.dtype() == tt::tt_metal::DataType::UINT32, "positions must be of type (U)INT32");
    TT_FATAL(positions.layout() == tt::tt_metal::Layout::ROW_MAJOR, "positions must be of layout ROW_MAJOR");
    TT_FATAL(positions.storage_type() == ttnn::StorageType::DEVICE, "positions must be on device");
    TT_FATAL(src_tensor.layout() == tt::tt_metal::Layout::TILE, "Source tensor must be of layout TILE");
    TT_FATAL(src_tensor.storage_type() == ttnn::StorageType::DEVICE, "Source tensor must be on device");

    TT_FATAL(lowering.head_cols == (head_dim + 31) / 32 * 32,
        "the lowering plans {} head columns, the source has {}", lowering.head_cols, head_dim);
    TT_FATAL(lowering.window_end <= lowering.head_cols && lowering.first_active_tile + lowering.active_tiles <= lowering.head_cols / 32,
        "the rotated window [{}, {}) lies inside the {} head columns", lowering.window_begin, lowering.window_end, lowering.head_cols);
    TT_FATAL(coefficients.dtype() == tt::tt_metal::DataType::FLOAT32 && coefficients.layout() == tt::tt_metal::Layout::TILE &&
        coefficients.logical_shape()[-2] == 32 && coefficients.logical_shape()[-1] == lowering.head_cols,
        "the coefficient table is one FLOAT32 tile row [1, 1, 32, {}], got {} {}", lowering.head_cols,
        coefficients.dtype(), coefficients.logical_shape());
    TT_FATAL(plan.dtype() == tt::tt_metal::DataType::UINT32 && plan.layout() == tt::tt_metal::Layout::ROW_MAJOR &&
        plan.logical_shape()[-1] >= lowering.head_cols / 32 * GGML_METALIUM_ROPE_PLAN_STRIDE,
        "the plan is UINT32 row-major with {} words per tile, got {} {}", GGML_METALIUM_ROPE_PLAN_STRIDE, plan.dtype(), plan.logical_shape());
    TT_FATAL(coefficients.storage_type() == ttnn::StorageType::DEVICE && plan.storage_type() == ttnn::StorageType::DEVICE,
        "the coefficient table and the plan must be on device");
}

void rope_device::RoPEDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args)
{
    validate_on_program_cache_miss(operation_attributes, tensor_args);
}

std::tuple<rope_device::operation_attributes_t, rope_device::tensor_args_t>
rope_device::RoPEDeviceOperation::invoke(
    const Tensor& src,
    const Tensor& positions,
    const Tensor& coefficients,
    const Tensor& plan,
    const ggml_metalium_rope_lowering& lowering,
    std::optional<tt::tt_metal::MemoryConfig> output_mem_config,
    uint32_t gather_heads,
    bool stream,
    rope_form form,
    uint32_t table_tokens,
    std::optional<Tensor> cache,
    std::optional<Tensor> slots,
    std::optional<Tensor> norm_weight,
    float norm_eps,
    bool table_replicate,
    uint32_t rows_heads_per_core,
    uint32_t rows_tiles_per_core)
{
    const bool norm = norm_weight.has_value();
    return {
        operation_attributes_t{
            form == rope_form::table ? ttnn::DRAM_MEMORY_CONFIG : output_mem_config.value_or(src.memory_config()),
            gather_heads,
            lowering,
            stream,
            form,
            table_tokens,
            norm,
            norm ? norm_eps : 0.0f,
            table_replicate,
            rows_heads_per_core,
            rows_tiles_per_core
        },
        tensor_args_t{src, positions, coefficients, plan, std::move(cache), std::move(slots), std::move(norm_weight)}
    };
}

// ---- RoPEProgramFactory ----

rope_device::program::RoPEProgramFactory::cached_program_t
rope_device::program::RoPEProgramFactory::create(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value)
{
    if (operation_attributes.form == rope_form::rows) {
        return create_rows_program(operation_attributes, tensor_args, tensor_return_value);
    }
    tt::tt_metal::Program program{};
    const auto& src_tensor = tensor_args.src;
    const auto& positions = tensor_args.positions;
    const auto& coefficients = tensor_args.coefficients;
    const auto& plan = tensor_args.plan;
    const auto& output_tensor = tensor_return_value;
    const ggml_metalium_rope_lowering& lowering = operation_attributes.lowering;

    // The output carries [B = tokens, N = heads, D]; in plain mode that is the source shape, in gather mode
    // the source is the flat row block the reader assembles those tiles from.
    // table: one row block a token (B = T, Nt = 1), the window alone. heads: the row blocks of [1, H, T, D] are (head, token
    // tile), so B = H and Nt = T / 32 in the counts below.
    const rope_form form = operation_attributes.form;
    const bool to_cache = form == rope_form::cache;
    const ttnn::Shape rotated = to_cache ? rotated_shape(operation_attributes, src_tensor) : output_tensor.logical_shape();
    const uint32_t B = form == rope_form::table ? operation_attributes.table_tokens : rotated[-3];
    const uint32_t N = form == rope_form::table ? 1 : rotated[-2];
    const uint32_t gather_heads = operation_attributes.gather_heads;

    tt::tt_metal::IDevice* device = src_tensor.device();

    auto* src = src_tensor.buffer();
    auto* dst = output_tensor.buffer();

    const uint32_t Dt = form == rope_form::table ? lowering.active_tiles : lowering.head_cols / 32;
    const uint32_t Nt = N/32 + (N % 32 != 0);
    const uint32_t n_token_tiles = form == rope_form::heads ? Nt : (B + 31) / 32;
    const bool partner_tile = form != rope_form::table && lowering.pairing == ggml_metalium_rope_pairing::half;

    auto core_grid = device->compute_with_storage_grid_size();

    // Every tile meeting the rotated window is rotated (its pass-through columns masked); the others are copied.
    const bool heads_norm = form == rope_form::heads && operation_attributes.norm;
    const uint32_t active_tiles = lowering.active_tiles * Nt * B;
    const uint32_t passive_tiles = (Dt - lowering.active_tiles) * Nt * B;
    auto [num_cores_active,
        all_cores_active,
        core_group_1_active,
        core_group_2_active,
        work_per_core1_active,
        work_per_core2_active] =
        tt::tt_metal::split_work_to_cores(core_grid, active_tiles);
    auto [num_cores_passive,
        all_cores_passive,
        core_group_1_passive,
        core_group_2_passive,
        work_per_core1_passive,
        work_per_core2_passive] =
        tt::tt_metal::split_work_to_cores(core_grid, passive_tiles);

    auto all_cores = all_cores_active.merge(all_cores_passive);

    const uint32_t positions_bytes = form == rope_form::heads ? 16
        : (lowering.position_rows * B * sizeof(int32_t) + 15) / 16 * 16;
    const uint32_t plan_bytes = (Dt * GGML_METALIUM_ROPE_PLAN_STRIDE * sizeof(uint32_t) + 15) / 16 * 16;
    // rope_tile_stream: the window's coefficient tiles stay in L1 for the whole program (at most 16 FLOAT32 tiles, a
    // head of 512 columns); a wider window reads its tile per data tile.
    const bool stream = operation_attributes.stream;
    const bool table_resident = form != rope_form::heads && (stream || form == rope_form::table) && lowering.active_tiles <= 16;
    // heads form under rope_tile_stream: a token tile's cos and sin tiles read once for all of its heads, two token tiles deep
    const bool head_tables_resident = form == rope_form::heads && stream && lowering.active_tiles <= 8;
    const uint32_t depth = stream ? 4 : 2;
    if (form != rope_form::table) {
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_0, depth, src_tensor.dtype()); // the tile
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_17, 4, src_tensor.dtype()); // cb_bypass
    }
    if (form != rope_form::heads) {
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_1, positions_bytes, positions_bytes, tt::DataFormat::Int32);
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_2, table_resident ? std::max<uint32_t>(lowering.active_tiles, 1) : 2,
                           coefficients.dtype()); // the coefficient tile(s)
    } else {
        const uint32_t table_pages = head_tables_resident ? 2 * lowering.active_tiles : depth;
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_7, table_pages, tt::tt_metal::DataType::FLOAT32); // cos
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_8, table_pages, tt::tt_metal::DataType::FLOAT32); // sin
    }
    // the table form packs a token's cos and sin tiles together
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_16, form == rope_form::table ? 4 : depth, output_tensor.dtype()); // cb_out
    if (gather_heads != 0 && form != rope_form::heads) {
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_3, 3, src_tensor.dtype()); // two 64-byte granules per head row, aligned
    }
    const bool norm = operation_attributes.norm;
    if (norm) {
        const auto weight_dtype = tensor_args.weight->dtype();
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_9, Dt, src_tensor.dtype());   // the row block's raw tiles
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_10, 1, tt::tt_metal::DataType::FLOAT32);   // 1 / rms per row
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_11, Dt, weight_dtype);   // w in every row, resident
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_12, depth, weight_dtype);   // w under the partner columns
        if (form == rope_form::heads) {
            // the token tile's cos x w and sin x w' (rope_compute's HEADS_NORM)
            MakeCircularBuffer(program, all_cores, tt::CBIndex::c_13, lowering.active_tiles, tt::tt_metal::DataType::FLOAT32);
            MakeCircularBuffer(program, all_cores, tt::CBIndex::c_14, lowering.active_tiles, tt::tt_metal::DataType::FLOAT32);
        }
    }
    const uint32_t slots_bytes = to_cache ? static_cast<uint32_t>(tensor_args.slots->buffer()->page_size()) : 0;
    if (to_cache) {
        const uint32_t slots_cb_bytes = (slots_bytes + 63) / 64 * 64;
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_18, slots_cb_bytes, slots_cb_bytes, tt::DataFormat::UInt32);
    }
    if (partner_tile) {
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_4, GGML_METALIUM_ROPE_RUNS_MAX, src_tensor.dtype()); // run sources
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_5, plan_bytes, plan_bytes, tt::DataFormat::UInt32);
        MakeCircularBuffer(program, all_cores, tt::CBIndex::c_6, depth, src_tensor.dtype()); // the partner tile
    }

    std::map<std::string, std::string> reader_defines;
    std::map<std::string, std::string> compute_defines;
    std::map<std::string, std::string> writer_defines;
    if (table_resident) {
        reader_defines["TABLE_RESIDENT"] = "1";
        compute_defines["TABLE_RESIDENT"] = "1";
    }
    if (stream) {
        writer_defines["WRITES_FLUSHED"] = "1";
        if (partner_tile) {
            reader_defines["PARTNER_WHOLE"] = "1";
        }
    }
    compute_defines["POS_SECTIONS"] = std::to_string(lowering.position_rows);
    if (to_cache) {
        writer_defines["CACHE_ROWS"] = "1";
    }
    if (norm) {
        reader_defines["NORM"] = "1";
        compute_defines["NORM"] = "1";
        uint32_t inv_d_bits = 0;
        uint32_t eps_bits = 0;
        const float inv_d = 1.0f / static_cast<float>(lowering.head_cols);
        std::memcpy(&inv_d_bits, &inv_d, sizeof(inv_d_bits));
        std::memcpy(&eps_bits, &operation_attributes.norm_eps, sizeof(eps_bits));
        compute_defines["NORM_INV_D_BITS"] = std::to_string(inv_d_bits) + "u";
        compute_defines["NORM_EPS_BITS"] = std::to_string(eps_bits) + "u";
        compute_defines["NORM_TILES"] = std::to_string(Dt);
        if (heads_norm) {
            TT_FATAL(head_tables_resident, "the heads form's norm reads its tables resident");
            reader_defines["HEADS_NORM"] = "1";
            compute_defines["HEADS_NORM"] = "1";
            compute_defines["PARTNER_MAP"] = std::to_string(*rope_heads_norm_partners(lowering)) + "u";
        }
    }
    if (form == rope_form::table) {
        reader_defines["TABLE_ONLY"] = "1";
        compute_defines["TABLE_ONLY"] = "1";
        writer_defines["TABLE_ONLY"] = "1";
        if (operation_attributes.table_replicate) {
            compute_defines["TABLE_REPLICATE"] = "1";
            writer_defines["TABLE_REPLICATE"] = "1";
        }
    } else if (form == rope_form::heads) {
        reader_defines["HEAD_TABLES"] = "1";
        compute_defines["HEAD_TABLES"] = "1";
        if (head_tables_resident) {
            reader_defines["HEAD_TABLES_RESIDENT"] = "1";
            compute_defines["HEAD_TABLES_RESIDENT"] = "1";
            writer_defines["HEAD_TABLES_RESIDENT"] = "1";
        }
    }
    if (gather_heads != 0 && form != rope_form::heads) {
        reader_defines["GATHER_HEADS"] = "1";
    }
    if (partner_tile) {
        reader_defines["PARTNER_TILE"] = "1";
        compute_defines["PARTNER_TILE"] = "1";
    }
    if (lowering.mscale != 1.f) {
        compute_defines["MSCALE"] = to_string_precise(lowering.mscale);
    }

    std::vector<uint32_t> reader_compile_time_args;
    TensorAccessorArgs(*src).append_to(reader_compile_time_args);
    TensorAccessorArgs(*coefficients.buffer()).append_to(reader_compile_time_args);
    TensorAccessorArgs(*plan.buffer()).append_to(reader_compile_time_args);
    RuntimePageSizeAccessorArgs(*positions.buffer()).append_to(reader_compile_time_args);
    if (norm) {
        TensorAccessorArgs(*tensor_args.weight->buffer()).append_to(reader_compile_time_args);
    }
    KernelHandle reader = CreateMetaliumKernel(program, "rope_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0,
        .noc = NOC::RISCV_0_default,
        .compile_args = reader_compile_time_args,
        .defines = reader_defines,
        .named_compile_args = {}
    });

    std::vector<uint32_t> writer_compile_time_args;
    TensorAccessorArgs(*dst).append_to(writer_compile_time_args);
    if (to_cache) {
        TensorAccessorArgs(*tensor_args.slots->buffer()).append_to(writer_compile_time_args);
    }
    KernelHandle writer = CreateMetaliumKernel(program, "rope_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1,
        .noc = NOC::RISCV_1_default,
        .compile_args = writer_compile_time_args,
        .defines = writer_defines,
        .named_compile_args = {}
    });

    // FLOAT32 operands unpack straight to the fp32 DST: the coefficient tile always, the data tiles when an F32
    // activation arrives (the unpacker reads a FLOAT32 operand as TF32 otherwise). The JIT refuses a vector shorter
    // than the architecture's circular-buffer count, so the size comes from the HAL, not a literal.
    std::vector<UnpackToDestMode>
        unpack_to_dest(tt::tt_metal::hal::get_arch_num_circular_buffers(), UnpackToDestMode::Default);
    unpack_to_dest[tt::CBIndex::c_0] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[tt::CBIndex::c_2] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[tt::CBIndex::c_6] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[tt::CBIndex::c_7] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[tt::CBIndex::c_8] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[tt::CBIndex::c_9] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[tt::CBIndex::c_10] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[tt::CBIndex::c_11] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[tt::CBIndex::c_12] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[tt::CBIndex::c_13] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[tt::CBIndex::c_14] = UnpackToDestMode::UnpackToDestFp32;
    if (heads_norm) {
        // rope_compute's HEADS_NORM multiplies the tables by the weight on the FPU: those unpack to the source registers
        unpack_to_dest[tt::CBIndex::c_7] = UnpackToDestMode::Default;
        unpack_to_dest[tt::CBIndex::c_8] = UnpackToDestMode::Default;
        unpack_to_dest[tt::CBIndex::c_11] = UnpackToDestMode::Default;
    }
    KernelHandle compute = CreateMetaliumKernel(program, "rope_compute", all_cores, ComputeConfig{
        .fp32_dest_acc_en = true,
        .unpack_to_dest_mode = unpack_to_dest,
        .compile_args = {},
        .defines = compute_defines,
        .named_compile_args = {},
    });

    uint32_t active_id = 0;
    uint32_t passive_id = 0;
    for (const auto& range : all_cores.ranges()) {
        for (const auto& core : range) {
            uint32_t active_size = 0;
            uint32_t passive_size = 0;

            if (core_group_1_active.contains(core)) {
                active_size = work_per_core1_active;
            } else if (core_group_2_active.contains(core)) {
                active_size = work_per_core2_active;
            }

            if (core_group_1_passive.contains(core)) {
                passive_size = work_per_core1_passive;
            } else if (core_group_2_passive.contains(core)) {
                passive_size = work_per_core2_passive;
            }

            SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{
                src->address(), coefficients.buffer()->address(), plan.buffer()->address(), positions.buffer()->address(),
                Dt, Nt, B, lowering.first_active_tile, lowering.active_tiles,
                active_id, active_id + active_size, passive_id, passive_id + passive_size, N, lowering.position_rows,
                n_token_tiles, norm ? static_cast<uint32_t>(tensor_args.weight->buffer()->address()) : 0u});
            SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{
                Nt, B, lowering.active_tiles, active_id, active_id + active_size});
            std::vector<uint32_t> writer_args{
                dst->address(), Dt, lowering.first_active_tile, lowering.active_tiles,
                active_id, active_id + active_size, passive_id, passive_id + passive_size, n_token_tiles};
            if (form == rope_form::heads) {
                writer_args.push_back(B);   // the head count
            }
            if (to_cache) {
                const auto padded = output_tensor.padded_shape();
                writer_args.insert(writer_args.end(), {static_cast<uint32_t>(tensor_args.slots->buffer()->address()), slots_bytes,
                                                       N, Nt, static_cast<uint32_t>(output_tensor.logical_shape()[2]),
                                                       static_cast<uint32_t>(padded[2] / 32)});
            }
            SetRuntimeArgs(program, writer, core, writer_args);

            active_id += active_size;
            passive_id += passive_size;
        }
    }

    return {std::move(program), shared_variables_t{reader, writer, all_cores}};
}

void rope_device::program::RoPEProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value)
{
    auto& program = cached_program.program;
    const auto& reader = cached_program.shared_variables.reader;
    const auto& writer = cached_program.shared_variables.writer;
    const auto& all_cores = cached_program.shared_variables.all_cores;

    if (operation_attributes.form == rope_form::rows) {
        for (const auto& range : all_cores.ranges()) {
            for (const auto& core : range) {
                auto& reader_args = GetRuntimeArgs(program, reader, core);
                reader_args[0] = tensor_args.src.buffer()->address();
                reader_args[1] = tensor_args.coefficients.buffer()->address();
                reader_args[2] = tensor_args.weight->buffer()->address();
                auto& writer_args = GetRuntimeArgs(program, writer, core);
                writer_args[0] = tensor_return_value.buffer()->address();
                if (tensor_args.slots.has_value()) {
                    writer_args[9] = tensor_args.slots->buffer()->address();
                }
            }
        }
        return;
    }
    for (const auto& range : all_cores.ranges()) {
        for (const auto& core : range) {
            {
                auto& runtime_args = GetRuntimeArgs(program, reader, core);
                runtime_args[0] = tensor_args.src.buffer()->address();
                runtime_args[1] = tensor_args.coefficients.buffer()->address();
                runtime_args[2] = tensor_args.plan.buffer()->address();
                runtime_args[3] = tensor_args.positions.buffer()->address();
                if (tensor_args.weight.has_value()) {
                    runtime_args[16] = tensor_args.weight->buffer()->address();
                }
            }
            {
                auto& runtime_args = GetRuntimeArgs(program, writer, core);
                runtime_args[0] = tensor_return_value.buffer()->address();
                if (tensor_args.slots.has_value()) {
                    runtime_args[9] = tensor_args.slots->buffer()->address();
                }
            }
        }
    }
}

// ---- rope ----

ttnn::Tensor rope(
    const Tensor& src, const Tensor& positions, const Tensor& coefficients, const Tensor& plan,
    const ggml_metalium_rope_lowering& lowering, std::optional<tt::tt_metal::MemoryConfig> output_mem_config,
    uint32_t gather_heads, bool stream, std::optional<Tensor> norm_weight, float norm_eps)
{
    auto [attrs, args] = rope_device::RoPEDeviceOperation::invoke(
        src, positions, coefficients, plan, lowering, std::move(output_mem_config), gather_heads, stream, rope_form::tokens, 0,
        std::nullopt, std::nullopt, std::move(norm_weight), norm_eps);
    return ttnn::device_operation::detail::launch<rope_device::RoPEDeviceOperation>(attrs, args);
}

ttnn::Tensor rope_tables(
    const Tensor& positions, const Tensor& coefficients, const ggml_metalium_rope_lowering& lowering, uint32_t n_tokens,
    bool replicate)
{
    // the table form reads no source and no plan: the coefficient tile row stands in for both
    auto [attrs, args] = rope_device::RoPEDeviceOperation::invoke(
        coefficients, positions, coefficients, coefficients, lowering, std::nullopt, 0, true, rope_form::table, n_tokens,
        std::nullopt, std::nullopt, std::nullopt, 0.0f, replicate);
    return ttnn::device_operation::detail::launch<rope_device::RoPEDeviceOperation>(attrs, args);
}

ttnn::Tensor rope_heads(
    const Tensor& src, const Tensor& tables, const Tensor& plan, const ggml_metalium_rope_lowering& lowering,
    std::optional<tt::tt_metal::MemoryConfig> output_mem_config, bool stream)
{
    // the heads form reads no positions: the tables stand in for them and for the coefficient tiles
    auto [attrs, args] = rope_device::RoPEDeviceOperation::invoke(
        src, tables, tables, plan, lowering, std::move(output_mem_config), 0, stream, rope_form::heads, 0);
    return ttnn::device_operation::detail::launch<rope_device::RoPEDeviceOperation>(attrs, args);
}

std::optional<uint32_t> rope_heads_norm_partners(const ggml_metalium_rope_lowering& lowering)
{
    if (lowering.pairing != ggml_metalium_rope_pairing::half) {
        return std::nullopt;   // the adjacent pairing's partner weight is not a whole tile
    }
    const uint32_t tiles = lowering.head_cols / 32;
    if (tiles > 8) {
        return std::nullopt;
    }
    const std::vector<uint32_t> plan = ggml_metalium_rope_plan(lowering);
    uint32_t map = 0;
    for (uint32_t t = lowering.first_active_tile; t < lowering.first_active_tile + lowering.active_tiles; t++) {
        const uint32_t* runs = plan.data() + t * GGML_METALIUM_ROPE_PLAN_STRIDE;
        // one run of all 32 columns from column 0 of another tile
        if (runs[0] != 1 || runs[1] != 0 || runs[2] != 32 || runs[4] != 0 || runs[3] == t || runs[3] >= tiles) {
            return std::nullopt;
        }
        map |= runs[3] << (4 * t);
    }
    return map;
}

ttnn::Tensor rope_heads_norm(
    const Tensor& src, uint32_t heads, const Tensor& tables, const Tensor& plan, const ggml_metalium_rope_lowering& lowering,
    const Tensor& norm_weight, float norm_eps)
{
    // the heads form reads no positions: the tables stand in for them and for the coefficient tiles
    auto [attrs, args] = rope_device::RoPEDeviceOperation::invoke(
        src, tables, tables, plan, lowering, ttnn::DRAM_MEMORY_CONFIG, heads, /*stream=*/true, rope_form::heads, 0,
        std::nullopt, std::nullopt, norm_weight, norm_eps);
    return ttnn::device_operation::detail::launch<rope_device::RoPEDeviceOperation>(attrs, args);
}

ttnn::Tensor rope_into_cache(
    const Tensor& src, const Tensor& positions, const Tensor& coefficients, const Tensor& plan,
    const ggml_metalium_rope_lowering& lowering, const Tensor& cache, const Tensor& slots, uint32_t gather_heads, bool stream,
    std::optional<Tensor> norm_weight, float norm_eps)
{
    auto [attrs, args] = rope_device::RoPEDeviceOperation::invoke(
        src, positions, coefficients, plan, lowering, std::nullopt, gather_heads, stream, rope_form::cache, 0, cache, slots,
        std::move(norm_weight), norm_eps);
    return ttnn::device_operation::detail::launch<rope_device::RoPEDeviceOperation>(attrs, args);
}

uint32_t rope_rows_norm_max_heads_per_core(tt::tt_metal::DataType src_dtype)
{
    return src_dtype == tt::tt_metal::DataType::FLOAT32 ? 32 : 16;
}

ttnn::Tensor rope_rows_norm(
    const Tensor& src, uint32_t heads, const Tensor& tables, const Tensor& plan, const ggml_metalium_rope_lowering& lowering,
    const Tensor& norm_weight, float norm_eps, std::optional<Tensor> cache, std::optional<Tensor> slots, uint32_t heads_per_core,
    uint32_t tiles_per_core)
{
    // the rows form reads no positions: the tables stand in for them and for the coefficient tiles
    auto [attrs, args] = rope_device::RoPEDeviceOperation::invoke(
        src, tables, tables, plan, lowering, ttnn::DRAM_MEMORY_CONFIG, heads, /*stream=*/true, rope_form::rows, 0,
        std::move(cache), std::move(slots), norm_weight, norm_eps, false, heads_per_core, tiles_per_core);
    return ttnn::device_operation::detail::launch<rope_device::RoPEDeviceOperation>(attrs, args);
}

} // namespace ttggml
