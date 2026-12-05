// SPDX-License-Identifier: MIT

#include "tile_rows_scatter.hpp"

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#include "tt-metalium/hal.hpp"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/operations/core/to_layout/to_layout_op.hpp>
#include <ttnn/operations/core/to_memory_config/to_memory_config_op.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

// The kernel aligns a source read down to the DRAM read alignment, which only a DRAM page is sure to start on (an L1 page
// is 16 B aligned).
static bool dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM &&
           t.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
}

// The kernel addresses a value as (plane, row, column) of the logical shape in 32 x 32 tiles, the tile rows of a plane
// padded to the next tile only.
static bool padded_to_the_next_tile(const Tensor& t) {
    const auto& logical = t.logical_shape();
    const auto& padded = t.padded_shape();
    bool tight = logical.rank() == padded.rank() && logical.rank() >= 2;
    for (int d = 0; tight && d < (int) logical.rank(); d++) {
        tight = padded[d] == (d >= (int) logical.rank() - 2 ? (logical[d] + 31) / 32 * 32 : logical[d]);
    }
    return tight;
}

namespace tile_rows_scatter_device {

// A unit of work is one block of a written row: a row of 8192 values is spread over 32 cores.
static constexpr uint32_t row_block = 256;
// Segments one core queues before it waits for their source reads and issues their writes (tile_rows_scatter_dm).
static constexpr uint32_t batch = 64;
// Index values read into L1 at a time.
static constexpr uint32_t index_chunk = 256;
// L1 bytes of a queued segment's record: source, bytes, destination NOC address (tile_rows_scatter_dm).
static constexpr uint32_t record_bytes = 16;

static uint64_t written_rows(const operation_attributes_t& a, const tensor_args_t& t) {
    return (uint64_t) t.index.logical_shape()[3] * a.planes2 * a.planes3;
}

// The runtime arguments every core shares (tile_rows_scatter_dm, 0-17); the core's item range follows them.
static std::vector<uint32_t> shared_runtime_args(const operation_attributes_t& a, const tensor_args_t& t, const Tensor& dst) {
    const auto rows = t.rows.logical_shape(), index = t.index.logical_shape(), out = dst.logical_shape();
    return {
        (uint32_t) t.rows.buffer()->address(), (uint32_t) t.index.buffer()->address(), (uint32_t) dst.buffer()->address(),
        (uint32_t) t.index.buffer()->aligned_page_size(), index[3], a.planes2, index[2], index[1], a.width,
        a.view.rows, a.view.offset, a.view.stride1, a.view.stride2, a.view.stride3,
        out[-1], out[-2], rows[-1], rows[-2],
    };
}

TileRowsScatterDeviceOperation::program_factory_t
TileRowsScatterDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*t*/) {
    return program::TileRowsScatterProgramFactory{};
}

void TileRowsScatterDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& a, const tensor_args_t& t) {
    for (const Tensor* operand : {&t.rows, &t.index, &t.dst}) {
        TT_FATAL(operand->storage_type() == ttnn::StorageType::DEVICE && operand->buffer() != nullptr,
                 "scatter_tile_rows: operands must be on device");
        TT_FATAL(dram_interleaved(*operand), "scatter_tile_rows: DRAM interleaved operands only (got {})",
                 operand->memory_config());
    }
    TT_FATAL(t.rows.layout() == tt::tt_metal::Layout::TILE && t.dst.layout() == tt::tt_metal::Layout::TILE,
             "scatter_tile_rows: the rows and the destination must be TILE layout");
    TT_FATAL(t.rows.dtype() == t.dst.dtype(), "scatter_tile_rows: the rows must have the destination's dtype (got {} and {})",
             t.rows.dtype(), t.dst.dtype());
    TT_FATAL(t.dst.dtype() == tt::tt_metal::DataType::BFLOAT16 || t.dst.dtype() == tt::tt_metal::DataType::FLOAT32,
             "scatter_tile_rows: BFLOAT16 or FLOAT32 tiles only (got {}): a block-float face row shares one exponent "
             "across the values a row write would split", t.dst.dtype());
    for (const Tensor* operand : {&t.rows, &t.dst}) {
        TT_FATAL(operand->buffer()->page_size() == operand->buffer()->aligned_page_size(),
                 "scatter_tile_rows: a tile page must be its aligned page size ({} vs {})",
                 operand->buffer()->page_size(), operand->buffer()->aligned_page_size());
        const auto tile = operand->tensor_spec().tile();
        TT_FATAL(tile.get_tile_shape() == (std::array<uint32_t, 2>{32, 32}) && tile.get_face_shape() == (std::array<uint32_t, 2>{16, 16}) &&
                 !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
                 "scatter_tile_rows: 32 x 32 tiles of untransposed 16 x 16 faces only");
        TT_FATAL(padded_to_the_next_tile(*operand),
                 "scatter_tile_rows: the padded shape {} is not the logical shape {} rounded up to whole tiles "
                 "(tile_rows_scatter_operand repacks it)", operand->padded_shape(), operand->logical_shape());
    }
    TT_FATAL(t.index.layout() == tt::tt_metal::Layout::ROW_MAJOR, "scatter_tile_rows: the index must be ROW_MAJOR layout");
    TT_FATAL(t.index.dtype() == tt::tt_metal::DataType::UINT32 || t.index.dtype() == tt::tt_metal::DataType::INT32,
             "scatter_tile_rows: the index holds 32-bit rows (got {})", t.index.dtype());
    const auto index = t.index.logical_shape();
    TT_FATAL(index.rank() == 4 && index[0] == 1 && index[1] >= 1 && index[2] >= 1 && index[3] >= 1,
             "scatter_tile_rows: the index must be [1, planes, rows, n] with n >= 1 (got {})", index);
    TT_FATAL(a.planes2 % index[2] == 0 && a.planes3 % index[1] == 0,
             "scatter_tile_rows: {} x {} planes of rows do not repeat the index's {} x {}", a.planes2, a.planes3,
             index[2], index[1]);
    const uint64_t values = written_rows(a, t) * a.width;
    TT_FATAL(a.width >= 1 && values <= t.rows.logical_volume(),
             "scatter_tile_rows: {} rows of {} values exceed the rows' {} values", written_rows(a, t), a.width,
             t.rows.logical_volume());
    TT_FATAL(t.rows.logical_volume() <= UINT32_MAX && t.dst.logical_volume() <= UINT32_MAX,
             "scatter_tile_rows: the kernel addresses at most 2^32 values per operand");
    const tile_rows_scatter_view& v = a.view;
    TT_FATAL(v.rows >= 1 && a.planes2 >= 1 && a.planes3 >= 1, "scatter_tile_rows: an empty destination view or plane count");
    const uint64_t end = (uint64_t) v.offset + (uint64_t) (v.rows - 1) * v.stride1 + (uint64_t) (a.planes2 - 1) * v.stride2 +
                         (uint64_t) (a.planes3 - 1) * v.stride3 + a.width;
    TT_FATAL(end <= t.dst.logical_volume(),
             "scatter_tile_rows: the destination view (offset {}, strides {} {} {}, {} rows of {}) ends at value {}, past "
             "the destination's {}", v.offset, v.stride1, v.stride2, v.stride3, v.rows, a.width, end,
             t.dst.logical_volume());
}

void TileRowsScatterDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

TileRowsScatterDeviceOperation::spec_return_value_t
TileRowsScatterDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*a*/, const tensor_args_t& t) {
    return t.dst.tensor_spec();   // in place: the op output IS the destination
}

TileRowsScatterDeviceOperation::tensor_return_value_t
TileRowsScatterDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*a*/, const tensor_args_t& t) {
    return t.dst;   // write in place; no fresh allocation
}

ttsl::hash::hash_t TileRowsScatterDeviceOperation::compute_program_hash(
    const operation_attributes_t& a, const tensor_args_t& t) {
    // The view, the index page size and the addresses are runtime arguments: every K / V write of one token count
    // shares a program whatever cells it writes.
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<TileRowsScatterDeviceOperation>, a.width, a.planes2, a.planes3,
        t.rows.tensor_spec(), t.index.tensor_spec(), t.dst.tensor_spec());
}

std::tuple<TileRowsScatterDeviceOperation::operation_attributes_t, TileRowsScatterDeviceOperation::tensor_args_t>
TileRowsScatterDeviceOperation::invoke(
    const Tensor& rows, const Tensor& index, const Tensor& dst, uint32_t width, uint32_t planes2, uint32_t planes3,
    const tile_rows_scatter_view& view) {
    return { operation_attributes_t{width, planes2, planes3, view}, tensor_args_t{rows, index, dst} };
}

namespace program {

TileRowsScatterProgramFactory::cached_program_t
TileRowsScatterProgramFactory::create(
    const operation_attributes_t& attrs,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    Program prog = CreateProgram();
    using CB = tt::CBIndex;

    IDevice* device = tensor_args.dst.device();
    auto grid = device->compute_with_storage_grid_size();
    auto [num_cores, core, core_group_1, core_group_2, items_per_core_1, items_per_core_2] =
        split_work_to_cores(grid, static_cast<uint32_t>(written_rows(attrs, tensor_args) * ((attrs.width + row_block - 1) / row_block)));

    // A queued segment's L1 slots (the kernel checks them against its NOC alignments): its source face row read with the
    // DRAM read unit around it, and a staging copy of the face row behind write-alignment slack.
    const uint32_t esize = static_cast<uint32_t>(tensor_args.dst.element_size());
    const uint32_t face_bytes = 16 * esize;
    const uint32_t slot_bytes = std::max(face_bytes, tt::tt_metal::hal::get_dram_alignment());
    const uint32_t stage_bytes = tt::tt_metal::hal::get_l1_alignment() + face_bytes;
    // L1 scratch only: no circular buffer is pushed or popped.
    for (const auto& [cb, bytes] : std::array<std::pair<CB, uint32_t>, 4>{{
             {CB::c_0, batch * slot_bytes}, {CB::c_1, index_chunk * 4}, {CB::c_2, batch * stage_bytes},
             {CB::c_3, batch * record_bytes}}}) {
        CreateCircularBuffer(prog, core, CircularBufferConfig(bytes, {{cb, tt::DataFormat::UInt32}}).set_page_size(cb, bytes));
    }

    std::vector<uint32_t> ct{esize, batch, row_block, index_chunk, slot_bytes, stage_bytes};
    TensorAccessorArgs(*tensor_args.rows.buffer()).append_to(ct);
    TensorAccessorArgs(*tensor_args.index.buffer()).append_to(ct);
    TensorAccessorArgs(*tensor_return_value.buffer()).append_to(ct);
    KernelHandle dm = CreateMetaliumKernel(prog, "tile_rows_scatter_dm", core, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = ct});

    const std::vector<uint32_t> shared = shared_runtime_args(attrs, tensor_args, tensor_return_value);
    const std::vector<CoreCoord> cores = corerange_to_cores(core, num_cores);
    uint32_t done = 0;
    for (uint32_t i = 0; i < num_cores; i++) {
        const CoreCoord cc = cores[i];
        const uint32_t here = core_group_1.contains(cc) ? items_per_core_1 : items_per_core_2;
        std::vector<uint32_t> ra = shared;
        ra.push_back(done);
        ra.push_back(done + here);
        done += here;
        SetRuntimeArgs(prog, dm, cc, ra);
    }

    return {std::move(prog), shared_variables_t{dm, core}};
}

void TileRowsScatterProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const operation_attributes_t& attrs,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    auto& program   = cached_program.program;
    const auto& dm  = cached_program.shared_variables.dm;
    const auto& all = cached_program.shared_variables.all_cores;

    const std::vector<uint32_t> shared = shared_runtime_args(attrs, tensor_args, tensor_return_value);
    for (const auto& range : all.ranges()) {
        for (const auto& core : range) {
            auto& ra = GetRuntimeArgs(program, dm, core);
            std::copy(shared.begin(), shared.end(), ra.data());
        }
    }
}

} // namespace program

} // namespace tile_rows_scatter_device

ttnn::Tensor tile_rows_scatter_operand(const Tensor& t) {
    ttnn::Tensor operand = dram_interleaved(t) ? t : ttnn::to_memory_config(t, ttnn::DRAM_MEMORY_CONFIG);
    if (operand.layout() == tt::tt_metal::Layout::TILE && !padded_to_the_next_tile(operand)) {
        operand = ttnn::to_layout(operand, tt::tt_metal::Layout::ROW_MAJOR);   // untilized to the logical shape
    }
    return ttnn::to_layout(operand, tt::tt_metal::Layout::TILE);
}

ttnn::Tensor scatter_tile_rows(const Tensor& rows, const Tensor& index, Tensor& dst, uint32_t width, uint32_t planes2,
                               uint32_t planes3, const tile_rows_scatter_view& view) {
    auto [attrs, args] = tile_rows_scatter_device::TileRowsScatterDeviceOperation::invoke(
        rows, index, dst, width, planes2, planes3, view);
    return ttnn::device_operation::detail::launch<tile_rows_scatter_device::TileRowsScatterDeviceOperation>(attrs, args);
}

} // namespace ttggml
