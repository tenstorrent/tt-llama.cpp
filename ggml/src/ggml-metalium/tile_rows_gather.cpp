// SPDX-License-Identifier: MIT

#include "tile_rows_gather.hpp"

#include <algorithm>
#include <vector>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace tile_rows_gather_device {

// Pages relayed through L1 per batch (32 KB at the FLOAT32 tile), as copy_tile_pages.
static constexpr uint32_t relay_pages = 8;

TileRowsGatherDeviceOperation::program_factory_t
TileRowsGatherDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*t*/) {
    return program::TileRowsGatherProgramFactory{};
}

void TileRowsGatherDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& a, const tensor_args_t& t) {
    TT_FATAL(t.src.storage_type() == ttnn::StorageType::DEVICE, "gather_tile_rows: src must be on device");
    TT_FATAL(t.index.storage_type() == ttnn::StorageType::DEVICE, "gather_tile_rows: index must be on device");
    TT_FATAL(t.src.layout() == tt::tt_metal::Layout::TILE, "gather_tile_rows: src must be TILE layout");
    TT_FATAL(t.index.layout() == tt::tt_metal::Layout::ROW_MAJOR, "gather_tile_rows: index must be ROW_MAJOR layout");
    TT_FATAL(!t.src.is_sharded() && !t.index.is_sharded(), "gather_tile_rows: interleaved operands only");
    TT_FATAL(t.src.buffer() != nullptr && t.index.buffer() != nullptr, "gather_tile_rows: operands need device buffers");
    TT_FATAL(t.index.dtype() == tt::tt_metal::DataType::UINT32 || t.index.dtype() == tt::tt_metal::DataType::INT32,
             "gather_tile_rows: the index holds 32-bit rows (got {})", t.index.dtype());
    TT_FATAL(t.index.buffer()->num_pages() == 1 && t.index.buffer()->aligned_page_size() == a.index_bytes,
             "gather_tile_rows: the index must be one ROW_MAJOR page (got {} pages of {} bytes, expected {})",
             t.index.buffer()->num_pages(), t.index.buffer()->aligned_page_size(), a.index_bytes);
    TT_FATAL((uint64_t) a.index_first + a.rows <= t.index.logical_shape().volume(),
             "gather_tile_rows: index elements [{}, {}) exceed the index's {} elements",
             a.index_first, (uint64_t) a.index_first + a.rows, t.index.logical_shape().volume());
    TT_FATAL(a.rows >= 1 && a.pages_per_row >= 1, "gather_tile_rows: nothing to gather");
    TT_FATAL(t.src.buffer()->page_size() == a.page_bytes && t.src.buffer()->page_size() == t.src.buffer()->aligned_page_size(),
             "gather_tile_rows: the source page size {} must be its aligned page size {} and match the program's {}",
             t.src.buffer()->page_size(), t.src.buffer()->aligned_page_size(), a.page_bytes);
    const auto shape = t.src.logical_shape();
    TT_FATAL(shape.rank() == 4 && shape[0] == 1 && shape[1] >= 1 &&
             t.src.buffer()->num_pages() == (uint64_t) shape[1] * a.pages_per_row,
             "gather_tile_rows: the source {} is not {} rows of {} tile pages", shape, shape[1], a.pages_per_row);
}

void TileRowsGatherDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

TileRowsGatherDeviceOperation::spec_return_value_t
TileRowsGatherDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const auto shape = t.src.logical_shape();
    return TensorSpec(
        ttnn::Shape({1, a.rows, shape[2], shape[3]}),
        tt::tt_metal::TensorLayout(t.src.dtype(), tt::tt_metal::PageConfig(t.src.layout()), t.src.memory_config()));
}

TileRowsGatherDeviceOperation::tensor_return_value_t
TileRowsGatherDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.src.device());
}

ttsl::hash::hash_t TileRowsGatherDeviceOperation::compute_program_hash(
    const operation_attributes_t& a, const tensor_args_t& t) {
    // index_first and the addresses are runtime arguments: build_rs's main and extra gathers of one store share a
    // program per row count.
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<TileRowsGatherDeviceOperation>, a.rows, a.pages_per_row, a.page_bytes, a.index_bytes,
        t.src.tensor_spec(), t.index.tensor_spec());
}

std::tuple<TileRowsGatherDeviceOperation::operation_attributes_t, TileRowsGatherDeviceOperation::tensor_args_t>
TileRowsGatherDeviceOperation::invoke(
    const Tensor& src, const Tensor& index, uint32_t index_first, uint32_t rows) {
    // The page sizes are read from the buffers here, before validate runs: a host operand has none.
    TT_FATAL(src.storage_type() == ttnn::StorageType::DEVICE && src.buffer() != nullptr,
             "gather_tile_rows: src must be on device");
    TT_FATAL(index.storage_type() == ttnn::StorageType::DEVICE && index.buffer() != nullptr,
             "gather_tile_rows: index must be on device");
    const uint32_t src_rows = src.logical_shape().rank() == 4 ? src.logical_shape()[1] : 0;
    const uint32_t pages_per_row = src_rows == 0 ? 0 : static_cast<uint32_t>(src.buffer()->num_pages() / src_rows);
    return { operation_attributes_t{rows, pages_per_row, static_cast<uint32_t>(src.buffer()->page_size()), index_first,
                                    static_cast<uint32_t>(index.buffer()->aligned_page_size())},
             tensor_args_t{src, index} };
}

namespace program {

TileRowsGatherProgramFactory::cached_program_t
TileRowsGatherProgramFactory::create(
    const operation_attributes_t& attrs,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    Program prog = CreateProgram();
    using CB = tt::CBIndex;

    IDevice* device = tensor_args.src.device();
    auto grid = device->compute_with_storage_grid_size();
    // One unit of work = one destination page.
    const uint32_t pages = attrs.rows * attrs.pages_per_row;
    auto [num_cores, core, core_group_1, core_group_2, pages_per_core_1, pages_per_core_2] =
        split_work_to_cores(grid, pages);

    const uint32_t batch = std::min(relay_pages, pages);
    const tt::DataFormat format = tt::tt_metal::datatype_to_dataformat_converter(tensor_args.src.dtype());
    {
        CircularBufferConfig relay = CircularBufferConfig(batch * attrs.page_bytes, {{CB::c_0, format}})
            .set_page_size(CB::c_0, attrs.page_bytes);
        CreateCircularBuffer(prog, core, relay);
        // The index page, whole: a circular buffer page is a multiple of 32 bytes.
        const uint32_t index_l1 = (attrs.index_bytes + 31) / 32 * 32;
        CircularBufferConfig index = CircularBufferConfig(index_l1, {{CB::c_1, tt::DataFormat::UInt32}})
            .set_page_size(CB::c_1, index_l1);
        CreateCircularBuffer(prog, core, index);
    }

    std::vector<uint32_t> ct{batch, attrs.pages_per_row, attrs.index_bytes};
    TensorAccessorArgs(*tensor_args.src.buffer()).append_to(ct);
    TensorAccessorArgs(*tensor_args.index.buffer()).append_to(ct);
    TensorAccessorArgs(*tensor_return_value.buffer()).append_to(ct);
    KernelHandle dm = CreateMetaliumKernel(prog, "tile_rows_gather_dm", core, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = ct});

    const uint32_t src_rows = tensor_args.src.logical_shape()[1];
    const std::vector<CoreCoord> cores = corerange_to_cores(core, num_cores);
    uint32_t done = 0;
    for (uint32_t i = 0; i < num_cores; i++) {
        const CoreCoord cc = cores[i];
        const uint32_t here = core_group_1.contains(cc) ? pages_per_core_1 : pages_per_core_2;
        const uint32_t first = done, last = done + here;
        done += here;
        SetRuntimeArgs(prog, dm, cc, std::vector<uint32_t>{
            (uint32_t) tensor_args.src.buffer()->address(),
            (uint32_t) tensor_args.index.buffer()->address(),
            (uint32_t) tensor_return_value.buffer()->address(),
            attrs.page_bytes, attrs.index_first, src_rows, first, last});
    }

    return {std::move(prog), shared_variables_t{dm, core}};
}

void TileRowsGatherProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const operation_attributes_t& attrs,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    auto& program   = cached_program.program;
    const auto& dm  = cached_program.shared_variables.dm;
    const auto& all = cached_program.shared_variables.all_cores;

    for (const auto& range : all.ranges()) {
        for (const auto& core : range) {
            auto& ra = GetRuntimeArgs(program, dm, core);
            ra[0] = (uint32_t) tensor_args.src.buffer()->address();
            ra[1] = (uint32_t) tensor_args.index.buffer()->address();
            ra[2] = (uint32_t) tensor_return_value.buffer()->address();
            ra[4] = attrs.index_first;
            ra[5] = tensor_args.src.logical_shape()[1];
        }
    }
}

} // namespace program

} // namespace tile_rows_gather_device

ttnn::Tensor gather_tile_rows(const Tensor& src, const Tensor& index, uint32_t index_first, uint32_t rows) {
    auto [attrs, args] = tile_rows_gather_device::TileRowsGatherDeviceOperation::invoke(src, index, index_first, rows);
    return ttnn::device_operation::detail::launch<tile_rows_gather_device::TileRowsGatherDeviceOperation>(attrs, args);
}

} // namespace ttggml
