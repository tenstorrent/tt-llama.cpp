// SPDX-License-Identifier: MIT

#include "tile_pages_copy.hpp"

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
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace tile_pages_copy_device {

// Pages relayed through L1 per batch: the scratch circular buffer holds this many pages (32 KB at the FLOAT32 tile).
static constexpr uint32_t relay_pages = 8;

TilePagesCopyDeviceOperation::program_factory_t
TilePagesCopyDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*t*/) {
    return program::TilePagesCopyProgramFactory{};
}

void TilePagesCopyDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& a, const tensor_args_t& t) {
    TT_FATAL(t.src.storage_type() == ttnn::StorageType::DEVICE, "copy_tile_pages: src must be on device");
    TT_FATAL(t.dst.storage_type() == ttnn::StorageType::DEVICE, "copy_tile_pages: dst must be on device");
    TT_FATAL(t.src.layout() == tt::tt_metal::Layout::TILE, "copy_tile_pages: src must be TILE layout");
    TT_FATAL(t.dst.layout() == tt::tt_metal::Layout::TILE, "copy_tile_pages: dst must be TILE layout");
    const bool transposed = a.grid_rows != 0;
    const bool gather = a.inner_runs != 0;
    TT_FATAL((!t.src.is_sharded() && !t.dst.is_sharded()) ||
             (transposed && (!t.src.is_sharded() || t.src.buffer()->buffer_type() == BufferType::DRAM) &&
              (!t.dst.is_sharded() || t.dst.buffer()->buffer_type() == BufferType::DRAM)),
             "copy_tile_pages: interleaved operands only (a transposed copy also takes DRAM-sharded ones)");
    TT_FATAL(!(transposed && gather), "copy_tile_pages: a copy is transposed or gathered, not both");
    if (gather) {
        TT_FATAL(!t.src.is_sharded() && !t.dst.is_sharded() && a.block_pages >= 1 && a.pages % (a.inner_runs * a.block_pages) == 0,
                 "copy_tile_pages: a gather takes interleaved operands and whole runs ({} pages, {} runs of {} per step)",
                 a.pages, a.inner_runs, a.block_pages);
        const uint64_t outer = a.pages / (a.inner_runs * a.block_pages);
        const uint64_t last = a.src_page + (outer - 1) * a.outer_stride + (uint64_t) (a.inner_runs - 1) * a.inner_stride + a.block_pages;
        TT_FATAL(last <= t.src.buffer()->num_pages(), "copy_tile_pages: a gather reads to page {} of the source's {}",
                 last, t.src.buffer()->num_pages());
    } else if (transposed) {
        // A [rows, cols] grid of single-page runs is the plain tile transpose's page map, so block_pages alone does not
        // tell the two apart; copy_tile_pages_transposed checks its [1, 1, R, C] to [1, 1, C, R] shapes itself.
        TT_FATAL(a.block_pages >= 1 && a.pages == a.grid_rows * a.grid_cols * a.block_pages && a.src_page == 0 &&
                 a.dst_page == 0 && t.src.buffer()->num_pages() == a.pages && t.dst.buffer()->num_pages() == a.pages,
                 "copy_tile_pages: a block transpose moves a [{}, {}] grid of {}-page runs whole (got {} and {} pages)",
                 a.grid_rows, a.grid_cols, a.block_pages, t.src.buffer()->num_pages(), t.dst.buffer()->num_pages());
    }
    TT_FATAL(t.src.dtype() == t.dst.dtype(), "copy_tile_pages: src and dst must have one dtype (got {} and {})",
             t.src.dtype(), t.dst.dtype());
    TT_FATAL(t.src.buffer() != nullptr && t.dst.buffer() != nullptr, "copy_tile_pages: operands need device buffers");
    TT_FATAL(t.src.buffer()->page_size() == a.page_bytes && t.dst.buffer()->page_size() == a.page_bytes,
             "copy_tile_pages: page size {} does not match the operands ({} and {})",
             a.page_bytes, t.src.buffer()->page_size(), t.dst.buffer()->page_size());
    TT_FATAL(t.src.buffer()->page_size() == t.src.buffer()->aligned_page_size() &&
             t.dst.buffer()->page_size() == t.dst.buffer()->aligned_page_size(),
             "copy_tile_pages: the page size must be the aligned page size (the kernel hands the accessor one figure "
             "and steps its relay by it): {} vs {} (src), {} vs {} (dst)",
             t.src.buffer()->page_size(), t.src.buffer()->aligned_page_size(),
             t.dst.buffer()->page_size(), t.dst.buffer()->aligned_page_size());
    TT_FATAL(a.pages >= 1, "copy_tile_pages: nothing to copy");
    TT_FATAL(gather || (uint64_t) a.src_page + a.pages <= t.src.buffer()->num_pages(),
             "copy_tile_pages: source pages [{}, {}) exceed the source's {} pages",
             a.src_page, (uint64_t) a.src_page + a.pages, t.src.buffer()->num_pages());
    TT_FATAL((uint64_t) a.dst_page + a.pages <= t.dst.buffer()->num_pages(),
             "copy_tile_pages: destination pages [{}, {}) exceed the destination's {} pages",
             a.dst_page, (uint64_t) a.dst_page + a.pages, t.dst.buffer()->num_pages());
    // One buffer as both operands is admitted over disjoint ranges only: the relay writes a batch of pages before it
    // reads the next, so an overlap would read pages this copy has already written.
    const bool one_buffer = t.src.device() == t.dst.device() && t.src.buffer()->address() == t.dst.buffer()->address();
    TT_FATAL(!(one_buffer && gather), "copy_tile_pages: a gather takes two buffers");
    TT_FATAL(!one_buffer || (uint64_t) a.src_page + a.pages <= a.dst_page ||
             (uint64_t) a.dst_page + a.pages <= a.src_page,
             "copy_tile_pages: source pages [{}, {}) and destination pages [{}, {}) overlap in one buffer",
             a.src_page, (uint64_t) a.src_page + a.pages, a.dst_page, (uint64_t) a.dst_page + a.pages);
}

void TilePagesCopyDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

TilePagesCopyDeviceOperation::spec_return_value_t
TilePagesCopyDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*a*/, const tensor_args_t& t) {
    return t.dst.tensor_spec();   // in place: the op output IS the destination
}

TilePagesCopyDeviceOperation::tensor_return_value_t
TilePagesCopyDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*a*/, const tensor_args_t& t) {
    return t.dst;   // write in place; no fresh allocation
}

ttsl::hash::hash_t TilePagesCopyDeviceOperation::compute_program_hash(
    const operation_attributes_t& a, const tensor_args_t& t) {
    // Not the page offsets: they are runtime arguments (override_runtime_arguments), so the experts of one stack share
    // one program. The specs carry the dtype, layout and memory config the accessor arguments are built from.
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<TilePagesCopyDeviceOperation>, a.pages, a.page_bytes, a.grid_rows, a.grid_cols,
        a.block_pages, a.inner_runs, a.outer_stride, a.inner_stride, t.src.tensor_spec(), t.dst.tensor_spec());
}

std::tuple<TilePagesCopyDeviceOperation::operation_attributes_t, TilePagesCopyDeviceOperation::tensor_args_t>
TilePagesCopyDeviceOperation::invoke(
    const Tensor& src, uint32_t src_page, const Tensor& dst, uint32_t dst_page, uint32_t pages,
    uint32_t grid_rows, uint32_t grid_cols, uint32_t block_pages, uint32_t inner_runs, uint32_t outer_stride,
    uint32_t inner_stride) {
    // The page size is read from the source's buffer here, before validate runs: a host operand has none.
    TT_FATAL(src.storage_type() == ttnn::StorageType::DEVICE && src.buffer() != nullptr,
             "copy_tile_pages: src must be on device");
    return { operation_attributes_t{src_page, dst_page, pages, static_cast<uint32_t>(src.buffer()->page_size()),
                                    grid_rows, grid_cols, block_pages, inner_runs, outer_stride, inner_stride},
             tensor_args_t{src, dst} };
}

namespace program {

TilePagesCopyProgramFactory::cached_program_t
TilePagesCopyProgramFactory::create(
    const operation_attributes_t& attrs,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    Program prog = CreateProgram();
    using CB = tt::CBIndex;

    IDevice* device = tensor_args.src.device();
    auto grid = device->compute_with_storage_grid_size();
    // One unit of work = one page.
    auto [num_cores, core, core_group_1, core_group_2, pages_per_core_1, pages_per_core_2] =
        split_work_to_cores(grid, attrs.pages);

    const uint32_t batch = std::min(relay_pages, attrs.pages);
    const tt::DataFormat format = tt::tt_metal::datatype_to_dataformat_converter(tensor_args.src.dtype());
    {
        CircularBufferConfig c = CircularBufferConfig(batch * attrs.page_bytes, {{CB::c_0, format}})
            .set_page_size(CB::c_0, attrs.page_bytes);
        CreateCircularBuffer(prog, core, c);
    }

    std::vector<uint32_t> ct{batch};
    TensorAccessorArgs(*tensor_args.src.buffer()).append_to(ct);
    TensorAccessorArgs(*tensor_return_value.buffer()).append_to(ct);   // dst (output)
    // NOC_1: a streaming SDPA prefill's reader (RISCV_1 on NOC_0) can return with NOC_0 writes not yet acknowledged, and a
    // NOC_0 write barrier on the same core right after it (this copy is the attention's head join) would never return.
    KernelHandle dm = CreateMetaliumKernel(prog, "tile_pages_copy_dm", core, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1, .compile_args = ct});

    const std::vector<CoreCoord> cores = corerange_to_cores(core, num_cores);
    uint32_t done = 0;
    for (uint32_t i = 0; i < num_cores; i++) {
        const CoreCoord cc = cores[i];
        const uint32_t here = core_group_1.contains(cc) ? pages_per_core_1 : pages_per_core_2;
        const uint32_t first = done, last = done + here;
        done += here;
        SetRuntimeArgs(prog, dm, cc, std::vector<uint32_t>{
            (uint32_t) tensor_args.src.buffer()->address(),
            (uint32_t) tensor_return_value.buffer()->address(),
            attrs.page_bytes, attrs.src_page, attrs.dst_page, first, last, attrs.grid_rows, attrs.grid_cols,
            attrs.block_pages, attrs.inner_runs, attrs.outer_stride, attrs.inner_stride});
    }

    return {std::move(prog), shared_variables_t{dm, core}};
}

void TilePagesCopyProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const operation_attributes_t& attrs,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    auto& program   = cached_program.program;
    const auto& dm  = cached_program.shared_variables.dm;
    const auto& all = cached_program.shared_variables.all_cores;

    auto* src_buf = tensor_args.src.buffer();
    auto* dst_buf = tensor_return_value.buffer();
    for (const auto& range : all.ranges()) {
        for (const auto& core : range) {
            auto& ra = GetRuntimeArgs(program, dm, core);
            ra[0] = (uint32_t) src_buf->address();
            ra[1] = (uint32_t) dst_buf->address();
            ra[3] = attrs.src_page;
            ra[4] = attrs.dst_page;
        }
    }
}

} // namespace program

} // namespace tile_pages_copy_device

ttnn::Tensor copy_tile_pages(const Tensor& src, uint32_t src_page, Tensor& dst, uint32_t dst_page, uint32_t pages) {
    auto [attrs, args] =
        tile_pages_copy_device::TilePagesCopyDeviceOperation::invoke(src, src_page, dst, dst_page, pages);
    return ttnn::device_operation::detail::launch<tile_pages_copy_device::TilePagesCopyDeviceOperation>(attrs, args);
}

ttnn::Tensor copy_tile_pages_transposed(const Tensor& src, Tensor& dst) {
    const auto shape = src.padded_shape().to_array_4D();
    const uint32_t rows = shape[2] / tt::constants::TILE_HEIGHT, cols = shape[3] / tt::constants::TILE_WIDTH;
    const auto d = dst.padded_shape().to_array_4D();
    TT_FATAL(shape[0] == 1 && shape[1] == 1 && d[0] == 1 && d[1] == 1 && shape[2] == d[3] && shape[3] == d[2],
             "copy_tile_pages: a transposed copy takes [1, 1, R, C] to [1, 1, C, R] whole (got {} and {})",
             src.padded_shape(), dst.padded_shape());
    auto [attrs, args] =
        tile_pages_copy_device::TilePagesCopyDeviceOperation::invoke(src, 0, dst, 0, rows * cols, rows, cols);
    return ttnn::device_operation::detail::launch<tile_pages_copy_device::TilePagesCopyDeviceOperation>(attrs, args);
}

ttnn::Tensor copy_tile_blocks_transposed(const Tensor& src, Tensor& dst, uint32_t rows, uint32_t cols, uint32_t block) {
    auto [attrs, args] =
        tile_pages_copy_device::TilePagesCopyDeviceOperation::invoke(src, 0, dst, 0, rows * cols * block, rows, cols, block);
    return ttnn::device_operation::detail::launch<tile_pages_copy_device::TilePagesCopyDeviceOperation>(attrs, args);
}

ttnn::Tensor copy_tile_runs_gathered(const Tensor& src, Tensor& dst, uint32_t first, uint32_t outer, uint32_t inner,
                                     uint32_t outer_stride, uint32_t inner_stride, uint32_t block) {
    auto [attrs, args] = tile_pages_copy_device::TilePagesCopyDeviceOperation::invoke(
        src, first, dst, 0, outer * inner * block, 0, 0, block, inner, outer_stride, inner_stride);
    return ttnn::device_operation::detail::launch<tile_pages_copy_device::TilePagesCopyDeviceOperation>(attrs, args);
}

} // namespace ttggml
