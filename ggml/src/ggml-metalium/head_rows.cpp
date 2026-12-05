// SPDX-License-Identifier: MIT

#include "head_rows.hpp"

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

static constexpr uint32_t tile = 32;
// 64-byte reads of the two face halves of up to a tile's rows, plus the alignment slack
static constexpr uint32_t granule_bytes = 2 * tile * 64 + 64;

bool head_rows_operand_ok(const Tensor& src) {
    return src.storage_type() == ttnn::StorageType::DEVICE && src.buffer() != nullptr && src.layout() == Layout::TILE &&
           !src.is_sharded() && src.logical_shape().rank() == 4 &&
           (src.dtype() == DataType::BFLOAT16 || src.dtype() == DataType::FLOAT32) &&
           src.buffer()->page_size() == src.buffer()->aligned_page_size();
}

namespace head_rows_device {

HeadRowsDeviceOperation::program_factory_t HeadRowsDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::HeadRowsProgramFactory{};
}

void HeadRowsDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    TT_FATAL(head_rows_operand_ok(t.src), "head_rows: the source must be an interleaved BFLOAT16 / FLOAT32 TILE device tensor of rank 4");
    const auto in = t.src.logical_shape().to_array_4D();
    TT_FATAL(a.tokens >= 1 && a.tokens < tile && a.heads >= 1, "head_rows: {} tokens of {} heads", a.tokens, a.heads);
    if (a.join == 0) {
        TT_FATAL(in[0] == 1 && in[1] == 1 && in[2] == a.tokens && in[3] % tile == 0 && a.out_tiles >= 1 &&
                 (uint64_t) (a.heads - 1) * a.head_tiles + a.col0 + a.out_tiles <= in[3] / tile,
                 "head_rows: split of {} into {} heads of {} tiles at stride {} from tile {}", t.src.logical_shape(),
                 a.heads, a.out_tiles, a.head_tiles, a.col0);
    } else {
        TT_FATAL(in[0] == 1 && in[1] == a.tokens && in[2] == a.heads && in[3] == a.head_tiles * tile,
                 "head_rows: join of {} as {} tokens of {} heads of {} tiles", t.src.logical_shape(), a.tokens, a.heads,
                 a.head_tiles);
    }
}

void HeadRowsDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

HeadRowsDeviceOperation::spec_return_value_t HeadRowsDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const ttnn::Shape shape = a.join == 0 ? ttnn::Shape({1, a.tokens, a.heads, a.out_tiles * tile})
                                          : ttnn::Shape({1, 1, a.tokens, a.heads * a.head_tiles * tile});
    return TensorSpec(shape, TensorLayout(t.src.dtype(), PageConfig(Layout::TILE), t.src.memory_config()));
}

HeadRowsDeviceOperation::tensor_return_value_t HeadRowsDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.src.device());
}

ttsl::hash::hash_t HeadRowsDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<HeadRowsDeviceOperation>, a.join, a.tokens, a.heads, a.head_tiles, a.col0, a.out_tiles,
        t.src.tensor_spec());
}

namespace program {

HeadRowsProgramFactory::cached_program_t HeadRowsProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& out) {
    Program prog = CreateProgram();
    using CB = tt::CBIndex;

    IDevice* device = t.src.device();
    const uint32_t pages = static_cast<uint32_t>(out.buffer()->num_pages());
    auto [num_cores, cores_used, group_1, group_2, per_core_1, per_core_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), pages);

    const uint32_t page_bytes = static_cast<uint32_t>(t.src.buffer()->page_size());
    const tt::DataFormat format = datatype_to_dataformat_converter(t.src.dtype());
    CreateCircularBuffer(prog, cores_used,
        CircularBufferConfig(page_bytes, {{CB::c_0, format}}).set_page_size(CB::c_0, page_bytes));
    CreateCircularBuffer(prog, cores_used,
        CircularBufferConfig(granule_bytes, {{CB::c_1, format}}).set_page_size(CB::c_1, granule_bytes));

    const uint32_t elem = t.src.dtype() == DataType::FLOAT32 ? 4 : 2;
    std::vector<uint32_t> ct{a.join, elem};
    TensorAccessorArgs(*t.src.buffer()).append_to(ct);
    TensorAccessorArgs(*out.buffer()).append_to(ct);
    KernelHandle dm = CreateMetaliumKernel(prog, "head_rows_dm", cores_used, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = ct});

    const uint32_t row_tiles = a.join == 0 ? t.src.logical_shape()[3] / tile : a.head_tiles;
    const std::vector<CoreCoord> cores = corerange_to_cores(cores_used, num_cores);
    uint32_t done = 0;
    for (const CoreCoord& cc : cores) {
        const uint32_t here = group_1.contains(cc) ? per_core_1 : per_core_2;
        SetRuntimeArgs(prog, dm, cc, std::vector<uint32_t>{
            (uint32_t) t.src.buffer()->address(), (uint32_t) out.buffer()->address(), page_bytes,
            a.tokens, a.heads, row_tiles, a.head_tiles, a.col0, a.out_tiles, done, done + here});
        done += here;
    }
    return {std::move(prog), shared_variables_t{dm, cores_used}};
}

void HeadRowsProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& out) {
    for (const auto& range : cached.shared_variables.all_cores.ranges()) {
        for (const auto& core : range) {
            auto& ra = GetRuntimeArgs(cached.program, cached.shared_variables.dm, core);
            ra[0] = (uint32_t) t.src.buffer()->address();
            ra[1] = (uint32_t) out.buffer()->address();
        }
    }
}

} // namespace program

} // namespace head_rows_device

ttnn::Tensor split_head_rows(const Tensor& src, uint32_t heads, uint32_t head_stride, uint32_t col0, uint32_t width) {
    TT_FATAL(head_stride % tile == 0 && col0 % tile == 0 && width % tile == 0,
             "split_head_rows: stride {}, offset {} and width {} must be tile multiples", head_stride, col0, width);
    const head_rows_device::operation_attributes_t attrs{
        0, src.logical_shape().to_array_4D()[2], heads, head_stride / tile, col0 / tile, width / tile};
    return ttnn::device_operation::detail::launch<head_rows_device::HeadRowsDeviceOperation>(
        attrs, head_rows_device::tensor_args_t{src});
}

ttnn::Tensor join_head_rows(const Tensor& src) {
    const auto in = src.logical_shape().to_array_4D();
    TT_FATAL(in[3] % tile == 0, "join_head_rows: head width {} must be a tile multiple", in[3]);
    const head_rows_device::operation_attributes_t attrs{1, in[1], in[2], in[3] / tile, 0, 0};
    return ttnn::device_operation::detail::launch<head_rows_device::HeadRowsDeviceOperation>(
        attrs, head_rows_device::tensor_args_t{src});
}

} // namespace ttggml
