// SPDX-License-Identifier: MIT

#include "gdn_prefill_glue.hpp"

#include <vector>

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

namespace conv_state_rows_device {

namespace {
void check(const Tensor& t, const char* name, DataType dtype) {
    TT_FATAL(t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
                 t.layout() == Layout::TILE && t.dtype() == dtype && t.logical_shape().rank() == 4,
             "conv_state_rows: {} must be a rank-4 {} TILE tensor, DRAM interleaved (got {} {} {})", name, dtype,
             t.logical_shape(), t.dtype(), t.layout());
    const Tile tile = t.tensor_spec().tile();
    TT_FATAL(tile.get_height() == 32 && tile.get_width() == 32, "conv_state_rows: {} must be in 32 x 32 tiles", name);
}
// [1, B, rows, C] of the tile side: x (tokens_to_fold) or the history (fold_to_history)
const Tensor& tiles_of(const operation_attributes_t& a, const tensor_args_t& t) {
    return a.mode == conv_state_rows_mode::fold_to_history ? t.dst : t.src;
}
const Tensor& fold_of(const operation_attributes_t& a, const tensor_args_t& t) {
    return a.mode == conv_state_rows_mode::fold_to_history ? t.src : t.dst;
}
}  // namespace

ConvStateRowsDeviceOperation::program_factory_t ConvStateRowsDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return ConvStateRowsProgramFactory{};
}

void ConvStateRowsDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const Tensor& tiles = tiles_of(a, t);
    const Tensor& fold = fold_of(a, t);
    check(tiles, "the token or history tiles", DataType::BFLOAT16);
    check(fold, "the fold", DataType::FLOAT32);
    const auto s = tiles.logical_shape();
    TT_FATAL(a.k >= 1 && a.k < 32 && s[0] == 1 && s[1] == a.sequences && s[3] % 32 == 0,
             "conv_state_rows: tiles [1, {}, rows, C] with C a multiple of 32 and 1 <= k < 32 (got {}, k {})", a.sequences, s, a.k);
    TT_FATAL(a.mode == conv_state_rows_mode::fold_to_history ? s[2] == a.k : s[2] == a.tokens && a.tokens >= a.k,
             "conv_state_rows: the tiles' rows ({}) are not the history's {} or the tokens' {}", s[2], a.k, a.tokens);
    const auto f = fold.padded_shape();
    TT_FATAL(f[-1] == 32, "conv_state_rows: the fold must be rows of 32 (got {})", f);
    const uint64_t rows = fold.physical_volume() / 32;
    TT_FATAL((uint64_t) a.base_row + (uint64_t) a.sequences * a.k * (s[3] / 32) <= rows,
             "conv_state_rows: fold rows [{}, +{}) exceed its {} rows", a.base_row, a.sequences * a.k * (s[3] / 32), rows);
}

void ConvStateRowsDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

ConvStateRowsDeviceOperation::spec_return_value_t ConvStateRowsDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.dst.tensor_spec();
}

ConvStateRowsDeviceOperation::tensor_return_value_t ConvStateRowsDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.dst;
}

ttsl::hash::hash_t ConvStateRowsDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<ConvStateRowsDeviceOperation>,
        static_cast<uint32_t>(a.mode), a.k, a.sequences, t.src.tensor_spec(), t.dst.tensor_spec());
}

ConvStateRowsProgramFactory::cached_program_t ConvStateRowsProgramFactory::create(const operation_attributes_t& a,
                                                                                const tensor_args_t& t,
                                                                                tensor_return_value_t& output) {
    Program program = CreateProgram();
    IDevice* device = t.src.device();
    const Tensor& tiles = tiles_of(a, t);
    const uint32_t ct = tiles.padded_shape()[3] / 32, tt = tiles.padded_shape()[2] / 32;
    auto [num_cores, all_cores, group_1, group_2, units_1, units_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), a.sequences * ct);
    CreateCircularBuffer(program, all_cores, CircularBufferConfig(3 * 4096, {{tt::CBIndex::c_0, tt::DataFormat::Float32}})
                                                 .set_page_size(tt::CBIndex::c_0, 4096));
    std::vector<uint32_t> accessors;
    TensorAccessorArgs(*t.src.buffer()).append_to(accessors);
    TensorAccessorArgs(*output.buffer()).append_to(accessors);
    KernelHandle kernel = CreateMetaliumKernel(program, "conv_state_rows_dm", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = accessors,
        .named_compile_args = {{"mode", static_cast<uint32_t>(a.mode)}, {"k", a.k}, {"ct", ct}}});
    std::vector<CoreCoord> cores = corerange_to_cores(all_cores, num_cores);
    uint32_t first = 0;
    for (const CoreCoord& core : cores) {
        const uint32_t last = first + (group_1.contains(core) ? units_1 : units_2);
        SetRuntimeArgs(program, kernel, core, std::vector<uint32_t>{static_cast<uint32_t>(t.src.buffer()->address()),
            static_cast<uint32_t>(output.buffer()->address()), a.base_row, first, last, tt, a.tokens});
        first = last;
    }
    return {std::move(program), shared_variables_t{kernel, std::move(cores)}};
}

void ConvStateRowsProgramFactory::override_runtime_arguments(cached_program_t& cached_program, const operation_attributes_t& a,
                                                             const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreCoord& core : vars.cores) {
        auto& args = GetRuntimeArgs(program, vars.kernel, core);
        args[0] = static_cast<uint32_t>(t.src.buffer()->address());
        args[1] = static_cast<uint32_t>(output.buffer()->address());
        args[2] = a.base_row;
        args[6] = a.tokens;
    }
}

}  // namespace conv_state_rows_device

Tensor conv_history_from_fold(const Tensor& fold, uint32_t base_row, uint32_t sequences, uint32_t k, uint32_t channels) {
    const Tensor out = create_device_tensor(
        TensorSpec(ttnn::Shape({1, sequences, k, channels}),
                   TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        fold.device());
    ttnn::device_operation::detail::launch<conv_state_rows_device::ConvStateRowsDeviceOperation>(
        {conv_state_rows_mode::fold_to_history, k, sequences, base_row, 0}, conv_state_rows_device::tensor_args_t{fold, out});
    return out;
}

void conv_tokens_to_fold(const Tensor& x, uint32_t k, const Tensor& fold, uint32_t base_row) {
    const auto s = x.logical_shape();
    ttnn::device_operation::detail::launch<conv_state_rows_device::ConvStateRowsDeviceOperation>(
        {conv_state_rows_mode::tokens_to_fold, k, s[1], base_row, s[2]}, conv_state_rows_device::tensor_args_t{x, fold});
}

}  // namespace ttggml
