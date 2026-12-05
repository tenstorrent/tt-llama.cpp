// SPDX-License-Identifier: MIT

#include "slot_gather.hpp"

#include <vector>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace {

bool is_column(const ttnn::Shape & s) { return s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[3] == 1; }
bool is_row(const ttnn::Shape & s) { return s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] == 1; }

} // namespace

const char * slot_gather_refusal(const Tensor& table, const Tensor& index, uint32_t k) {
    if (table.storage_type() != ttnn::StorageType::DEVICE || index.storage_type() != ttnn::StorageType::DEVICE ||
        table.buffer() == nullptr || index.buffer() == nullptr) {
        return "an operand is not on the device";
    }
    if (table.is_sharded() || index.is_sharded()) {
        return "a sharded operand";
    }
    if (table.layout() != Layout::TILE || (table.dtype() != DataType::BFLOAT16 && table.dtype() != DataType::FLOAT32)) {
        return "the table is not a BFLOAT16 or FLOAT32 TILE tensor";
    }
    const ttnn::Shape ts = table.logical_shape();
    if (!is_column(ts) && !is_row(ts)) {
        return "the table is not a vector";
    }
    const uint32_t entries = is_column(ts) ? ts[2] : ts[3];
    if (entries == 0 || (entries + 31) / 32 > slot_gather_max_pages || table.buffer()->num_pages() != (entries + 31) / 32) {
        return "the table is past the program's L1 bound";
    }
    if (index.dtype() != DataType::UINT32 && index.dtype() != DataType::INT32) {
        return "the index is not 32-bit";
    }
    const ttnn::Shape is = index.logical_shape();
    if (k == 0 || k > slot_gather_max_picks || is.rank() < 1 || is[-1] != k || is.volume() != k) {
        return "the index is not one row of k <= 32 picks";
    }
    return nullptr;
}

namespace slot_gather_device {

SlotGatherDeviceOperation::program_factory_t SlotGatherDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::SlotGatherProgramFactory{};
}

void SlotGatherDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * reason = slot_gather_refusal(t.table, t.index, a.k);
    TT_FATAL(reason == nullptr, "gather_slots: {}", reason != nullptr ? reason : "");
}

void SlotGatherDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

SlotGatherDeviceOperation::spec_return_value_t SlotGatherDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return TensorSpec(ttnn::Shape({1, 1, a.k, 1}),
                      TensorLayout(t.table.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

SlotGatherDeviceOperation::tensor_return_value_t SlotGatherDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.table.device());
}

ttsl::hash::hash_t SlotGatherDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<SlotGatherDeviceOperation>, a.k, a.entries,
                                                      a.column, t.table.tensor_spec(), t.index.tensor_spec());
}

namespace program {

SlotGatherProgramFactory::cached_program_t SlotGatherProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& out) {
    Program prog = CreateProgram();
    using CB = tt::CBIndex;
    const CoreCoord core{0, 0};
    const uint32_t tile_bytes = static_cast<uint32_t>(t.table.buffer()->aligned_page_size());
    const uint32_t pages = static_cast<uint32_t>(t.table.buffer()->num_pages());
    const uint32_t index_bytes = static_cast<uint32_t>(t.index.buffer()->aligned_page_size());
    const uint32_t index_l1 = (index_bytes + 31) / 32 * 32;
    const tt::DataFormat format = datatype_to_dataformat_converter(t.table.dtype());
    CreateCircularBuffer(prog, core, CircularBufferConfig(pages * tile_bytes, {{CB::c_0, format}}).set_page_size(CB::c_0, tile_bytes));
    CreateCircularBuffer(prog, core, CircularBufferConfig(index_l1, {{CB::c_1, tt::DataFormat::UInt32}}).set_page_size(CB::c_1, index_l1));
    CreateCircularBuffer(prog, core, CircularBufferConfig(tile_bytes, {{CB::c_2, format}}).set_page_size(CB::c_2, tile_bytes));

    const uint32_t esize = t.table.dtype() == DataType::FLOAT32 ? 4u : 2u;
    std::vector<uint32_t> ct{esize, a.column ? 1u : 0u, t.index.layout() == Layout::TILE ? 1u : 0u, index_bytes, pages, tile_bytes};
    TensorAccessorArgs(*t.table.buffer()).append_to(ct);
    TensorAccessorArgs(*t.index.buffer()).append_to(ct);
    TensorAccessorArgs(*out.buffer()).append_to(ct);
    KernelHandle dm = CreateMetaliumKernel(prog, "slot_gather_dm", core, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = ct});
    SetRuntimeArgs(prog, dm, core, std::vector<uint32_t>{
        (uint32_t) t.table.buffer()->address(), (uint32_t) t.index.buffer()->address(), (uint32_t) out.buffer()->address(),
        a.k, a.entries});
    return {std::move(prog), shared_variables_t{dm, core}};
}

void SlotGatherProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& out) {
    auto& ra = GetRuntimeArgs(cached.program, cached.shared_variables.dm, cached.shared_variables.core);
    ra[0] = (uint32_t) t.table.buffer()->address();
    ra[1] = (uint32_t) t.index.buffer()->address();
    ra[2] = (uint32_t) out.buffer()->address();
}

} // namespace program

} // namespace slot_gather_device

ttnn::Tensor gather_slots(const Tensor& table, const Tensor& index, uint32_t k) {
    const ttnn::Shape ts = table.logical_shape();
    const bool column = is_column(ts);
    const slot_gather_device::operation_attributes_t attrs{k, column ? ts[2] : ts[3], column};
    return ttnn::device_operation::detail::launch<slot_gather_device::SlotGatherDeviceOperation>(
        attrs, slot_gather_device::tensor_args_t{table, index});
}

} // namespace ttggml
