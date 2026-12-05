// SPDX-License-Identifier: MIT

// The kv_window path (kv_window.hpp): the decode attention's K and V windows in one page-copy program, in place of a slice
// program each.

#include "kv_window.hpp"

#include <algorithm>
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

namespace {

constexpr uint32_t tile_side = tt::constants::TILE_HEIGHT;
constexpr uint32_t pages_per_core = 8;

bool cache_tiles(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && t.tensor_spec().tile().get_height() == tile_side &&
        t.tensor_spec().tile().get_width() == tile_side && t.logical_shape().rank() == 4 &&
        t.logical_shape() == t.padded_shape();
}

} // namespace

const char * kv_window_operand_refusal(const Tensor& k, const Tensor& v, uint32_t stream, uint32_t rows) {
    if (!cache_tiles(k) || !cache_tiles(v)) {
        return "the caches must be whole rank-4 32 x 32 tiles, DRAM interleaved";
    }
    const auto ks = k.logical_shape(), vs = v.logical_shape();
    if (rows == 0 || rows % tile_side != 0 || stream >= ks[0] || stream >= vs[0] || rows > ks[2] || rows > vs[2] ||
        ks[1] != vs[1]) {
        return "the window must be whole tile rows of one stream inside both caches of one head count";
    }
    return nullptr;
}

namespace kv_window_device {

KvWindowDeviceOperation::program_factory_t KvWindowDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::KvWindowProgramFactory{};
}

void KvWindowDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = kv_window_operand_refusal(t.k, t.v, a.stream, a.rows);
    TT_FATAL(refusal == nullptr, "kv_window: {}", refusal ? refusal : "");
}

void KvWindowDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

KvWindowDeviceOperation::spec_return_value_t KvWindowDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    spec_return_value_t specs;
    for (const Tensor* c : {&t.k, &t.v}) {
        const auto s = c->logical_shape();
        specs.push_back(TensorSpec(ttnn::Shape({1, s[1], a.rows, s[3]}),
                                   TensorLayout(c->dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)));
    }
    return specs;
}

KvWindowDeviceOperation::tensor_return_value_t KvWindowDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    tensor_return_value_t out;
    for (const TensorSpec& spec : compute_output_specs(a, t)) {
        out.push_back(create_device_tensor(spec, t.k.device()));
    }
    return out;
}

ttsl::hash::hash_t KvWindowDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<KvWindowDeviceOperation>, a.stream, a.rows,
                                                      t.k.tensor_spec(), t.v.tensor_spec());
}

namespace program {

KvWindowProgramFactory::cached_program_t KvWindowProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    const auto ks = t.k.logical_shape(), vs = t.v.logical_shape();
    const uint32_t heads = ks[1], rows_t = a.rows / tile_side;
    const uint32_t k_cols = ks[3] / tile_side, v_cols = vs[3] / tile_side;
    const uint32_t k_cap = ks[2] / tile_side, v_cap = vs[2] / tile_side;
    const uint32_t k_pages = heads * rows_t * k_cols, v_pages = heads * rows_t * v_cols;
    const uint32_t total = k_pages + v_pages;
    const CoreCoord grid = t.k.device()->compute_with_storage_grid_size();
    const uint32_t n_cores = std::min<uint32_t>(static_cast<uint32_t>(grid.x * grid.y), (total + pages_per_core - 1) / pages_per_core);
    const uint32_t per_core = (total + n_cores - 1) / n_cores;
    const CoreRangeSet all_cores = num_cores_to_corerangeset(n_cores, grid, true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, n_cores, true);

    const uint32_t k_bytes = t.k.buffer()->aligned_page_size(), v_bytes = t.v.buffer()->aligned_page_size();
    const uint32_t page_bytes = std::max(k_bytes, v_bytes);
    CreateCircularBuffer(program, all_cores, CircularBufferConfig(pages_per_core * page_bytes, {{tt::CBIndex::c_0,
        datatype_to_dataformat_converter(t.k.dtype())}}).set_page_size(tt::CBIndex::c_0, page_bytes));

    std::vector<uint32_t> accessors;
    for (const Tensor* x : std::initializer_list<const Tensor*>{&t.k, &t.v, &output[0], &output[1]}) {
        TensorAccessorArgs(*x->buffer()).append_to(accessors);
    }
    KernelHandle copier = CreateMetaliumKernel(program, "kv_window_copy", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = accessors,
        .named_compile_args = {{"rows_t", rows_t}, {"k_cols", k_cols}, {"v_cols", v_cols}, {"k_cap", k_cap}, {"v_cap", v_cap},
                               {"heads", heads}, {"k_bytes", k_bytes}, {"v_bytes", v_bytes}, {"page_bytes", page_bytes},
                               {"batch", pages_per_core}}});
    for (uint32_t i = 0; i < n_cores; ++i) {
        const uint32_t first = std::min(total, i * per_core), count = std::min(total, first + per_core) - first;
        SetRuntimeArgs(program, copier, cores[i], std::vector<uint32_t>{
            static_cast<uint32_t>(t.k.buffer()->address()), static_cast<uint32_t>(t.v.buffer()->address()),
            static_cast<uint32_t>(output[0].buffer()->address()), static_cast<uint32_t>(output[1].buffer()->address()),
            a.stream, first, count});
    }
    return {std::move(program), shared_variables_t{copier, cores}};
}

void KvWindowProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreCoord& core : vars.cores) {
        auto& args = GetRuntimeArgs(program, vars.copier, core);
        args[0] = static_cast<uint32_t>(t.k.buffer()->address());
        args[1] = static_cast<uint32_t>(t.v.buffer()->address());
        args[2] = static_cast<uint32_t>(output[0].buffer()->address());
        args[3] = static_cast<uint32_t>(output[1].buffer()->address());
    }
}

} // namespace program

} // namespace kv_window_device

std::vector<ttnn::Tensor> kv_window(const Tensor& k, const Tensor& v, uint32_t stream, uint32_t rows) {
    return ttnn::device_operation::detail::launch<kv_window_device::KvWindowDeviceOperation>(
        kv_window_device::operation_attributes_t{stream, rows}, kv_window_device::tensor_args_t{k, v});
}

} // namespace ttggml
