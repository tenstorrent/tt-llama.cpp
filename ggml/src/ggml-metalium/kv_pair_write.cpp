// SPDX-License-Identifier: MIT

#include "kv_pair_write.hpp"

#include <algorithm>
#include <array>
#include <vector>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace {

// Source tiles a worker reads behind one barrier.
constexpr uint32_t depth = 8;

bool dram_interleaved(const Tensor& t) {
    return t.storage_type() == ttnn::StorageType::DEVICE && t.buffer() != nullptr &&
           t.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM &&
           t.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
}

bool plain_tiles(const Tensor& t) {
    const auto tile = t.tensor_spec().tile();
    return t.layout() == tt::tt_metal::Layout::TILE && tile.get_tile_shape() == (std::array<uint32_t, 2>{32, 32}) &&
           tile.get_face_shape() == (std::array<uint32_t, 2>{16, 16}) && !tile.get_transpose_within_face() &&
           !tile.get_transpose_of_faces() && t.buffer()->page_size() == t.buffer()->aligned_page_size();
}

} // namespace

const char * kv_pair_write_refusal(const Tensor& cache1, const Tensor& input1, const Tensor& cache2, const Tensor& input2,
                                   const Tensor& index) {
    for (const Tensor* t : {&cache1, &input1, &cache2, &input2, &index}) {
        if (!dram_interleaved(*t)) {
            return "an operand is not DRAM interleaved on the device";
        }
    }
    for (const Tensor* t : {&cache1, &input1, &cache2, &input2}) {
        if (!plain_tiles(*t)) {
            return "an operand is not 32 x 32 tiles of untransposed 16 x 16 faces";
        }
        if (t->dtype() != cache1.dtype()) {
            return "the caches and updates differ in dtype";
        }
    }
    if (cache1.dtype() != tt::tt_metal::DataType::BFLOAT16 && cache1.dtype() != tt::tt_metal::DataType::FLOAT32) {
        return "the caches are not BFLOAT16 or FLOAT32 tiles (a block-float face row shares one exponent)";
    }
    const auto c1 = cache1.logical_shape(), c2 = cache2.logical_shape(), u1 = input1.logical_shape(), u2 = input2.logical_shape();
    if (c1.rank() != 4 || c1 != c2 || cache1.padded_shape() != c1 || c1[2] % 32 != 0 || c1[3] % 32 != 0) {
        return "the caches are not one [pages, heads, page_rows, head_dim] shape of whole tiles";
    }
    if (u1.rank() != 4 || u1 != u2 || input1.padded_shape() != input2.padded_shape() || u1[0] != 1 || u1[1] != c1[1] ||
        u1[3] != c1[3]) {
        return "the updates are not one [1, heads, rows, head_dim] shape matching the caches";
    }
    const auto ix = index.logical_shape();
    if (index.layout() != tt::tt_metal::Layout::ROW_MAJOR || index.dtype() != tt::tt_metal::DataType::INT32 ||
        ix.rank() != 2 || ix[0] != 1 || ix[1] != u1[2]) {
        return "the index is not the [1, rows] INT32 ROW_MAJOR page of the updates' rows";
    }
    if (u1[2] == 0 || u1[2] > KV_PAIR_WRITE_MAX_ROWS) {
        return "the row count is outside 1 to KV_PAIR_WRITE_MAX_ROWS";
    }
    return nullptr;
}

namespace kv_pair_write_device {

namespace {

uint32_t column_workers(const tensor_args_t& t) {
    const auto c = t.cache1.logical_shape();
    return static_cast<uint32_t>(c[1] * (c[3] / 32));
}

std::vector<uint32_t> shared_runtime_args(const tensor_args_t& t) {
    return {
        (uint32_t) t.cache1.buffer()->address(), (uint32_t) t.cache2.buffer()->address(),
        (uint32_t) t.input1.buffer()->address(), (uint32_t) t.input2.buffer()->address(),
        (uint32_t) t.index.buffer()->address(), (uint32_t) t.index.buffer()->aligned_page_size(),
        (uint32_t) t.input1.logical_shape()[2],
    };
}

} // namespace

KvPairWriteDeviceOperation::program_factory_t KvPairWriteDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::KvPairWriteProgramFactory{};
}

void KvPairWriteDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t& t) {
    const char * refusal = kv_pair_write_refusal(t.cache1, t.input1, t.cache2, t.input2, t.index);
    TT_FATAL(refusal == nullptr, "kv_pair_write: {}", refusal != nullptr ? refusal : "");
}

void KvPairWriteDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

KvPairWriteDeviceOperation::spec_return_value_t KvPairWriteDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.cache1.tensor_spec();
}

KvPairWriteDeviceOperation::tensor_return_value_t KvPairWriteDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.cache1;   // in place
}

ttsl::hash::hash_t KvPairWriteDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    // The addresses and the index page size are runtime arguments.
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<KvPairWriteDeviceOperation>, a.single, t.cache1.tensor_spec(), t.input1.tensor_spec(),
        t.cache2.tensor_spec(), t.input2.tensor_spec(), t.index.tensor_spec());
}

std::tuple<KvPairWriteDeviceOperation::operation_attributes_t, KvPairWriteDeviceOperation::tensor_args_t>
KvPairWriteDeviceOperation::invoke(const Tensor& cache1, const Tensor& input1, const Tensor& cache2, const Tensor& input2,
                                   const Tensor& index, bool single) {
    return {operation_attributes_t{single}, tensor_args_t{cache1, input1, cache2, input2, index}};
}

namespace program {

KvPairWriteProgramFactory::cached_program_t KvPairWriteProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t&) {
    Program prog = CreateProgram();
    IDevice* device = t.cache1.device();
    const auto grid = device->compute_with_storage_grid_size();
    // the first cache's columns, then the second's (the kernel's worker order); one cache runs the first's alone
    const uint32_t workers = (a.single ? 1 : 2) * column_workers(t);
    auto [num_cores, cores_set, group_1, group_2, per_core_1, per_core_2] = split_work_to_cores(grid, workers);

    const auto c = t.cache1.logical_shape();
    const uint32_t esize = static_cast<uint32_t>(t.cache1.element_size());
    const uint32_t tile_bytes = 1024 * esize;
    const uint32_t index_bytes = static_cast<uint32_t>(t.index.buffer()->aligned_page_size());
    CreateCircularBuffer(prog, cores_set, CircularBufferConfig(depth * tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::UInt32}})
                                               .set_page_size(tt::CBIndex::c_0, depth * tile_bytes));
    CreateCircularBuffer(prog, cores_set, CircularBufferConfig(index_bytes, {{tt::CBIndex::c_1, tt::DataFormat::UInt32}})
                                               .set_page_size(tt::CBIndex::c_1, index_bytes));

    std::vector<uint32_t> ct{tile_bytes,
                             (uint32_t) c[1],
                             (uint32_t) (c[3] / 32),
                             (uint32_t) (t.input1.padded_shape()[2] / 32),
                             (uint32_t) c[2],
                             (uint32_t) (c[0] * c[2]),
                             esize,
                             depth};
    for (const Tensor* operand : {&t.cache1, &t.cache2, &t.input1, &t.input2, &t.index}) {
        TensorAccessorArgs(*operand->buffer()).append_to(ct);
    }
    DataMovementConfig dm_config;
    dm_config.processor = DataMovementProcessor::RISCV_0;
    dm_config.noc = NOC::RISCV_0_default;
    dm_config.compile_args = ct;
    KernelHandle dm = CreateMetaliumKernel(prog, "kv_pair_write_dm", cores_set, dm_config);

    const std::vector<uint32_t> shared = shared_runtime_args(t);
    const std::vector<CoreCoord> cores = corerange_to_cores(cores_set, num_cores);
    uint32_t done = 0;
    for (uint32_t i = 0; i < num_cores; i++) {
        const uint32_t here = group_1.contains(cores[i]) ? per_core_1 : per_core_2;
        std::vector<uint32_t> ra = shared;
        ra.push_back(done);
        ra.push_back(done + here);
        done += here;
        SetRuntimeArgs(prog, dm, cores[i], ra);
    }
    return {std::move(prog), shared_variables_t{dm, cores_set}};
}

void KvPairWriteProgramFactory::override_runtime_arguments(cached_program_t& cached_program, const operation_attributes_t&,
                                                           const tensor_args_t& t, tensor_return_value_t&) {
    auto& program = cached_program.program;
    const std::vector<uint32_t> shared = shared_runtime_args(t);
    for (const auto& range : cached_program.shared_variables.all_cores.ranges()) {
        for (const auto& core : range) {
            auto& ra = GetRuntimeArgs(program, cached_program.shared_variables.dm, core);
            std::copy(shared.begin(), shared.end(), ra.data());
        }
    }
}

} // namespace program

} // namespace kv_pair_write_device

ttnn::Tensor kv_pair_write(const Tensor& cache1, const Tensor& input1, const Tensor& cache2, const Tensor& input2,
                           const Tensor& index) {
    auto [attrs, args] = kv_pair_write_device::KvPairWriteDeviceOperation::invoke(cache1, input1, cache2, input2, index);
    return ttnn::device_operation::detail::launch<kv_pair_write_device::KvPairWriteDeviceOperation>(attrs, args);
}

ttnn::Tensor kv_single_write(const Tensor& cache, const Tensor& input, const Tensor& index) {
    auto [attrs, args] = kv_pair_write_device::KvPairWriteDeviceOperation::invoke(cache, input, cache, input, index, true);
    return ttnn::device_operation::detail::launch<kv_pair_write_device::KvPairWriteDeviceOperation>(attrs, args);
}

} // namespace ttggml
