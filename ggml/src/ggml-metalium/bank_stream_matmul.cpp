// SPDX-License-Identifier: MIT

#include "bank_stream_matmul.hpp"

#include <algorithm>
#include <set>
#include <vector>

#include "tt-metalium/hal.hpp"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

std::vector<CoreCoord> bank_stream_readers(IDevice* device, uint32_t readers_per_bank) {
    const std::vector<CoreCoord> primary = device->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0);
    TT_FATAL(readers_per_bank >= 1 && readers_per_bank <= bank_stream_readers_per_bank(device),
             "bank_stream_matmul: {} readers a bank do not fit east of every bank's reader", readers_per_bank);
    std::vector<CoreCoord> readers;
    readers.reserve(primary.size() * readers_per_bank);
    for (const CoreCoord& p : primary) {
        for (uint32_t j = 0; j < readers_per_bank; j++) {
            readers.emplace_back(p.x + j, p.y);
        }
    }
    return readers;
}

uint32_t bank_stream_readers_per_bank(IDevice* device) {
    const std::vector<CoreCoord> primary = device->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0);
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const std::set<CoreCoord> taken(primary.begin(), primary.end());
    uint32_t fewest = primary.empty() ? 0 : grid.x;
    for (const CoreCoord& p : primary) {
        uint32_t free = 0;
        while (p.x + 1 + free < grid.x && !taken.contains(CoreCoord(p.x + 1 + free, p.y))) {
            free++;
        }
        fewest = std::min(fewest, free + 1);
    }
    return fewest;
}

namespace bank_stream_matmul_device {

BankStreamMatmulDeviceOperation::program_factory_t
BankStreamMatmulDeviceOperation::select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
    return program::BankStreamMatmulProgramFactory{};
}

void BankStreamMatmulDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const auto in = t.input.padded_shape().to_array_4D(), st = t.store.padded_shape().to_array_4D();
    TT_FATAL(t.input.storage_type() == StorageType::DEVICE && t.store.storage_type() == StorageType::DEVICE,
             "bank_stream_matmul: operands must be on device");
    TT_FATAL(t.input.layout() == Layout::TILE && !t.input.is_sharded() && in[0] == 1 && in[1] == 1 &&
                 a.rows >= 1 && in[2] % (a.rows * tt::constants::TILE_HEIGHT) == 0,
             "bank_stream_matmul: the input must be interleaved [1, 1, M, K] with M a multiple of {} tile rows (got {})", a.rows,
             t.input.padded_shape());
    TT_FATAL(t.store.layout() == Layout::TILE && t.store.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED &&
                 t.store.memory_config().buffer_type() == BufferType::DRAM,
             "bank_stream_matmul: the store must be DRAM width-sharded");
    TT_FATAL(st[0] == 1 && st[1] == 1 && st[2] == in[3] && (uint64_t) a.n_tiles * tt::constants::TILE_WIDTH <= st[3],
             "bank_stream_matmul: store {} does not hold K = {} and {} columns", t.store.padded_shape(), in[3], a.n_tiles);
    // The reader addresses a bank's shard as [K][shard] tiles, shard b in bank b.
    const uint32_t banks = t.store.device()->dram_grid_size().x;
    const auto& shard = t.store.shard_spec();
    TT_FATAL(shard.has_value() && shard->shape[0] == in[3] && shard->orientation == ShardOrientation::ROW_MAJOR &&
                 shard->grid == CoreRangeSet(CoreRange({0, 0}, {banks - 1, 0})),
             "bank_stream_matmul: the store must hold one row-major [K, shard] shard a DRAM bank");
    // A read is one NoC packet of chunk tiles.
    TT_FATAL((uint64_t) a.chunk * t.store.buffer()->aligned_page_size() <= hal::get_noc_max_burst_size_bytes(),
             "bank_stream_matmul: a read of {} tiles of {} B exceeds the {} B NoC burst", a.chunk,
             t.store.buffer()->aligned_page_size(), hal::get_noc_max_burst_size_bytes());
    TT_FATAL(!a.output_memory_config.is_sharded(), "bank_stream_matmul: the output must be interleaved");
    // The destination holds rows x chunk tiles: half-sync at one row, full-sync at two.
    TT_FATAL(a.rows <= 2 && a.chunk >= 1 && a.chunk <= (a.fp32_dest_acc_en ? 4u : 8u),
             "bank_stream_matmul: {} rows of {} columns exceed the destination", a.rows, a.chunk);
    TT_FATAL(a.k_block >= 1 && (in[3] / tt::constants::TILE_WIDTH) % a.k_block == 0,
             "bank_stream_matmul: a {}-row K block does not divide K", a.k_block);
}

void BankStreamMatmulDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

BankStreamMatmulDeviceOperation::spec_return_value_t
BankStreamMatmulDeviceOperation::compute_output_specs(const operation_attributes_t& a, const tensor_args_t& t) {
    ttnn::Shape shape = t.input.logical_shape();
    shape[-1] = a.n_tiles * tt::constants::TILE_WIDTH;
    return TensorSpec(shape, TensorLayout(a.output_dtype, PageConfig(Layout::TILE), a.output_memory_config));
}

BankStreamMatmulDeviceOperation::tensor_return_value_t
BankStreamMatmulDeviceOperation::create_output_tensors(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttnn::create_device_tensor(compute_output_specs(a, t), t.input.device());
}

ttsl::hash::hash_t BankStreamMatmulDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<BankStreamMatmulDeviceOperation>, a.n_tiles, a.readers_per_bank, a.k_block, a.chunk, a.rows,
        a.output_dtype, a.output_memory_config, a.math_fidelity, a.fp32_dest_acc_en, a.math_approx_mode,
        t.input.tensor_spec(), t.store.tensor_spec());
}

std::tuple<BankStreamMatmulDeviceOperation::operation_attributes_t, BankStreamMatmulDeviceOperation::tensor_args_t>
BankStreamMatmulDeviceOperation::invoke(const Tensor& input, const Tensor& store, const operation_attributes_t& attributes) {
    return {attributes, tensor_args_t{input, store}};
}

namespace program {

BankStreamMatmulProgramFactory::cached_program_t BankStreamMatmulProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& out) {
    Program prog = CreateProgram();
    IDevice* device = t.input.device();
    const uint32_t k_tiles = t.input.padded_shape()[-1] / tt::constants::TILE_WIDTH;
    const uint32_t groups = t.input.padded_shape()[-2] / tt::constants::TILE_HEIGHT / a.rows;
    const uint32_t shard = t.store.shard_spec()->shape[1] / tt::constants::TILE_WIDTH;
    // A bank's columns in chunk units over its readers, the first readers taking the smaller shares; a reader left without
    // a chunk gets no share.
    struct share {
        CoreCoord core;
        uint32_t bank;
        uint32_t first_col;
        uint32_t cols;
    };
    const std::vector<CoreCoord> readers = bank_stream_readers(device, a.readers_per_bank);
    std::vector<share> shares;
    std::set<CoreRange> ranges;
    for (uint32_t b = 0; b < readers.size() / a.readers_per_bank && b * shard < a.n_tiles; b++) {
        const uint32_t cols = std::min(shard, a.n_tiles - b * shard);
        const uint32_t chunks = (cols + a.chunk - 1) / a.chunk;
        for (uint32_t j = 0; j < a.readers_per_bank; j++) {
            const uint32_t c0 = j * chunks / a.readers_per_bank, c1 = (j + 1) * chunks / a.readers_per_bank;
            if (c1 > c0) {
                shares.push_back({readers[b * a.readers_per_bank + j], b, c0 * a.chunk, std::min(c1 * a.chunk, cols) - c0 * a.chunk});
                ranges.insert(CoreRange(shares.back().core));
            }
        }
    }
    const CoreRangeSet cores(ranges);

    const Tile store_tile = t.store.tensor_spec().tile();
    const uint32_t page_bytes = t.store.buffer()->aligned_page_size();
    const uint32_t act_bytes = t.input.tensor_spec().tile().get_tile_size(datatype_to_dataformat_converter(t.input.dtype()));
    const uint32_t out_bytes = tt::tile_size(datatype_to_dataformat_converter(a.output_dtype));
    CreateCircularBuffer(prog, cores,
        CircularBufferConfig(a.rows * k_tiles * act_bytes, {{tt::CBIndex::c_0, datatype_to_dataformat_converter(t.input.dtype())}})
            .set_page_size(tt::CBIndex::c_0, act_bytes));
    CreateCircularBuffer(prog, cores,
        CircularBufferConfig(3 * a.k_block * a.chunk * page_bytes, {{tt::CBIndex::c_1, datatype_to_dataformat_converter(t.store.dtype())}})
            .set_page_size(tt::CBIndex::c_1, page_bytes)
            .set_tile_dims(tt::CBIndex::c_1, store_tile));
    CreateCircularBuffer(prog, cores,
        CircularBufferConfig(2 * a.rows * a.chunk * out_bytes, {{tt::CBIndex::c_16, datatype_to_dataformat_converter(a.output_dtype)}})
            .set_page_size(tt::CBIndex::c_16, out_bytes));

    std::vector<uint32_t> reader_ct{k_tiles, a.k_block, a.chunk, page_bytes, shard, a.rows};
    TensorAccessorArgs(*t.input.buffer()).append_to(reader_ct);
    std::vector<uint32_t> writer_ct{a.chunk, a.rows, a.n_tiles};
    TensorAccessorArgs(*out.buffer()).append_to(writer_ct);
    const KernelHandle reader = CreateMetaliumKernel(prog, "bank_stream_matmul_reader", cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = reader_ct});
    const KernelHandle writer = CreateMetaliumKernel(prog, "bank_stream_matmul_writer", cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = writer_ct});
    const bool transposed = store_tile.get_transpose_of_faces() && store_tile.get_transpose_within_face();
    const KernelHandle compute = CreateMetaliumKernel(prog, "bank_stream_matmul_compute", cores, ComputeConfig{
        .math_fidelity = a.math_fidelity, .fp32_dest_acc_en = a.fp32_dest_acc_en, .dst_full_sync_en = a.rows > 1,
        .math_approx_mode = a.math_approx_mode, .compile_args = {k_tiles, a.k_block, a.chunk, a.rows, transposed ? 1u : 0u}});

    // Virtual channels as tt-metal's DRAM-sharded reader assigns them: the bank's, one up for a core whose row already
    // holds a reader of a bank with the same channel.
    std::vector<CoreCoord> workers;
    for (size_t i = 0; i < shares.size(); i++) {
        const share& s = shares[i];
        uint32_t vc = s.bank & 0x3;
        for (size_t j = 0; j < i; j++) {
            if (shares[j].core.y == s.core.y && (shares[j].bank & 0x3) == (s.bank & 0x3)) {
                vc = (vc + 1) & 0x3;
                break;
            }
        }
        workers.push_back(s.core);
        SetRuntimeArgs(prog, reader, s.core, std::vector<uint32_t>{
            (uint32_t) t.input.buffer()->address(), (uint32_t) t.store.buffer()->address(), s.bank, vc, s.first_col, s.cols, groups});
        SetRuntimeArgs(prog, compute, s.core, std::vector<uint32_t>{s.cols, groups});
        SetRuntimeArgs(prog, writer, s.core, std::vector<uint32_t>{
            (uint32_t) out.buffer()->address(), s.bank * shard + s.first_col, s.cols, groups});
    }
    return {std::move(prog), shared_variables_t{reader, writer, std::move(workers)}};
}

void BankStreamMatmulProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& out) {
    for (const CoreCoord& core : cached.shared_variables.workers) {
        auto& r = GetRuntimeArgs(cached.program, cached.shared_variables.reader, core);
        r[0] = (uint32_t) t.input.buffer()->address();
        r[1] = (uint32_t) t.store.buffer()->address();
        GetRuntimeArgs(cached.program, cached.shared_variables.writer, core)[0] = (uint32_t) out.buffer()->address();
    }
}

} // namespace program

} // namespace bank_stream_matmul_device

ttnn::Tensor bank_stream_matmul(
    const Tensor& input, const Tensor& store, const bank_stream_matmul_device::operation_attributes_t& attributes) {
    auto [attrs, args] = bank_stream_matmul_device::BankStreamMatmulDeviceOperation::invoke(input, store, attributes);
    return ttnn::device_operation::detail::launch<bank_stream_matmul_device::BankStreamMatmulDeviceOperation>(attrs, args);
}

} // namespace ttggml
