// SPDX-License-Identifier: MIT

#include "kv_quant.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <vector>

#include "gguf-pack.hpp"
#include "ggml-metalium-internal.hpp"
#include "kernels/kvq/kvq_jobs.h"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include "ttnn/tensor/tensor_ops.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {

namespace {

TensorSpec records_spec(ggml_type type, uint32_t rows, uint32_t width) {
    const uint32_t records = rows / 32 * (width / 32);
    return TensorSpec(ttnn::Shape({1, 1, records, kvq::record_bytes(type) / 4}),
                      TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
}

std::vector<uint32_t> packed(ggml_type type, uint32_t rows, uint32_t width, const void * bytes) {
    const size_t size = gguf_records_size(type, rows, width);
    TT_FATAL(size != 0 && size % 4 == 0, "kv_quant: no records for a {} cache of {} rows of {}", ggml_type_name(type), rows,
             width);
    std::vector<uint32_t> words(size / 4, 0);
    if (bytes != nullptr) {
        gguf_pack(type, static_cast<const uint8_t *>(bytes), rows, width, reinterpret_cast<uint8_t *>(words.data()));
    }
    return words;
}

}  // namespace

bool kv_quant_type(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0;
}

Tensor kv_quant_records(tt::tt_metal::distributed::MeshDevice * device, ggml_type type, uint32_t rows, uint32_t width, const void * bytes) {
    return Tensor::from_vector(packed(type, rows, width, bytes), records_spec(type, rows, width), device);
}

void kv_quant_records_write(const Tensor & records, ggml_type type, uint32_t rows, uint32_t width, const void * bytes) {
    Tensor target = records;
    ttnn::copy_to_device(Tensor::from_vector(packed(type, rows, width, bytes), records_spec(type, rows, width)), target);
}

std::vector<uint8_t> kv_quant_records_read(const Tensor & records, ggml_type type, uint32_t rows, uint32_t width) {
    const std::vector<uint32_t> words = metalium_device_shard(records, {0, 0}).to_vector<uint32_t>();
    TT_FATAL(words.size() * 4 == gguf_records_size(type, rows, width), "kv_quant: {} record bytes read back, expected {}",
             words.size() * 4, gguf_records_size(type, rows, width));
    std::vector<uint8_t> bytes(ggml_row_size(type, width) * rows);
    gguf_unpack(type, reinterpret_cast<const uint8_t *>(words.data()), rows, width, bytes.data());
    return bytes;
}

namespace kv_quant_write_device {

namespace {

std::vector<uint32_t> shared_runtime_args(const operation_attributes_t & a, const tensor_args_t & t, const Tensor & records) {
    return {
        (uint32_t) t.rows.buffer()->address(), (uint32_t) t.index.buffer()->address(), (uint32_t) records.buffer()->address(),
        (uint32_t) t.index.logical_shape()[-1], a.n_rows, (uint32_t) t.index.buffer()->aligned_page_size(),
    };
}

}  // namespace

KvQuantWriteDeviceOperation::program_factory_t KvQuantWriteDeviceOperation::select_program_factory(
    const operation_attributes_t &, const tensor_args_t &) {
    return program::KvQuantWriteProgramFactory{};
}

void KvQuantWriteDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t & a, const tensor_args_t & t) {
    TT_FATAL(kv_quant_type(a.type), "kv_quant_write: Q8_0 or Q4_0 only (got {})", ggml_type_name(a.type));
    for (const Tensor * operand : {&t.rows, &t.index, &t.records}) {
        TT_FATAL(operand->storage_type() == ttnn::StorageType::DEVICE && operand->buffer() != nullptr &&
                     operand->memory_config().is_dram() && !operand->is_sharded(),
                 "kv_quant_write: DRAM interleaved operands only");
    }
    const auto rows = t.rows.logical_shape();
    TT_FATAL(t.rows.layout() == Layout::TILE && rows.rank() == 4 && rows[0] == 1 && rows[1] == 1 && rows[3] == a.width &&
                 a.width % 32 == 0,
             "kv_quant_write: the rows must be [1, 1, tokens, width] TILE with width a multiple of 32 (got {})", rows);
    TT_FATAL(t.rows.dtype() == DataType::BFLOAT16 || t.rows.dtype() == DataType::FLOAT32,
             "kv_quant_write: BFLOAT16 or FLOAT32 rows only (got {})", t.rows.dtype());
    TT_FATAL(t.rows.padded_shape()[-1] == a.width, "kv_quant_write: rows padded past their width");
    TT_FATAL(t.index.layout() == Layout::ROW_MAJOR && t.index.dtype() == DataType::INT32 &&
                 t.index.logical_shape().rank() == 2 && t.index.logical_shape()[0] == 1 &&
                 t.index.logical_shape()[1] == rows[2],
             "kv_quant_write: the index must be [1, tokens] INT32 ROW_MAJOR (got {})", t.index.logical_shape());
    TT_FATAL(t.records.tensor_spec() == records_spec(a.type, a.n_rows, a.width),
             "kv_quant_write: the records are not those of a {} cache of {} rows of {}", ggml_type_name(a.type), a.n_rows,
             a.width);
    TT_FATAL(a.groups >= 1, "kv_quant_write: no record row groups");
}

void KvQuantWriteDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t & a, const tensor_args_t & t) {
    validate_on_program_cache_miss(a, t);
}

KvQuantWriteDeviceOperation::spec_return_value_t KvQuantWriteDeviceOperation::compute_output_specs(
    const operation_attributes_t &, const tensor_args_t & t) {
    return t.records.tensor_spec();
}

KvQuantWriteDeviceOperation::tensor_return_value_t KvQuantWriteDeviceOperation::create_output_tensors(
    const operation_attributes_t &, const tensor_args_t & t) {
    return t.records;
}

ttsl::hash::hash_t KvQuantWriteDeviceOperation::compute_program_hash(const operation_attributes_t & a, const tensor_args_t & t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<KvQuantWriteDeviceOperation>, a.type, a.width,
                                                      a.n_rows, a.groups, a.jobs, t.rows.tensor_spec(), t.index.tensor_spec(),
                                                      t.records.tensor_spec());
}

namespace program {

KvQuantWriteProgramFactory::cached_program_t KvQuantWriteProgramFactory::create(const operation_attributes_t & a,
                                                                                 const tensor_args_t & t,
                                                                                 tensor_return_value_t & records) {
    Program prog = CreateProgram();
    IDevice * device = t.records.device();
    const auto grid = device->compute_with_storage_grid_size();
    const CoreRangeSet all(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    const uint32_t kt = a.width / 32;
    const uint32_t esize = t.rows.dtype() == DataType::FLOAT32 ? 4 : 2;
    const uint32_t record = kvq::record_bytes(a.type);
    shared_variables_t v;
    v.cores = corerange_to_cores(all, grid.x * grid.y, true);
    if (!a.jobs) {
        for (uint32_t risc = 0; risc < 2; risc++) {
            // L1 scratch only: a source tile, a chunk of the index, the record being patched.
            const uint32_t cb = 3 * risc;
            for (const auto & [index, bytes] : std::array<std::pair<uint32_t, uint32_t>, 3>{
                     {{cb, 1024 * esize}, {cb + 1, 256 * 4}, {cb + 2, (record + 63) / 64 * 64}}}) {
                CreateCircularBuffer(prog, all, CircularBufferConfig(bytes, {{index, tt::DataFormat::UInt32}}).set_page_size(index, bytes));
            }
            std::vector<uint32_t> ct{(uint32_t) a.type, esize, kt, a.groups, record, cb};
            TensorAccessorArgs(*t.rows.buffer()).append_to(ct);
            TensorAccessorArgs(*t.index.buffer()).append_to(ct);
            TensorAccessorArgs(*records.buffer()).append_to(ct);
            DataMovementConfig config;
            config.processor = risc == 0 ? DataMovementProcessor::RISCV_0 : DataMovementProcessor::RISCV_1;
            config.noc = risc == 0 ? NOC::RISCV_0_default : NOC::RISCV_1_default;
            config.compile_args = ct;
            v.loaders.push_back(CreateMetaliumKernel(prog, "kv_quant_write_dm", all, config));
        }
        // Items kt + KT g over the workers (two per core), in contiguous runs.
        const uint32_t items = kt * a.groups, workers = 2 * static_cast<uint32_t>(v.cores.size());
        const std::vector<uint32_t> shared = shared_runtime_args(a, t, records);
        for (uint32_t w = 0; w < workers; w++) {
            std::vector<uint32_t> args = shared;
            args.push_back(std::min<uint32_t>(items, uint64_t(items) * w / workers));
            args.push_back(std::min<uint32_t>(items, uint64_t(items) * (w + 1) / workers));
            SetRuntimeArgs(prog, v.loaders[w % 2], v.cores[w / 2], args);
        }
        return {std::move(prog), std::move(v)};
    }
    // L1 scratch only: the job area (kernels/kvq/kvq_jobs.h) and a chunk of the index.
    const uint32_t area = kvq::area_bytes(1024 * esize, record);
    CreateCircularBuffer(prog, all, CircularBufferConfig(area, {{tt::CBIndex::c_0, tt::DataFormat::UInt32}})
                                        .set_page_size(tt::CBIndex::c_0, area));
    CreateCircularBuffer(prog, all, CircularBufferConfig(256 * 4, {{tt::CBIndex::c_1, tt::DataFormat::UInt32}})
                                        .set_page_size(tt::CBIndex::c_1, 256 * 4));
    std::vector<uint32_t> io_ct{(uint32_t) a.type, esize, kt, a.groups};
    TensorAccessorArgs(*t.rows.buffer()).append_to(io_ct);
    TensorAccessorArgs(*t.index.buffer()).append_to(io_ct);
    TensorAccessorArgs(*records.buffer()).append_to(io_ct);
    DataMovementConfig io;
    io.processor = DataMovementProcessor::RISCV_0;
    io.noc = NOC::RISCV_0_default;
    io.compile_args = io_ct;
    v.loaders = {CreateMetaliumKernel(prog, "kv_quant_write_io", all, io)};
    DataMovementConfig worker;
    worker.processor = DataMovementProcessor::RISCV_1;
    worker.noc = NOC::RISCV_1_default;
    worker.compile_args = {(uint32_t) a.type, esize};
    CreateMetaliumKernel(prog, "kv_quant_write_worker", all, worker);
    ComputeConfig compute;
    compute.defines = {{"KVQ_TYPE", std::to_string((uint32_t) a.type)}, {"KVQ_ESIZE", std::to_string(esize)}};
    CreateMetaliumKernel(prog, "kv_quant_write_compute", all, compute);
    // Items kt + KT g over the cores, in contiguous runs.
    const uint32_t items = kt * a.groups, cores = static_cast<uint32_t>(v.cores.size());
    const std::vector<uint32_t> shared = shared_runtime_args(a, t, records);
    for (uint32_t c = 0; c < cores; c++) {
        std::vector<uint32_t> args = shared;
        args.push_back(std::min<uint32_t>(items, uint64_t(items) * c / cores));
        args.push_back(std::min<uint32_t>(items, uint64_t(items) * (c + 1) / cores));
        SetRuntimeArgs(prog, v.loaders[0], v.cores[c], args);
    }
    return {std::move(prog), std::move(v)};
}

void KvQuantWriteProgramFactory::override_runtime_arguments(cached_program_t & cached, const operation_attributes_t & a,
                                                            const tensor_args_t & t, tensor_return_value_t & records) {
    const std::vector<uint32_t> shared = shared_runtime_args(a, t, records);
    for (const CoreCoord & core : cached.shared_variables.cores) {
        for (const tt::tt_metal::KernelHandle loader : cached.shared_variables.loaders) {
            auto & args = GetRuntimeArgs(cached.program, loader, core);
            std::copy(shared.begin(), shared.end(), args.data());
        }
    }
}

}  // namespace program

}  // namespace kv_quant_write_device

namespace kv_quant_read_device {

namespace {

// The decoder's L1 page of a record: the codes, then the scale page, in a power-of-two page (gguf_linear's merged_page).
uint32_t page_bytes(ggml_type type) {
    return type == GGML_TYPE_Q8_0 ? 2048 : 1024;
}

}  // namespace

KvQuantReadDeviceOperation::program_factory_t KvQuantReadDeviceOperation::select_program_factory(
    const operation_attributes_t &, const tensor_args_t &) {
    return program::KvQuantReadProgramFactory{};
}

void KvQuantReadDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t & a, const tensor_args_t & t) {
    TT_FATAL(kv_quant_type(a.type), "kv_quant_read: Q8_0 or Q4_0 only (got {})", ggml_type_name(a.type));
    const auto out = t.out.logical_shape();
    TT_FATAL(t.out.layout() == Layout::TILE && t.out.dtype() == DataType::BFLOAT16 && out.rank() == 4 && out[2] % 32 == 0 &&
                 out[3] % 32 == 0 && t.out.memory_config().is_dram() && !t.out.is_sharded(),
             "kv_quant_read: the output must be [S, H, capacity, head_dim] BFLOAT16 TILE in DRAM (got {})", out);
    TT_FATAL(t.records.tensor_spec() == records_spec(a.type, out[0] * out[2], out[1] * out[3]),
             "kv_quant_read: the records are not those of a {} cache of {} rows of {}", ggml_type_name(a.type), out[0] * out[2],
             out[1] * out[3]);
    TT_FATAL(a.rows <= out[2] && a.first_stream + a.streams <= out[0], "kv_quant_read: rows {} of streams {} + {} outside {}",
             a.rows, a.first_stream, a.streams, out);
}

void KvQuantReadDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t & a, const tensor_args_t & t) {
    validate_on_program_cache_miss(a, t);
}

KvQuantReadDeviceOperation::spec_return_value_t KvQuantReadDeviceOperation::compute_output_specs(
    const operation_attributes_t &, const tensor_args_t & t) {
    return t.out.tensor_spec();
}

KvQuantReadDeviceOperation::tensor_return_value_t KvQuantReadDeviceOperation::create_output_tensors(
    const operation_attributes_t &, const tensor_args_t & t) {
    return t.out;
}

ttsl::hash::hash_t KvQuantReadDeviceOperation::compute_program_hash(const operation_attributes_t & a, const tensor_args_t & t) {
    // The rows and streams read are runtime arguments.
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<KvQuantReadDeviceOperation>, a.type,
                                                      t.records.tensor_spec(), t.out.tensor_spec());
}

namespace program {

namespace {

void set_args(Program & prog, const KvQuantReadProgramFactory::shared_variables_t & v, const operation_attributes_t & a,
              const tensor_args_t & t, const Tensor & out) {
    const uint32_t cores = static_cast<uint32_t>(v.cores.size());
    for (uint32_t i = 0; i < cores; i++) {
        const std::vector<uint32_t> tail = {a.rows, a.first_stream, a.streams, i, cores};
        std::vector<uint32_t> reader = {(uint32_t) t.records.buffer()->address()};
        std::vector<uint32_t> writer = {(uint32_t) out.buffer()->address()};
        reader.insert(reader.end(), tail.begin(), tail.end());
        writer.insert(writer.end(), tail.begin(), tail.end());
        SetRuntimeArgs(prog, v.reader, v.cores[i], reader);
        SetRuntimeArgs(prog, v.writer, v.cores[i], writer);
    }
}

}  // namespace

KvQuantReadProgramFactory::cached_program_t KvQuantReadProgramFactory::create(const operation_attributes_t & a,
                                                                               const tensor_args_t & t,
                                                                               tensor_return_value_t & out) {
    Program prog = CreateProgram();
    IDevice * device = t.records.device();
    const auto grid = device->compute_with_storage_grid_size();
    const CoreRangeSet all(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    const auto shape = out.logical_shape();
    const uint32_t heads = shape[1], capT = shape[2] / 32, DT = shape[3] / 32, KT = heads * DT;
    const uint32_t page = page_bytes(a.type);
    // Records move BATCH at a time, two batches deep on either side of the compute.
    constexpr uint32_t batch = 8;
    const Tile page_tile = a.type == GGML_TYPE_Q8_0 ? Tile({16, 32}) : Tile({16, 16});
    CreateCircularBuffer(prog, all, CircularBufferConfig(2 * batch * page, {{tt::CBIndex::c_0, tt::DataFormat::UInt32}})
                                        .set_page_size(tt::CBIndex::c_0, page)
                                        .set_tile_dims(tt::CBIndex::c_0, page_tile));
    CreateCircularBuffer(prog, all, CircularBufferConfig(16, {{tt::CBIndex::c_2, tt::DataFormat::UInt32}})
                                        .set_page_size(tt::CBIndex::c_2, 16));
    CreateCircularBuffer(prog, all, CircularBufferConfig(2 * batch * 2048, {{tt::CBIndex::c_16, tt::DataFormat::Float16_b}})
                                        .set_page_size(tt::CBIndex::c_16, 2048));

    std::vector<uint32_t> reader_ct{KT, kvq::record_bytes(a.type), page, capT, batch};
    TensorAccessorArgs(*t.records.buffer()).append_to(reader_ct);
    std::vector<uint32_t> writer_ct{KT, DT, heads, capT, batch};
    TensorAccessorArgs(*out.buffer()).append_to(writer_ct);
    shared_variables_t v;
    DataMovementConfig reader;
    reader.processor = DataMovementProcessor::RISCV_1;
    reader.noc = NOC::RISCV_1_default;
    reader.compile_args = reader_ct;
    DataMovementConfig writer;
    writer.processor = DataMovementProcessor::RISCV_0;
    writer.noc = NOC::RISCV_0_default;
    writer.compile_args = writer_ct;
    ComputeConfig compute;
    compute.math_fidelity = MathFidelity::HiFi4;
    compute.fp32_dest_acc_en = true;
    compute.defines = {{"GGUF_FMT", a.type == GGML_TYPE_Q8_0 ? "1" : "2"}};
    v.reader = CreateMetaliumKernel(prog, "kv_quant_read_reader", all, reader);
    v.writer = CreateMetaliumKernel(prog, "kv_quant_read_writer", all, writer);
    CreateMetaliumKernel(prog, "kv_quant_read_compute", all, compute);
    v.cores = corerange_to_cores(all, grid.x * grid.y, true);
    set_args(prog, v, a, t, out);
    return {std::move(prog), std::move(v)};
}

void KvQuantReadProgramFactory::override_runtime_arguments(cached_program_t & cached, const operation_attributes_t & a,
                                                           const tensor_args_t & t, tensor_return_value_t & out) {
    set_args(cached.program, cached.shared_variables, a, t, out);
}

}  // namespace program

}  // namespace kv_quant_read_device

Tensor kv_quant_read(const Tensor & records, const Tensor & out, ggml_type type, uint32_t rows, uint32_t first_stream,
                     uint32_t streams) {
    kv_quant_read_device::operation_attributes_t attrs{type, rows, first_stream, streams};
    kv_quant_read_device::tensor_args_t args{records, out};
    return ttnn::device_operation::detail::launch<kv_quant_read_device::KvQuantReadDeviceOperation>(attrs, args);
}

Tensor kv_quant_write(const Tensor & rows, const Tensor & index, const Tensor & records, ggml_type type, uint32_t width,
                      uint32_t n_rows) {
    const auto grid = records.device()->compute_with_storage_grid_size();
    const uint32_t kt = width / 32;
    const uint32_t tokens = rows.logical_shape()[2];
    // One or two tokens: the two DM cores of each core alone (the five-core handshake costs more than it saves); more:
    // the jobs over all five.
    const bool jobs = tokens > 2;
    // Record rows over items (G groups of KT). Jobs: the G with the fewest records on the busiest core, each item holding
    // about ceil(R / G) of the R record rows the tokens can reach. Else enough items to fill the DM cores.
    const uint32_t cores = grid.x * grid.y, reach = (tokens + 31) / 32 + 1;
    uint32_t groups = std::max<uint32_t>(1, std::min<uint32_t>(2 * cores / kt, reach));
    for (uint32_t g = 1, best = ~0u; jobs && g <= reach; g++) {
        const uint32_t load = (g * kt + cores - 1) / cores * ((reach + g - 1) / g);
        if (load < best) {
            best = load;
            groups = g;
        }
    }
    kv_quant_write_device::operation_attributes_t attrs{type, width, n_rows, groups, jobs};
    kv_quant_write_device::tensor_args_t args{rows, index, records};
    return ttnn::device_operation::detail::launch<kv_quant_write_device::KvQuantWriteDeviceOperation>(attrs, args);
}

}  // namespace ttggml
