// SPDX-License-Identifier: MIT

#include "embedding.hpp"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include <ttnn/device_operation.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include "ttnn/types.hpp"
#include "utils.hpp"

#include <variant>

using namespace tt::tt_metal;
using namespace ttnn;

namespace {

// One token per work item: for table row first_row + id, the reader streams the width_t canonical tiles of its tile row
// from the window's first column tile, the compute casts each to BFLOAT16, the writer keeps its intra-tile row and
// writes it as result row r. Both data-movement kernels hold the whole index vector in L1; compute-policy.hpp
// ggml_metalium_row_gather_l1_bytes is this program's footprint.
struct EmbeddingRowGatherDeviceOperation {
    struct operation_attributes_t { uint32_t width; uint32_t first_row; uint32_t first_column; };
    struct tensor_args_t { const Tensor& table; const Tensor& index; };
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct ProgramFactory {
        struct shared_variables_t {
            tt::tt_metal::KernelHandle reader;
            tt::tt_metal::KernelHandle writer;
            tt::tt_metal::CoreRangeSet all_cores;
        };
        using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
        static cached_program_t create(
            const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
        static void override_runtime_arguments(
            cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
    };
    using program_factory_t = std::variant<ProgramFactory>;
    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return ProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t& attr, const tensor_args_t& ta) {
        const auto table = ta.table.logical_shape().to_array_4D();
        const auto index = ta.index.logical_shape().to_array_4D();
        TT_FATAL(ta.table.layout() == ttnn::TILE_LAYOUT, "row gather: table must be TILE");
        TT_FATAL(table[0] == 1 && table[1] == 1, "row gather: expected a [1, 1, rows, width] table, got {}", ta.table.logical_shape());
        TT_FATAL(attr.first_column % 32 == 0 && attr.first_column + attr.width <= table[3],
            "row gather: columns [{}, {}) are not a tile-aligned window of the table width {}", attr.first_column,
            attr.first_column + attr.width, table[3]);
        TT_FATAL(ta.index.layout() == ttnn::ROW_MAJOR_LAYOUT, "row gather: index must be ROW_MAJOR");
        TT_FATAL(ta.index.dtype() == tt::tt_metal::DataType::UINT32, "row gather: index must be UINT32");
        TT_FATAL(index[0] == 1 && index[1] == 1 && index[2] == 1 && index[3] > 0,
            "row gather: expected one index vector, got {}", ta.index.logical_shape());
    }
    static spec_return_value_t compute_output_specs(const operation_attributes_t& attr, const tensor_args_t& ta) {
        const uint32_t n = ta.index.logical_shape().to_array_4D()[3];
        return TensorSpec(ttnn::Shape({1, 1, n, attr.width}), tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(ttnn::TILE_LAYOUT),
            ta.table.memory_config()));
    }
    static tensor_return_value_t create_output_tensors(const operation_attributes_t& attr, const tensor_args_t& ta) {
        return create_device_tensor(compute_output_specs(attr, ta), ta.table.device());
    }
};

EmbeddingRowGatherDeviceOperation::ProgramFactory::cached_program_t
EmbeddingRowGatherDeviceOperation::ProgramFactory::create(
    const operation_attributes_t& attr, const tensor_args_t& ta, tensor_return_value_t& out) {
    tt::tt_metal::Program program{};
    // The canonical grid is tile padded on both dims; the result's column tiles are the window's, so a window ending
    // at the table's row end carries the table's zero padding in its last column tile.
    const uint32_t table_width_t = ta.table.padded_shape()[3] / 32;
    const uint32_t width_t = (attr.width + 31) / 32;
    const uint32_t first_t = attr.first_column / 32;
    const uint32_t n = ta.index.logical_shape().to_array_4D()[3];
    const uint32_t index_bytes = (n * 4 + 31) / 32 * 32;

    IDevice* device = ta.table.device();
    auto* table = ta.table.buffer();
    auto* index = ta.index.buffer();
    auto* result = out.buffer();

    auto [num_cores, all_cores, cg1, cg2, work1, work2] =
        tt::tt_metal::split_work_to_cores(device->compute_with_storage_grid_size(), n);

    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_0, 4, ta.table.dtype());                                  // table tiles
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_16, 4, out.dtype());                                      // cast tiles
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_1, index_bytes, index_bytes, tt::DataFormat::UInt32);  // reader's ids
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_2, index_bytes, index_bytes, tt::DataFormat::UInt32);  // writer's ids
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_3, 1024, 1024, tt::DataFormat::UInt32);                // zero source: the longest padding burst (two faces)

    std::vector<uint32_t> reader_ct;
    TensorAccessorArgs(*table).append_to(reader_ct);
    RuntimePageSizeAccessorArgs(*index).append_to(reader_ct);
    KernelHandle reader = CreateMetaliumKernel(program, "embedding_gather_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_ct});

    std::vector<uint32_t> writer_ct;
    TensorAccessorArgs(*result).append_to(writer_ct);
    RuntimePageSizeAccessorArgs(*index).append_to(writer_ct);
    KernelHandle writer = CreateMetaliumKernel(program, "embedding_gather_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_ct});

    KernelHandle compute = CreateMetaliumKernel(program, "embedding_gather_compute", all_cores, ComputeConfig{});

    uint32_t first = 0;
    for (const auto& [group, work] : {std::make_pair(cg1, work1), std::make_pair(cg2, work2)}) {
        for (const auto& range : group.ranges()) {
            for (const auto& core : range) {
                SetRuntimeArgs(program, reader,  core, std::vector<uint32_t>{table->address(), index->address(), width_t, n, first, work,
                                                                             table_width_t, first_t, attr.first_row});
                SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{work * width_t});
                SetRuntimeArgs(program, writer,  core, std::vector<uint32_t>{result->address(), index->address(), width_t, n, first, work,
                                                                             attr.first_row});
                first += work;
            }
        }
    }
    return {std::move(program), {reader, writer, all_cores}};
}

void EmbeddingRowGatherDeviceOperation::ProgramFactory::override_runtime_arguments(
    cached_program_t& cp, const operation_attributes_t&, const tensor_args_t& ta, tensor_return_value_t& out) {
    auto& program = cp.program;
    for (const auto& range : cp.shared_variables.all_cores.ranges()) {
        for (const auto& core : range) {
            auto& reader = GetRuntimeArgs(program, cp.shared_variables.reader, core);
            reader[0] = ta.table.buffer()->address();
            reader[1] = ta.index.buffer()->address();
            auto& writer = GetRuntimeArgs(program, cp.shared_variables.writer, core);
            writer[0] = out.buffer()->address();
            writer[1] = ta.index.buffer()->address();
        }
    }
}

} // namespace

ttnn::Tensor ttggml::EmbeddingRowGather::invoke(
    const Tensor& table, const Tensor& index, uint32_t width, uint32_t first_row, uint32_t first_column) {
    return ttnn::device_operation::launch<EmbeddingRowGatherDeviceOperation>(
        EmbeddingRowGatherDeviceOperation::operation_attributes_t{width, first_row, first_column},
        EmbeddingRowGatherDeviceOperation::tensor_args_t{table, index});
}
