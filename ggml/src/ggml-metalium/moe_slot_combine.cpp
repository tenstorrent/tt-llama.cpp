// SPDX-License-Identifier: MIT

#include "moe_slot_combine.hpp"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/types.hpp"
#include "config.hpp"
#include "slot_gather.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace {

constexpr uint32_t side = 32;
// GGML_METALIUM_SLOT_COMBINE_TILES (tuning): output tiles a core takes (default 2).
static const uint32_t g_tiles_per_core =
    static_cast<uint32_t>(ggml_metalium_env_int("GGML_METALIUM_SLOT_COMBINE_TILES", 2, 1, 64));

bool vector_of(const ttnn::Shape & s, uint32_t k, bool & column) {
    if (s.rank() != 4 || s[0] != 1 || s[1] != 1) {
        return false;
    }
    if (s[2] == 1 && s[3] == k) {
        column = false;
        return true;
    }
    if (s[3] == 1 && s[2] == k) {
        column = true;
        return true;
    }
    return false;
}

uint32_t esize_of(DataType t) { return t == DataType::FLOAT32 ? 4u : 2u; }

// rows in a one-token MUL_MAT_ID's slab form, [1, k, 1, H]: slot q's row is row 0 of tile row q (k > 1)
bool rows_slab(const ttnn::Tensor & rows, uint32_t k) {
    const ttnn::Shape rs = rows.logical_shape();
    return k > 1 && k <= side && rs.rank() == 4 && rs[0] == 1 && rs[1] == k && rs[2] == 1 && rows.padded_shape()[2] == side;
}

struct MoeSlotCombineDeviceOperation {
    struct operation_attributes_t {
        DataType dtype;
        uint32_t k;
    };

    struct tensor_args_t {
        const ttnn::Tensor & rows;
        const ttnn::Tensor & weights;
        std::optional<ttnn::Tensor> table;
        std::optional<ttnn::Tensor> index;
    };

    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = ttnn::Tensor;

    struct ProgramFactory {
        struct shared_variables_t {
            KernelHandle reader;
            KernelHandle writer;
            std::vector<CoreCoord> cores;
        };
        using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

        static cached_program_t create(const operation_attributes_t &, const tensor_args_t &, tensor_return_value_t &);
        static void override_runtime_arguments(cached_program_t &, const operation_attributes_t &, const tensor_args_t &,
                                               tensor_return_value_t &);
    };

    using program_factory_t = std::variant<ProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t &, const tensor_args_t &) { return ProgramFactory{}; }

    static void validate_on_program_cache_miss(const operation_attributes_t & attrs, const tensor_args_t & args) {
        std::optional<ttggml::moe_slot_factor> factor;
        if (args.table.has_value()) {
            factor = ttggml::moe_slot_factor{*args.table, *args.index};
        }
        const char * reason = ttggml::moe_slot_combine_refusal(args.rows, args.weights, factor, attrs.k);
        TT_FATAL(reason == nullptr, "moe_slot_combine: {}", reason != nullptr ? reason : "");
        TT_FATAL(attrs.dtype == DataType::FLOAT32 || attrs.dtype == DataType::BFLOAT16, "moe_slot_combine: output dtype {}", attrs.dtype);
    }

    static void validate_on_program_cache_hit(const operation_attributes_t & attrs, const tensor_args_t & args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t & attrs, const tensor_args_t & args) {
        return TensorSpec(ttnn::Shape({1, 1, 1, args.rows.logical_shape()[-1]}),
                          TensorLayout(attrs.dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t & attrs, const tensor_args_t & args) {
        return ttnn::create_device_tensor(compute_output_specs(attrs, args), args.rows.device());
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t & attrs, const tensor_args_t & args) {
        return ttsl::hash::hash_objects_with_default_seed(
            ttsl::hash::type_hash<MoeSlotCombineDeviceOperation>, static_cast<uint32_t>(attrs.dtype), attrs.k,
            args.rows.tensor_spec(), args.weights.tensor_spec(), args.table.has_value(),
            args.table.has_value() ? args.table->tensor_spec() : args.weights.tensor_spec(),
            args.index.has_value() ? args.index->tensor_spec() : args.weights.tensor_spec());
    }
};

MoeSlotCombineDeviceOperation::ProgramFactory::cached_program_t MoeSlotCombineDeviceOperation::ProgramFactory::create(
        const operation_attributes_t & attrs, const tensor_args_t & args, tensor_return_value_t & dst) {
    Program program = CreateProgram();
    IDevice * device = args.rows.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t tiles = args.rows.logical_shape()[-1] / side;
    const uint32_t per_core = std::max(1u, std::min(g_tiles_per_core, tiles));
    uint32_t ncores = std::min((tiles + per_core - 1) / per_core, static_cast<uint32_t>(grid.x * grid.y));
    const uint32_t per = (tiles + ncores - 1) / ncores;
    ncores = (tiles + per - 1) / per;
    const CoreRangeSet all = num_cores_to_corerangeset(ncores, grid, /*row_wise=*/true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all, ncores, /*row_wise=*/true);

    const bool factor = args.table.has_value();
    const tt::DataFormat rows_format = datatype_to_dataformat_converter(args.rows.dtype());
    const tt::DataFormat out_format = datatype_to_dataformat_converter(attrs.dtype);
    const uint32_t rows_tile = tt::tile_size(rows_format), f32_tile = tt::tile_size(tt::DataFormat::Float32);
    bool w_column = false, t_column = false;
    vector_of(args.weights.logical_shape(), attrs.k, w_column);
    uint32_t t_pages = 0, idx_bytes = 0, entries = 1;
    uint32_t scratch = 64 + static_cast<uint32_t>(args.weights.buffer()->aligned_page_size());
    if (factor) {
        const ttnn::Shape ts = args.table->logical_shape();
        t_column = ts[3] == 1 && ts[2] != 1;
        entries = t_column ? ts[2] : ts[3];
        t_pages = static_cast<uint32_t>(args.table->buffer()->num_pages());
        idx_bytes = static_cast<uint32_t>(args.index->buffer()->aligned_page_size());
        scratch += ((idx_bytes + 63) & ~63u) + t_pages * static_cast<uint32_t>(args.table->buffer()->aligned_page_size());
    }
    const bool slab = rows_slab(args.rows, attrs.k);
    if (slab) {
        scratch += attrs.k * 2 * 64;   // the slots' row-0 windows, 64 B a face
    }
    // c_0 two rows tiles, c_1 the coefficient row, c_2 the factor's diagonal, c_3 the coefficients, c_4 scratch, c_16 output
    MakeCircularBuffer(program, all, tt::CBIndex::c_0, 2 * rows_tile, rows_tile, rows_format);
    MakeCircularBuffer(program, all, tt::CBIndex::c_1, f32_tile, f32_tile, tt::DataFormat::Float32);
    if (factor) {
        MakeCircularBuffer(program, all, tt::CBIndex::c_2, f32_tile, f32_tile, tt::DataFormat::Float32);
        MakeCircularBuffer(program, all, tt::CBIndex::c_3, f32_tile, f32_tile, tt::DataFormat::Float32);
    }
    scratch = (scratch + 31) & ~31u;
    MakeCircularBuffer(program, all, tt::CBIndex::c_4, scratch, scratch, tt::DataFormat::UInt32);
    MakeCircularBuffer(program, all, tt::CBIndex::c_16, 2 * tt::tile_size(out_format), tt::tile_size(out_format), out_format);

    const std::unordered_map<std::string, uint32_t> reader_named = {
        {"k", attrs.k}, {"rows_esize", esize_of(args.rows.dtype())}, {"w_esize", esize_of(args.weights.dtype())},
        {"w_column", w_column ? 1u : 0u}, {"factor", factor ? 1u : 0u},
        {"t_esize", factor ? esize_of(args.table->dtype()) : 4u}, {"t_column", t_column ? 1u : 0u}, {"t_pages", t_pages},
        {"idx_tile", factor && args.index->layout() == Layout::TILE ? 1u : 0u}, {"idx_bytes", idx_bytes},
        {"rows_slab", slab ? 1u : 0u}, {"rows_tiles", tiles}};
    std::vector<uint32_t> reader_args;
    TensorAccessorArgs(*args.rows.buffer()).append_to(reader_args);
    TensorAccessorArgs(*args.weights.buffer()).append_to(reader_args);
    TensorAccessorArgs(*(factor ? args.table->buffer() : args.weights.buffer())).append_to(reader_args);
    TensorAccessorArgs(*(factor ? args.index->buffer() : args.weights.buffer())).append_to(reader_args);
    const KernelHandle reader = CreateMetaliumKernel(program, "moe_slot_combine_reader", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_args, .defines = {},
        .named_compile_args = reader_named, .compiler_include_paths = {}});
    std::vector<uint32_t> writer_args;
    TensorAccessorArgs(*dst.buffer()).append_to(writer_args);
    const KernelHandle writer = CreateMetaliumKernel(program, "moe_slot_combine_writer", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_args});
    const std::unordered_map<std::string, uint32_t> compute_named = {{"factor", factor ? 1u : 0u}};
    const KernelHandle compute = CreateMetaliumKernel(program, "moe_slot_combine_compute", all, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .compile_args = {}, .defines = {},
        .named_compile_args = compute_named, .compiler_include_paths = {}});

    for (uint32_t i = 0; i < cores.size(); i++) {
        const uint32_t begin = std::min(i * per, tiles), end = std::min(begin + per, tiles);
        SetRuntimeArgs(program, reader, cores[i], std::vector<uint32_t>{
            (uint32_t) args.rows.buffer()->address(), (uint32_t) args.weights.buffer()->address(),
            factor ? (uint32_t) args.table->buffer()->address() : 0u, factor ? (uint32_t) args.index->buffer()->address() : 0u,
            begin, end, entries});
        SetRuntimeArgs(program, compute, cores[i], std::vector<uint32_t>{begin, end});
        SetRuntimeArgs(program, writer, cores[i], std::vector<uint32_t>{(uint32_t) dst.buffer()->address(), begin, end});
    }
    return {std::move(program), shared_variables_t{reader, writer, cores}};
}

void MoeSlotCombineDeviceOperation::ProgramFactory::override_runtime_arguments(
        cached_program_t & cached_program, const operation_attributes_t &, const tensor_args_t & args, tensor_return_value_t & dst) {
    for (const CoreCoord & core : cached_program.shared_variables.cores) {
        auto & r = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.reader, core);
        r[0] = (uint32_t) args.rows.buffer()->address();
        r[1] = (uint32_t) args.weights.buffer()->address();
        if (args.table.has_value()) {
            r[2] = (uint32_t) args.table->buffer()->address();
            r[3] = (uint32_t) args.index->buffer()->address();
        }
        auto & w = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.writer, core);
        w[0] = (uint32_t) dst.buffer()->address();
    }
}

} // namespace

const char * ttggml::moe_slot_combine_refusal(const ttnn::Tensor & rows, const ttnn::Tensor & weights,
                                              const std::optional<moe_slot_factor> & factor, uint32_t k) {
    for (const ttnn::Tensor * t : {&rows, &weights}) {
        if (t->storage_type() != ttnn::StorageType::DEVICE || t->buffer() == nullptr || t->is_sharded() ||
            t->layout() != Layout::TILE || (t->dtype() != DataType::FLOAT32 && t->dtype() != DataType::BFLOAT16)) {
            return "the rows and the weights are interleaved FLOAT32 or BFLOAT16 TILE tensors on the device";
        }
    }
    const ttnn::Shape rs = rows.logical_shape();
    if (rows_slab(rows, k)) {
        if (rs[3] % side != 0 || rows.buffer()->num_pages() != k * (rs[3] / side)) {
            return "the slab rows are not k tile rows of whole tiles";
        }
    } else if (k == 0 || k > side || rs.rank() != 4 || rs[0] != 1 || rs[1] != 1 || rs[2] != k || rs[3] % side != 0 ||
               rows.buffer()->num_pages() != rs[3] / side) {
        return "the rows are not one tile row of k <= 32 rows, nor k slab tile rows";
    }
    bool column = false;
    if (!vector_of(weights.logical_shape(), k, column) || weights.buffer()->num_pages() != 1) {
        return "the weights are not one tile of k values";
    }
    if (factor.has_value()) {
        if (const char * reason = slot_gather_refusal(factor->table, factor->index, k)) {
            return reason;
        }
    }
    return nullptr;
}

ttnn::Tensor ttggml::moe_slot_combine(const ttnn::Tensor & rows, const ttnn::Tensor & weights,
                                      const std::optional<moe_slot_factor> & factor, uint32_t k, DataType dtype) {
    MoeSlotCombineDeviceOperation::operation_attributes_t attrs{dtype, k};
    std::optional<ttnn::Tensor> table, index;
    if (factor.has_value()) {
        table = factor->table;
        index = factor->index;
    }
    return ttnn::device_operation::launch<MoeSlotCombineDeviceOperation>(
        attrs, MoeSlotCombineDeviceOperation::tensor_args_t{rows, weights, table, index});
}
