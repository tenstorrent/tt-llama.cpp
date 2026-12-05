// SPDX-License-Identifier: MIT

#include "moe_rows_wsum.hpp"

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
#include "utils.hpp"

using namespace tt::tt_metal;

namespace {

constexpr uint32_t side = 32;
// Scratch beyond a circular buffer, so a kernel can start its region at a 64 B boundary.
constexpr uint32_t alignment_slack = 64;
// The widest column block a core takes: k blocks of it are held tiled at once.
constexpr uint32_t max_block_tiles = 4;
constexpr uint32_t max_held_tiles = 32;
// GGML_METALIUM_MOE_WSUM_BATCH: a unit's reads go out under one barrier, two units buffered (k + term tiles + 1 DRAM
// round trips in series a unit become one).
static const bool g_batch = ggml_metalium_env_flag("GGML_METALIUM_MOE_WSUM_BATCH", false);
// GGML_METALIUM_MOE_WSUM_DECODE_BATCH (on by default, =0 turns it off): a core of one small unit (k x block tiles <= 32,
// decode) takes the batched reader whatever GGML_METALIUM_MOE_WSUM_BATCH says.
static const bool g_decode_batch = ggml_metalium_env_flag("GGML_METALIUM_MOE_WSUM_DECODE_BATCH", true);
// GGML_METALIUM_MOE_WSUM_BLOCK=<tiles> (tuning): column blocks of that many tiles where they divide the width and k of them
// fit 128 held tiles, in place of the widest block that still gives every core a unit (wider blocks: longer row reads).
static const uint32_t g_block = static_cast<uint32_t>(ggml_metalium_env_int("GGML_METALIUM_MOE_WSUM_BLOCK", 0, 0, 64));
// GGML_METALIUM_MOE_WSUM_WIDE (on by default, =0 turns it off): the widest block up to wide_block_tiles (k of them at most
// wide_held_tiles) that still leaves half the grid a unit. A unit reads its rows in segments of 64 B a block tile, and short
// segments are what bound the reads (R=512, Qwen3-30B-A3B: 4-tile blocks 136 µs, 8 83 µs, 16 66 µs); decode keeps its
// one-tile blocks on 64 cores.
static const bool g_wide = ggml_metalium_env_flag("GGML_METALIUM_MOE_WSUM_WIDE", true);
constexpr uint32_t wide_block_tiles = 16;
constexpr uint32_t wide_held_tiles = 128;

struct MoeRowsWsumDeviceOperation {
    struct operation_attributes_t {
        DataType dtype;
        uint32_t row_tokens = 0, row_slots = 0;  // routed: the table's byte offsets
    };

    struct tensor_args_t {
        const ttnn::Tensor & rows;
        const ttnn::Tensor & coefficients;
        std::optional<ttnn::Tensor> term;
        std::optional<ttnn::Tensor> table;  // routed rows (moe_rows_routing)
    };

    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = ttnn::Tensor;

    // The split: column blocks of `block` tiles, `units` (token tile row, column block) items, `per_core` a core.
    struct split_t {
        uint32_t tokens, k, width_tiles, token_rows, block, units, cores, per_core;
        bool batch;
    };

    static split_t split_of(const tensor_args_t & args) {
        split_t s{};
        const auto c = args.coefficients.logical_shape();
        s.tokens = c[2];
        s.k = c[3];
        s.width_tiles = args.rows.logical_shape()[-1] / side;
        s.token_rows = (s.tokens + side - 1) / side;
        const CoreCoord grid = args.rows.device()->compute_with_storage_grid_size();
        const uint32_t grid_cores = grid.x * grid.y;
        const uint32_t cap = std::max(1u, std::min(max_block_tiles, max_held_tiles / s.k));
        // the widest block that still gives every core an item, else one tile
        s.block = 1;
        for (uint32_t w = cap; w > 1; --w) {
            if (s.width_tiles % w == 0 && s.token_rows * (s.width_tiles / w) >= grid_cores) {
                s.block = w;
                break;
            }
        }
        if (g_wide) {
            for (uint32_t w = wide_block_tiles; w > s.block; w /= 2) {
                if (s.width_tiles % w == 0 && s.k * w <= wide_held_tiles && 2 * s.token_rows * (s.width_tiles / w) >= grid_cores) {
                    s.block = w;
                    break;
                }
            }
        }
        if (g_block != 0 && s.width_tiles % g_block == 0 && s.k * g_block <= 128) {
            s.block = g_block;
        }
        s.units = s.token_rows * (s.width_tiles / s.block);
        s.cores = std::min(s.units, grid_cores);
        s.per_core = (s.units + s.cores - 1) / s.cores;
        s.cores = (s.units + s.per_core - 1) / s.per_core;
        s.batch = g_batch || (g_decode_batch && s.per_core == 1 && s.k * s.block <= max_held_tiles);
        return s;
    }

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

    static void check_interleaved(const ttnn::Tensor & t, Layout layout, const char * what) {
        TT_FATAL(t.storage_type() == ttnn::StorageType::DEVICE && t.buffer() != nullptr, "moe_rows_wsum: {} must be on the device", what);
        TT_FATAL(t.layout() == layout && !t.is_sharded(), "moe_rows_wsum: {} must be an interleaved {} tensor", what, layout);
    }

    static void validate_on_program_cache_miss(const operation_attributes_t & attrs, const tensor_args_t & args) {
        check_interleaved(args.rows, Layout::ROW_MAJOR, "the rows");
        check_interleaved(args.coefficients, Layout::TILE, "the coefficients");
        TT_FATAL(args.rows.dtype() == DataType::BFLOAT16 && args.coefficients.dtype() == DataType::FLOAT32,
                 "moe_rows_wsum: BFLOAT16 rows and FLOAT32 coefficients (got {} and {})", args.rows.dtype(),
                 args.coefficients.dtype());
        const auto c = args.coefficients.logical_shape();
        TT_FATAL(c.rank() == 4 && c[0] == 1 && c[1] == 1 && c[2] >= 1 && c[3] >= 1 && c[3] <= side,
                 "moe_rows_wsum: the coefficients {} are not [1, 1, T, k <= 32]", c);
        const uint32_t width = args.rows.logical_shape()[-1];
        if (args.table.has_value()) {
            check_interleaved(*args.table, Layout::ROW_MAJOR, "the routing table");
            TT_FATAL(args.table->buffer()->num_pages() == 1 && attrs.row_tokens % 2 == 0 && attrs.row_slots % 2 == 0 &&
                     attrs.row_slots + 2ull * c[2] * c[3] <= args.table->buffer()->page_size(),
                     "moe_rows_wsum: the routing table is not one page holding the routed rows' tokens and slots");
            TT_FATAL(c[2] * c[3] <= 0xFFFFu, "moe_rows_wsum: {} routed rows, more than u16 rows", c[2] * c[3]);
        }
        TT_FATAL(width % side == 0 && args.rows.logical_shape().volume() == static_cast<uint64_t>(c[2]) * c[3] * width &&
                 args.rows.buffer()->page_size() == width * 2 && args.rows.buffer()->num_pages() == c[2] * c[3],
                 "moe_rows_wsum: the rows {} are not the k x T rows of the coefficients {}, one page a row", args.rows.logical_shape(), c);
        TT_FATAL(attrs.dtype == DataType::FLOAT32 || attrs.dtype == DataType::BFLOAT16, "moe_rows_wsum: output dtype {}", attrs.dtype);
        if (args.term.has_value()) {
            check_interleaved(*args.term, Layout::TILE, "the term");
            TT_FATAL(args.term->dtype() == DataType::FLOAT32 || args.term->dtype() == DataType::BFLOAT16,
                     "moe_rows_wsum: the term is FLOAT32 or BFLOAT16 (got {})", args.term->dtype());
            TT_FATAL(args.term->logical_shape() == ttnn::Shape({1, 1, c[2], width}),
                     "moe_rows_wsum: the term {} is not [1, 1, {}, {}]", args.term->logical_shape(), c[2], width);
        }
    }

    static void validate_on_program_cache_hit(const operation_attributes_t & attrs, const tensor_args_t & args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t & attrs, const tensor_args_t & args) {
        const MemoryConfig dram{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        return TensorSpec(ttnn::Shape({1, 1, args.coefficients.logical_shape()[2], args.rows.logical_shape()[-1]}),
                          TensorLayout(attrs.dtype, PageConfig(Layout::TILE), dram));
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t & attrs, const tensor_args_t & args) {
        return ttnn::create_device_tensor(compute_output_specs(attrs, args), args.rows.device());
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t & attrs, const tensor_args_t & args) {
        return ttsl::hash::hash_objects_with_default_seed(
            ttsl::hash::type_hash<MoeRowsWsumDeviceOperation>, static_cast<uint32_t>(attrs.dtype), args.rows.tensor_spec(),
            args.coefficients.tensor_spec(), args.term.has_value(),
            args.term.has_value() ? static_cast<uint32_t>(args.term->dtype()) : 0xFFFFFFFFu, args.table.has_value(),
            attrs.row_tokens, attrs.row_slots);
    }
};

MoeRowsWsumDeviceOperation::ProgramFactory::cached_program_t MoeRowsWsumDeviceOperation::ProgramFactory::create(
        const operation_attributes_t & attrs, const tensor_args_t & args, tensor_return_value_t & dst) {
    Program program = CreateProgram();
    IDevice * device = args.rows.device();
    const split_t s = split_of(args);
    const CoreRangeSet all = num_cores_to_corerangeset(s.cores, device->compute_with_storage_grid_size(), /*row_wise=*/true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all, s.cores, /*row_wise=*/true);

    const bool term = args.term.has_value();
    const tt::DataFormat rows_format = tt::DataFormat::Float16_b;
    const tt::DataFormat out_format = datatype_to_dataformat_converter(attrs.dtype);
    const tt::DataFormat term_format = term ? datatype_to_dataformat_converter(args.term->dtype()) : rows_format;
    const uint32_t rows_tile = tt::tile_size(rows_format), coef_tile = tt::tile_size(tt::DataFormat::Float32);
    // c_0 the gathered row-major blocks (two; 2 k with batch), c_1 a unit's k tiled blocks, c_2 the k diagonal coefficient tiles,
    // c_3 the coefficients' tile row (reader scratch), c_4 the term tiles, c_16 the output tiles
    MakeCircularBuffer(program, all, tt::CBIndex::c_0, (s.batch ? 2 * s.k : 2) * s.block * rows_tile, rows_tile, rows_format);
    MakeCircularBuffer(program, all, tt::CBIndex::c_1, s.k * s.block * rows_tile, rows_tile, rows_format);
    MakeCircularBuffer(program, all, tt::CBIndex::c_2, s.k * coef_tile, coef_tile, tt::DataFormat::Float32);
    MakeCircularBuffer(program, all, tt::CBIndex::c_3, coef_tile + alignment_slack, coef_tile + alignment_slack, tt::DataFormat::Float32);
    if (term) {
        MakeCircularBuffer(program, all, tt::CBIndex::c_4, (s.batch ? 2 * s.block : 2) * tt::tile_size(term_format), tt::tile_size(term_format), term_format);
    }
    const bool routed = args.table.has_value();
    if (routed) {
        // [row tokens][row slots] at 64 B boundaries with 64 B of slack each, then the rows of a token tile row
        const uint32_t part = ((s.tokens * s.k * 2 + 63) & ~63u) + 64;
        const uint32_t bytes = 2 * part + ((side * s.k * 2 + 63) & ~63u) + alignment_slack;
        MakeCircularBuffer(program, all, tt::CBIndex::c_5, bytes, bytes, tt::DataFormat::UInt16);
    }
    MakeCircularBuffer(program, all, tt::CBIndex::c_16, 2 * tt::tile_size(out_format), tt::tile_size(out_format), out_format);

    std::vector<uint32_t> reader_args;
    TensorAccessorArgs(*args.rows.buffer()).append_to(reader_args);
    TensorAccessorArgs(*args.coefficients.buffer()).append_to(reader_args);
    TensorAccessorArgs(*(term ? args.term->buffer() : args.coefficients.buffer())).append_to(reader_args);
    TensorAccessorArgs(*(routed ? args.table->buffer() : args.coefficients.buffer())).append_to(reader_args);
    const std::unordered_map<std::string, uint32_t> shape_args = {
        {"k", s.k}, {"block_tiles", s.block}, {"width_tiles", s.width_tiles}, {"term", term ? 1u : 0u},
        {"batch", s.batch ? 1u : 0u}, {"routed", routed ? 1u : 0u}};
    const KernelHandle reader = CreateMetaliumKernel(program, "moe_rows_wsum_reader", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_args, .defines = {},
        .named_compile_args = shape_args, .compiler_include_paths = {}});
    std::vector<uint32_t> writer_args;
    TensorAccessorArgs(*dst.buffer()).append_to(writer_args);
    const KernelHandle writer = CreateMetaliumKernel(program, "moe_rows_wsum_writer", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_args, .defines = {},
        .named_compile_args = shape_args, .compiler_include_paths = {}});
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (term && term_format == tt::DataFormat::Float32) {
        unpack_to_dest[tt::CBIndex::c_4] = UnpackToDestMode::UnpackToDestFp32;
    }
    const KernelHandle compute = CreateMetaliumKernel(program, "moe_rows_wsum_compute", all, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .compile_args = {}, .defines = {}, .named_compile_args = shape_args, .compiler_include_paths = {}});

    for (uint32_t i = 0; i < cores.size(); i++) {
        const uint32_t begin = std::min(i * s.per_core, s.units), end = std::min(begin + s.per_core, s.units);
        SetRuntimeArgs(program, reader, cores[i], std::vector<uint32_t>{
            (uint32_t) args.rows.buffer()->address(), (uint32_t) args.coefficients.buffer()->address(),
            (uint32_t) (term ? args.term->buffer() : args.coefficients.buffer())->address(), begin, end, s.tokens,
            routed ? (uint32_t) args.table->buffer()->address() : 0u, attrs.row_tokens, attrs.row_slots, s.tokens * s.k});
        SetRuntimeArgs(program, compute, cores[i], std::vector<uint32_t>{begin, end});
        SetRuntimeArgs(program, writer, cores[i], std::vector<uint32_t>{(uint32_t) dst.buffer()->address(), begin, end});
    }
    return {std::move(program), shared_variables_t{reader, writer, cores}};
}

void MoeRowsWsumDeviceOperation::ProgramFactory::override_runtime_arguments(
        cached_program_t & cached_program, const operation_attributes_t &, const tensor_args_t & args, tensor_return_value_t & dst) {
    const bool term = args.term.has_value();
    for (const CoreCoord & core : cached_program.shared_variables.cores) {
        auto & reader_args = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.reader, core);
        reader_args[0] = (uint32_t) args.rows.buffer()->address();
        reader_args[1] = (uint32_t) args.coefficients.buffer()->address();
        reader_args[2] = (uint32_t) (term ? args.term->buffer() : args.coefficients.buffer())->address();
        if (args.table.has_value()) {
            reader_args[6] = (uint32_t) args.table->buffer()->address();
        }
        auto & writer_args = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.writer, core);
        writer_args[0] = (uint32_t) dst.buffer()->address();
    }
}

} // namespace

ttnn::Tensor ttggml::moe_rows_wsum(const ttnn::Tensor & rows, const ttnn::Tensor & coefficients, const std::optional<ttnn::Tensor> & term,
                                   DataType dtype, const std::optional<moe_rows_routing> & routing) {
    MoeRowsWsumDeviceOperation::operation_attributes_t attrs{dtype};
    std::optional<ttnn::Tensor> table;
    if (routing) {
        attrs.row_tokens = routing->row_tokens;
        attrs.row_slots = routing->row_slots;
        table = routing->table;
    }
    return ttnn::device_operation::launch<MoeRowsWsumDeviceOperation>(attrs,
                                                                      MoeRowsWsumDeviceOperation::tensor_args_t{rows, coefficients, term, table});
}
