// SPDX-License-Identifier: MIT

#include "expert_groups.hpp"

#include <algorithm>
#include <variant>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/types.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace {

// Scratch beyond a circular buffer's size, so the kernels can start their buffers at a 64 B boundary (must match
// compute-policy.hpp ggml_metalium_mul_mat_id_groups_l1_slack).
constexpr uint32_t alignment_slack = 64;

uint32_t align64(uint32_t bytes) { return (bytes + 63) / 64 * 64; }

// The first `cores` cores of the grid, row-major, core i the pairs [i pairs_per_core, (i + 1) pairs_per_core).
struct pair_cores {
    tt::tt_metal::CoreRangeSet all;
    std::vector<CoreCoord> cores;

    pair_cores(IDevice * device, uint32_t count)
        : all(tt::tt_metal::num_cores_to_corerangeset(count, device->compute_with_storage_grid_size(), /*row_wise=*/true)),
          cores(tt::tt_metal::corerange_to_cores(all, count, /*row_wise=*/true)) {}
};

void check_device_interleaved(const ttnn::Tensor & t, Layout layout, const char * what) {
    TT_FATAL(t.storage_type() == ttnn::StorageType::DEVICE && t.buffer() != nullptr, "expert groups: {} must be on the device", what);
    TT_FATAL(t.layout() == layout && !t.is_sharded() && t.buffer()->is_dram(),
             "expert groups: {} must be a DRAM interleaved {} tensor", what, layout);
}

struct ExpertGroupsPlanDeviceOperation {
    struct operation_attributes_t {
        uint32_t experts = 0;
        uint32_t calls = 0;
        uint32_t per_call = 0;
        uint32_t cores = 0;
        uint32_t pairs_per_core = 0;
        uint32_t map_rows_per_core = 0;   // nonzero: the map of each group row's pair too, core i that many rows from i of them
        uint32_t height = 1;              // groups an A batch: one stick entry every `height` groups
    };

    struct tensor_args_t {
        const ttnn::Tensor & picks;
    };

    using spec_return_value_t = std::vector<TensorSpec>;
    using tensor_return_value_t = std::vector<ttnn::Tensor>;

    struct ProgramFactory {
        struct shared_variables_t {
            KernelHandle dm;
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
        check_device_interleaved(args.picks, Layout::TILE, "the ids");
        TT_FATAL(args.picks.dtype() == DataType::UINT16, "expert groups: the ids must be UINT16 (got {})", args.picks.dtype());
        const auto shape = args.picks.logical_shape();
        TT_FATAL(shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 && shape[2] >= 1 && shape[3] >= 1,
                 "expert groups: the ids must be [1, 1, T, k] (got {})", shape);
        const uint64_t pairs = static_cast<uint64_t>(shape[2]) * shape[3];
        TT_FATAL(attrs.experts >= 1 && attrs.experts <= 65536 && attrs.calls >= 1 && attrs.per_call >= 1 && attrs.height >= 1 &&
                 attrs.per_call % attrs.height == 0 && attrs.per_call / attrs.height <= attrs.experts &&
                 attrs.pairs_per_core % 16 == 0 && attrs.cores >= 1 &&
                 static_cast<uint64_t>(attrs.cores) * attrs.pairs_per_core >= pairs &&
                 static_cast<uint64_t>(attrs.cores - 1) * attrs.pairs_per_core < pairs,
                 "expert groups: the plan of {} pairs over {} experts, {} calls of {} groups of height {}, {} cores of {} pairs is not one",
                 pairs, attrs.experts, attrs.calls, attrs.per_call, attrs.height, attrs.cores, attrs.pairs_per_core);
        const uint64_t rows = static_cast<uint64_t>(attrs.calls) * attrs.per_call * tt::constants::TILE_HEIGHT;
        TT_FATAL(attrs.map_rows_per_core == 0 || (attrs.map_rows_per_core % 16 == 0 && pairs <= 65536 &&
                 static_cast<uint64_t>(attrs.cores) * attrs.map_rows_per_core >= rows),
                 "expert groups: {} cores of {} rows do not map the {} group rows of {} pairs", attrs.cores,
                 attrs.map_rows_per_core, rows, pairs);
    }

    static void validate_on_program_cache_hit(const operation_attributes_t & attrs, const tensor_args_t & args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t & attrs, const tensor_args_t & args) {
        const auto shape = args.picks.logical_shape();
        const MemoryConfig dram{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        spec_return_value_t specs{
            TensorSpec(ttnn::Shape({1, 1, 1, shape[2] * shape[3]}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), dram)),
            TensorSpec(ttnn::Shape({1, 1, attrs.calls, attrs.per_call / attrs.height}),
                       TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), dram))};
        if (attrs.map_rows_per_core != 0) {
            specs.emplace_back(ttnn::Shape({1, 1, 1, attrs.calls * attrs.per_call * tt::constants::TILE_HEIGHT}),
                               TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), dram));
        }
        return specs;
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t & attrs, const tensor_args_t & args) {
        tensor_return_value_t outputs;
        for (const TensorSpec & spec : compute_output_specs(attrs, args)) {
            outputs.push_back(ttnn::create_device_tensor(spec, args.picks.device()));
        }
        return outputs;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t & attrs, const tensor_args_t & args) {
        return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<ExpertGroupsPlanDeviceOperation>, attrs.experts,
                                                          attrs.calls, attrs.per_call, attrs.cores, attrs.pairs_per_core,
                                                          attrs.map_rows_per_core, attrs.height, args.picks.tensor_spec());
    }
};

ExpertGroupsPlanDeviceOperation::ProgramFactory::cached_program_t ExpertGroupsPlanDeviceOperation::ProgramFactory::create(
        const operation_attributes_t & attrs, const tensor_args_t & args, tensor_return_value_t & outputs) {
    Program program = CreateProgram();
    const ttnn::Tensor & picks = args.picks;
    const uint32_t tokens = picks.logical_shape()[2], k = picks.logical_shape()[3];
    const uint32_t row_tiles = picks.padded_shape()[3] / tt::constants::TILE_WIDTH;
    const uint32_t pairs = tokens * k;
    const pair_cores split(picks.device(), attrs.cores);
    const tt::tt_metal::CoreRangeSet & all = split.all;
    const std::vector<CoreCoord> & cores = split.cores;

    const uint32_t ids_bytes = row_tiles * tt::tile_size(tt::DataFormat::UInt16) + alignment_slack;
    MakeCircularBuffer(program, all, tt::CBIndex::c_0, ids_bytes, ids_bytes, tt::DataFormat::UInt16);
    const uint32_t counter_bytes = align64(8 * attrs.experts) + alignment_slack;
    MakeCircularBuffer(program, all, tt::CBIndex::c_1, counter_bytes, counter_bytes, tt::DataFormat::UInt32);
    const uint32_t rows_bytes = 4 * attrs.pairs_per_core + alignment_slack;
    MakeCircularBuffer(program, all, tt::CBIndex::c_2, rows_bytes, rows_bytes, tt::DataFormat::UInt32);
    const uint32_t sticks_bytes = attrs.calls * align64(2 * attrs.per_call) + alignment_slack;
    MakeCircularBuffer(program, all, tt::CBIndex::c_3, sticks_bytes, sticks_bytes, tt::DataFormat::UInt16);
    const bool map = attrs.map_rows_per_core != 0;
    const uint32_t rows = attrs.calls * attrs.per_call * tt::constants::TILE_HEIGHT;
    if (map) {
        const uint32_t ranks_bytes = 4 * pairs + alignment_slack;
        MakeCircularBuffer(program, all, tt::CBIndex::c_4, ranks_bytes, ranks_bytes, tt::DataFormat::UInt32);
        const uint32_t slice_bytes = 4 * attrs.map_rows_per_core + alignment_slack;
        MakeCircularBuffer(program, all, tt::CBIndex::c_5, slice_bytes, slice_bytes, tt::DataFormat::UInt32);
    }

    std::vector<uint32_t> compile_args{k, attrs.experts, row_tiles};
    TensorAccessorArgs(*picks.buffer()).append_to(compile_args);
    TensorAccessorArgs(*outputs[0].buffer()).append_to(compile_args);
    TensorAccessorArgs(*outputs[1].buffer()).append_to(compile_args);
    // the map's accessor in every program (the pair rows' in its place without a map): the kernel names it outside a
    // template, so its compile arguments must exist where the map branch is not taken too
    TensorAccessorArgs(*outputs[map ? 2 : 0].buffer()).append_to(compile_args);
    const KernelHandle dm = CreateMetaliumKernel(program, "expert_groups_plan_dm", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = compile_args,
        .defines = {}, .named_compile_args = {{"map", map ? 1u : 0u}}, .compiler_include_paths = {}});

    for (uint32_t i = 0; i < cores.size(); i++) {
        const uint32_t begin = std::min(i * attrs.pairs_per_core, pairs), end = std::min(begin + attrs.pairs_per_core, pairs);
        const uint32_t row_begin = std::min(i * attrs.map_rows_per_core, rows), row_end = std::min(row_begin + attrs.map_rows_per_core, rows);
        SetRuntimeArgs(program, dm, cores[i], std::vector<uint32_t>{
            (uint32_t) picks.buffer()->address(), (uint32_t) outputs[0].buffer()->address(), (uint32_t) outputs[1].buffer()->address(),
            begin, end, i == 0 ? 1u : 0u, (uint32_t) outputs[0].buffer()->aligned_page_size(),
            (uint32_t) outputs[1].buffer()->aligned_page_size(), tokens, attrs.calls, attrs.per_call,
            map ? (uint32_t) outputs[2].buffer()->address() : 0u, row_begin, row_end,
            map ? (uint32_t) outputs[2].buffer()->aligned_page_size() : 0u, attrs.height});
    }
    return {std::move(program), shared_variables_t{dm, cores}};
}

void ExpertGroupsPlanDeviceOperation::ProgramFactory::override_runtime_arguments(
        cached_program_t & cached_program, const operation_attributes_t &, const tensor_args_t & args, tensor_return_value_t & outputs) {
    for (const CoreCoord & core : cached_program.shared_variables.cores) {
        auto & runtime_args = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.dm, core);
        runtime_args[0] = (uint32_t) args.picks.buffer()->address();
        runtime_args[1] = (uint32_t) outputs[0].buffer()->address();
        runtime_args[2] = (uint32_t) outputs[1].buffer()->address();
        if (outputs.size() > 2) {
            runtime_args[11] = (uint32_t) outputs[2].buffer()->address();
        }
    }
}

struct ExpertRowsCopyDeviceOperation {
    struct operation_attributes_t {
        uint32_t first = 0;
        uint32_t count = 0;
        uint32_t cores = 0;
        uint32_t pairs_per_core = 0;
        uint32_t relay = 0;
    };

    struct tensor_args_t {
        const ttnn::Tensor & src;
        const ttnn::Tensor & pair_rows;
        const ttnn::Tensor & dst;
    };

    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = ttnn::Tensor;

    struct ProgramFactory {
        struct shared_variables_t {
            KernelHandle dm;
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
        check_device_interleaved(args.src, Layout::ROW_MAJOR, "the source rows");
        check_device_interleaved(args.dst, Layout::ROW_MAJOR, "the destination rows");
        check_device_interleaved(args.pair_rows, Layout::ROW_MAJOR, "the pair rows");
        TT_FATAL(args.pair_rows.dtype() == DataType::UINT32 && args.pair_rows.buffer()->num_pages() == 1,
                 "expert groups: the pair rows must be one UINT32 page");
        TT_FATAL(args.src.dtype() == args.dst.dtype() && args.src.buffer()->page_size() == args.dst.buffer()->page_size() &&
                 args.src.buffer()->aligned_page_size() == args.dst.buffer()->aligned_page_size(),
                 "expert groups: the source and destination rows differ ({} {} B, {} {} B)", args.src.dtype(),
                 args.src.buffer()->page_size(), args.dst.dtype(), args.dst.buffer()->page_size());
        const uint64_t pairs = args.pair_rows.logical_shape().volume();
        const uint64_t src_rows = args.src.buffer()->num_pages(), dst_rows = args.dst.buffer()->num_pages();
        TT_FATAL(attrs.count >= 1 && attrs.relay >= 1 && attrs.pairs_per_core % 16 == 0 && attrs.cores >= 1 &&
                 static_cast<uint64_t>(attrs.cores) * attrs.pairs_per_core >= pairs &&
                 static_cast<uint64_t>(attrs.cores - 1) * attrs.pairs_per_core < pairs &&
                 attrs.count <= src_rows && pairs <= dst_rows,
                 "expert groups: {} pairs, rows [{}, {} + {}) do not fit {} source and {} destination rows",
                 pairs, attrs.first, attrs.first, attrs.count, src_rows, dst_rows);
    }

    static void validate_on_program_cache_hit(const operation_attributes_t & attrs, const tensor_args_t & args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t &, const tensor_args_t & args) {
        return args.dst.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t &, const tensor_args_t & args) {
        return args.dst;
    }

    // first and count are runtime arguments: a node's calls share one program.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t & attrs, const tensor_args_t & args) {
        return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<ExpertRowsCopyDeviceOperation>,
                                                          attrs.cores, attrs.pairs_per_core, attrs.relay, args.src.tensor_spec(),
                                                          args.pair_rows.tensor_spec(), args.dst.tensor_spec());
    }
};

ExpertRowsCopyDeviceOperation::ProgramFactory::cached_program_t ExpertRowsCopyDeviceOperation::ProgramFactory::create(
        const operation_attributes_t & attrs, const tensor_args_t & args, tensor_return_value_t & dst) {
    Program program = CreateProgram();
    IDevice * device = args.src.device();
    const uint32_t pairs = static_cast<uint32_t>(args.pair_rows.logical_shape().volume());
    const uint32_t row_bytes = static_cast<uint32_t>(args.src.buffer()->aligned_page_size());
    const pair_cores split(device, attrs.cores);
    const tt::tt_metal::CoreRangeSet & all = split.all;
    const std::vector<CoreCoord> & cores = split.cores;

    const uint32_t rows_bytes = 4 * attrs.pairs_per_core + alignment_slack;
    const uint32_t relay_bytes = 2 * attrs.relay * row_bytes + alignment_slack;
    MakeCircularBuffer(program, all, tt::CBIndex::c_0, relay_bytes, relay_bytes, tt::DataFormat::UInt32);
    MakeCircularBuffer(program, all, tt::CBIndex::c_1, rows_bytes, rows_bytes, tt::DataFormat::UInt32);

    std::vector<uint32_t> compile_args{attrs.relay};
    TensorAccessorArgs(*args.src.buffer()).append_to(compile_args);
    TensorAccessorArgs(*args.pair_rows.buffer()).append_to(compile_args);
    TensorAccessorArgs(*dst.buffer()).append_to(compile_args);
    const KernelHandle dm = CreateMetaliumKernel(program, "expert_groups_rows_dm", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = compile_args,
        .defines = {}, .named_compile_args = {}, .compiler_include_paths = {}});

    for (uint32_t i = 0; i < cores.size(); i++) {
        const uint32_t begin = std::min(i * attrs.pairs_per_core, pairs), end = std::min(begin + attrs.pairs_per_core, pairs);
        SetRuntimeArgs(program, dm, cores[i], std::vector<uint32_t>{
            (uint32_t) args.src.buffer()->address(), (uint32_t) args.pair_rows.buffer()->address(), (uint32_t) dst.buffer()->address(),
            row_bytes, attrs.first, attrs.count, begin, end, (uint32_t) args.pair_rows.buffer()->aligned_page_size()});
    }
    return {std::move(program), shared_variables_t{dm, cores}};
}

void ExpertRowsCopyDeviceOperation::ProgramFactory::override_runtime_arguments(
        cached_program_t & cached_program, const operation_attributes_t & attrs, const tensor_args_t & args, tensor_return_value_t & dst) {
    for (const CoreCoord & core : cached_program.shared_variables.cores) {
        auto & runtime_args = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.dm, core);
        runtime_args[0] = (uint32_t) args.src.buffer()->address();
        runtime_args[1] = (uint32_t) args.pair_rows.buffer()->address();
        runtime_args[2] = (uint32_t) dst.buffer()->address();
        runtime_args[4] = attrs.first;
        runtime_args[5] = attrs.count;
    }
}

struct ExpertRowsTilizeDeviceOperation {
    struct operation_attributes_t {
        ttggml::expert_rows_tilize_mode mode = ttggml::expert_rows_tilize_mode::gather;
        uint32_t divisor = 1;
        uint32_t first = 0;
        uint32_t bound = 0;
        ttnn::Shape shape;
        uint32_t cores = 0;
        uint32_t items_per_core = 0;
        uint32_t block_tiles = 0;
        uint32_t buffers = 0;
        ttggml::expert_rows_tilize_program program = ttggml::expert_rows_tilize_program::scan;
    };

    struct tensor_args_t {
        const ttnn::Tensor & src;
        const ttnn::Tensor & pair_rows;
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

    static uint32_t rows_of(const ttnn::Shape & shape) { return shape[0] * shape[1] * shape[2]; }

    static void validate_on_program_cache_miss(const operation_attributes_t & attrs, const tensor_args_t & args) {
        check_device_interleaved(args.src, Layout::ROW_MAJOR, "the source rows");
        TT_FATAL(args.src.dtype() == DataType::BFLOAT16 || args.src.dtype() == DataType::FLOAT32,
                 "expert groups: the tiled rows must be BFLOAT16 or FLOAT32 (got {})", args.src.dtype());
        const uint32_t width = args.src.logical_shape()[-1];
        TT_FATAL(attrs.shape.rank() == 4 && attrs.shape[3] == width && width % tt::constants::TILE_WIDTH == 0 &&
                 rows_of(attrs.shape) % tt::constants::TILE_HEIGHT == 0 && rows_of(attrs.shape) > 0,
                 "expert groups: {} cannot hold tiles of the {}-wide rows", attrs.shape, width);
        TT_FATAL(args.src.buffer()->page_size() == width * args.src.element_size(),
                 "expert groups: the source rows must be one page a row");
        if (attrs.mode == ttggml::expert_rows_tilize_mode::gather &&
            attrs.program == ttggml::expert_rows_tilize_program::map) {
            check_device_interleaved(args.pair_rows, Layout::ROW_MAJOR, "the map of pairs");
            TT_FATAL(args.pair_rows.dtype() == DataType::UINT32 && args.pair_rows.buffer()->num_pages() == 1 &&
                     attrs.first % tt::constants::TILE_HEIGHT == 0 &&
                     args.pair_rows.logical_shape().volume() >= static_cast<uint64_t>(attrs.first) + rows_of(attrs.shape) &&
                     (static_cast<uint64_t>(attrs.bound) + attrs.divisor - 1) / attrs.divisor <= args.src.buffer()->num_pages(),
                     "expert groups: the map must be one UINT32 page over the rows [{}, {} + {}) of {} pairs over the source rows",
                     attrs.first, attrs.first, rows_of(attrs.shape), attrs.bound);
        } else if (attrs.mode == ttggml::expert_rows_tilize_mode::gather) {
            check_device_interleaved(args.pair_rows, Layout::ROW_MAJOR, "the pair rows");
            TT_FATAL(args.pair_rows.dtype() == DataType::UINT32 && args.pair_rows.buffer()->num_pages() == 1 &&
                     args.pair_rows.logical_shape().volume() == attrs.bound &&
                     (static_cast<uint64_t>(attrs.bound) + attrs.divisor - 1) / attrs.divisor <= args.src.buffer()->num_pages(),
                     "expert groups: the pair rows must be one UINT32 page of {} pairs over the source rows", attrs.bound);
        } else {
            TT_FATAL(attrs.bound <= args.src.buffer()->num_pages(), "expert groups: {} rows past the {} source rows",
                     attrs.bound, args.src.buffer()->num_pages());
        }
        const uint32_t width_tiles = width / tt::constants::TILE_WIDTH;
        const uint64_t items = static_cast<uint64_t>(rows_of(attrs.shape) / tt::constants::TILE_HEIGHT) *
                               (attrs.block_tiles == 0 ? 0 : width_tiles / attrs.block_tiles);
        TT_FATAL(attrs.divisor >= 1 && attrs.block_tiles >= 1 && width_tiles % attrs.block_tiles == 0 && attrs.buffers >= 1 &&
                 attrs.cores >= 1 && attrs.items_per_core >= 1 && static_cast<uint64_t>(attrs.cores) * attrs.items_per_core >= items &&
                 static_cast<uint64_t>(attrs.cores - 1) * attrs.items_per_core < items,
                 "expert groups: {} items of {} tiles over {} cores of {} is not a split", items, attrs.block_tiles, attrs.cores,
                 attrs.items_per_core);
    }

    static void validate_on_program_cache_hit(const operation_attributes_t & attrs, const tensor_args_t & args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t & attrs, const tensor_args_t & args) {
        const MemoryConfig dram{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        return TensorSpec(attrs.shape, TensorLayout(args.src.dtype(), PageConfig(Layout::TILE), dram));
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t & attrs, const tensor_args_t & args) {
        return ttnn::create_device_tensor(compute_output_specs(attrs, args), args.src.device());
    }

    // first and bound are runtime arguments: a node's calls share one program.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t & attrs, const tensor_args_t & args) {
        return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<ExpertRowsTilizeDeviceOperation>,
                                                          static_cast<uint32_t>(attrs.mode), attrs.divisor, attrs.shape,
                                                          attrs.cores, attrs.items_per_core, attrs.block_tiles, attrs.buffers,
                                                          static_cast<uint32_t>(attrs.program), args.src.tensor_spec(),
                                                          args.pair_rows.tensor_spec());
    }
};

ExpertRowsTilizeDeviceOperation::ProgramFactory::cached_program_t ExpertRowsTilizeDeviceOperation::ProgramFactory::create(
        const operation_attributes_t & attrs, const tensor_args_t & args, tensor_return_value_t & dst) {
    Program program = CreateProgram();
    IDevice * device = args.src.device();
    const bool fp32 = args.src.dtype() == DataType::FLOAT32;
    const tt::DataFormat format = fp32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const uint32_t tile_bytes = tt::tile_size(format);
    const uint32_t width_tiles = attrs.shape[3] / tt::constants::TILE_WIDTH;
    const uint32_t items = rows_of(attrs.shape) / tt::constants::TILE_HEIGHT * (width_tiles / attrs.block_tiles);
    const pair_cores split(device, attrs.cores);
    const tt::tt_metal::CoreRangeSet & all = split.all;
    const std::vector<CoreCoord> & cores = split.cores;

    const uint32_t block_bytes = attrs.buffers * attrs.block_tiles * tile_bytes;
    MakeCircularBuffer(program, all, tt::CBIndex::c_0, block_bytes, tile_bytes, format);
    MakeCircularBuffer(program, all, tt::CBIndex::c_16, block_bytes, tile_bytes, format);
    const uint32_t inverse_bytes = (attrs.items_per_core + 1) * tt::constants::TILE_HEIGHT * 4 + alignment_slack;
    MakeCircularBuffer(program, all, tt::CBIndex::c_2, inverse_bytes, inverse_bytes, tt::DataFormat::UInt32);
    const bool map = attrs.program == ttggml::expert_rows_tilize_program::map;
    if (!map) {
        const uint32_t chunk_bytes = 1024 + alignment_slack;
        MakeCircularBuffer(program, all, tt::CBIndex::c_3, chunk_bytes, chunk_bytes, tt::DataFormat::UInt32);
    }

    std::vector<uint32_t> reader_args;
    TensorAccessorArgs(*args.src.buffer()).append_to(reader_args);
    TensorAccessorArgs(*args.pair_rows.buffer()).append_to(reader_args);
    const KernelHandle reader = CreateMetaliumKernel(program, "expert_rows_tilize_reader", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_args,
        .defines = {},
        .named_compile_args = {{"mode", static_cast<uint32_t>(attrs.mode)}, {"divisor", attrs.divisor},
                               {"block_tiles", attrs.block_tiles}, {"width_tiles", width_tiles},
                               {"row_unit", tt::constants::TILE_WIDTH * static_cast<uint32_t>(args.src.element_size())},
                               {"map", map ? 1u : 0u}},
        .compiler_include_paths = {}});
    std::vector<uint32_t> writer_args;
    TensorAccessorArgs(*dst.buffer()).append_to(writer_args);
    const KernelHandle writer = CreateMetaliumKernel(program, "expert_rows_tilize_writer", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_args,
        .defines = {}, .named_compile_args = {{"block_tiles", attrs.block_tiles}, {"width_tiles", width_tiles},
                                              {"flush", map ? 1u : 0u}},
        .compiler_include_paths = {}});
    std::vector<tt::tt_metal::UnpackToDestMode>
        unpack_to_dest(NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
    if (fp32) {
        unpack_to_dest[tt::CBIndex::c_0] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    }
    const KernelHandle compute = CreateMetaliumKernel(program, "expert_rows_tilize_compute", all, ComputeConfig{
        .fp32_dest_acc_en = fp32, .unpack_to_dest_mode = unpack_to_dest, .compile_args = {}, .defines = {},
        .named_compile_args = {{"block_tiles", attrs.block_tiles}}, .compiler_include_paths = {}});

    for (uint32_t i = 0; i < cores.size(); i++) {
        const uint32_t begin = std::min(i * attrs.items_per_core, items), end = std::min(begin + attrs.items_per_core, items);
        SetRuntimeArgs(program, reader, cores[i], std::vector<uint32_t>{
            (uint32_t) args.src.buffer()->address(), (uint32_t) args.pair_rows.buffer()->address(), begin, end, attrs.first,
            attrs.bound, (uint32_t) args.src.buffer()->aligned_page_size(), (uint32_t) args.pair_rows.buffer()->aligned_page_size()});
        SetRuntimeArgs(program, compute, cores[i], std::vector<uint32_t>{end - begin});
        SetRuntimeArgs(program, writer, cores[i], std::vector<uint32_t>{(uint32_t) dst.buffer()->address(), begin, end});
    }
    return {std::move(program), shared_variables_t{reader, writer, cores}};
}

void ExpertRowsTilizeDeviceOperation::ProgramFactory::override_runtime_arguments(
        cached_program_t & cached_program, const operation_attributes_t & attrs, const tensor_args_t & args, tensor_return_value_t & dst) {
    for (const CoreCoord & core : cached_program.shared_variables.cores) {
        auto & reader_args = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.reader, core);
        reader_args[0] = (uint32_t) args.src.buffer()->address();
        reader_args[1] = (uint32_t) args.pair_rows.buffer()->address();
        reader_args[4] = attrs.first;
        reader_args[5] = attrs.bound;
        auto & writer_args = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.writer, core);
        writer_args[0] = (uint32_t) dst.buffer()->address();
    }
}

} // namespace

std::vector<ttnn::Tensor> ttggml::plan_expert_groups(const ttnn::Tensor & picks, uint32_t experts, uint32_t calls, uint32_t per_call,
                                                     uint32_t cores, uint32_t pairs_per_core, uint32_t map_rows_per_core,
                                                     uint32_t height) {
    return ttnn::device_operation::launch<ExpertGroupsPlanDeviceOperation>(
        ExpertGroupsPlanDeviceOperation::operation_attributes_t{experts, calls, per_call, cores, pairs_per_core, map_rows_per_core,
                                                                height},
        ExpertGroupsPlanDeviceOperation::tensor_args_t{picks});
}

ttnn::Tensor ttggml::copy_expert_rows(const ttnn::Tensor & src, const ttnn::Tensor & pair_rows, const ttnn::Tensor & dst,
                                      uint32_t first, uint32_t count, uint32_t cores, uint32_t pairs_per_core, uint32_t relay) {
    return ttnn::device_operation::launch<ExpertRowsCopyDeviceOperation>(
        ExpertRowsCopyDeviceOperation::operation_attributes_t{first, count, cores, pairs_per_core, relay},
        ExpertRowsCopyDeviceOperation::tensor_args_t{src, pair_rows, dst});
}

ttnn::Tensor ttggml::tilize_expert_rows(const ttnn::Tensor & src, const ttnn::Tensor & pair_rows, expert_rows_tilize_mode mode,
                                        uint32_t divisor, uint32_t first, uint32_t bound, const ttnn::Shape & shape, uint32_t cores,
                                        uint32_t items_per_core, uint32_t block_tiles, uint32_t buffers,
                                        expert_rows_tilize_program program) {
    return ttnn::device_operation::launch<ExpertRowsTilizeDeviceOperation>(
        ExpertRowsTilizeDeviceOperation::operation_attributes_t{mode, divisor, first, bound, shape, cores, items_per_core,
                                                               block_tiles, buffers, program},
        ExpertRowsTilizeDeviceOperation::tensor_args_t{src, pair_rows});
}
