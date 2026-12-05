// SPDX-License-Identifier: MIT

#include "norm_row0.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <tuple>
#include <variant>
#include <vector>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/types.hpp"
#include "ggml-metalium-internal.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace {

constexpr uint32_t side = 32;
constexpr uint32_t slot_values = 16;    // a face row
constexpr uint32_t slot_stride = 64;    // packed face rows sit 64 B apart (DRAM reads keep their 64 B alignment)
constexpr uint32_t max_row_cores = 31;  // the partials go down rows 1 to 31 of one tile

// The row mode's rectangle: the most cores whose share of the row's tiles is at most GGML_METALIUM_NORM_ROW0_TILES
// (default 8) and divides it, as one rectangle of the grid.
struct row_split {
    uint32_t cols = 0;
    uint32_t rows = 0;
    uint32_t cores() const { return cols * rows; }
};

uint32_t slots_a_tile(DataType t) { return tt::tile_size(datatype_to_dataformat_converter(t)) / slot_stride; }

std::optional<row_split> row_split_for(uint32_t tiles, CoreCoord grid, uint32_t slots_per_tile) {
    static const uint32_t target = static_cast<uint32_t>(ggml_metalium_env_int("GGML_METALIUM_NORM_ROW0_TILES", 8, 1, 32));
    std::optional<row_split> best;
    for (uint32_t c = 1; c <= std::min(tiles, max_row_cores); c++) {
        if (tiles % c != 0 || tiles / c > slots_per_tile / 2) {
            continue;
        }
        for (uint32_t w = std::min<uint32_t>(c, grid.x); w >= 1; w--) {
            if (c % w == 0 && c / w <= grid.y) {
                const row_split s{w, c / w};
                const auto miss = [&](uint32_t n) { return std::abs(static_cast<int>(tiles / n) - static_cast<int>(target)); };
                if (!best.has_value() || miss(c) < miss(best->cores()) ||
                    (miss(c) == miss(best->cores()) && c < best->cores())) {
                    best = s;
                }
                break;
            }
        }
    }
    return best;
}

bool float_dtype(DataType t) { return t == DataType::BFLOAT16 || t == DataType::FLOAT32; }

struct NormRow0DeviceOperation {
    struct operation_attributes_t {
        ttggml::norm_row0_args args;
        MemoryConfig output_memory_config;
    };

    struct tensor_args_t {
        const ttnn::Tensor & x;
        const std::optional<ttnn::Tensor> & weight;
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

    static void validate_on_program_cache_miss(const operation_attributes_t & attrs, const tensor_args_t & t) {
        const char * reason = ttggml::norm_row0_refusal(t.x, t.weight.has_value() ? &*t.weight : nullptr, attrs.args,
                                                        attrs.output_memory_config);
        TT_FATAL(reason == nullptr, "norm_row0: {}", reason != nullptr ? reason : "");
    }

    static void validate_on_program_cache_hit(const operation_attributes_t & attrs, const tensor_args_t & t) {
        validate_on_program_cache_miss(attrs, t);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t & attrs, const tensor_args_t & t) {
        return TensorSpec(ttnn::Shape({1, 1, attrs.args.heads, attrs.args.head_dim}),
                          TensorLayout(t.x.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t & attrs, const tensor_args_t & t) {
        return ttnn::create_device_tensor(compute_output_specs(attrs, t), t.x.device());
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t & attrs, const tensor_args_t & t) {
        const ttggml::norm_row0_args & a = attrs.args;
        return ttsl::hash::hash_objects_with_default_seed(
            ttsl::hash::type_hash<NormRow0DeviceOperation>, a.heads, a.head_dim, a.head_offset, a.head_stride, std::bit_cast<uint32_t>(a.eps),
            std::bit_cast<uint32_t>(a.scale), t.x.tensor_spec(), t.weight.has_value() ? std::optional(t.weight->tensor_spec()) : std::nullopt,
            attrs.output_memory_config);
    }
};

NormRow0DeviceOperation::ProgramFactory::cached_program_t NormRow0DeviceOperation::ProgramFactory::create(
        const operation_attributes_t & attrs, const tensor_args_t & t, tensor_return_value_t & out) {
    const ttggml::norm_row0_args & a = attrs.args;
    Program program = CreateProgram();
    IDevice * device = t.x.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const bool row_mode = a.heads == 1;
    const uint32_t elem = t.x.dtype() == DataType::FLOAT32 ? 4 : 2;
    const tt::DataFormat x_format = datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat f32 = tt::DataFormat::Float32;
    const uint32_t tile_bytes = tt::tile_size(x_format), f32_bytes = tt::tile_size(f32);

    // the cores (row mode: one rectangle, core m holds slots [m n, (m + 1) n); head mode: core h holds head h)
    std::vector<CoreCoord> cores;
    CoreRangeSet all;
    uint32_t slots = 0;
    if (row_mode) {
        const row_split s = *row_split_for(a.head_dim / side, grid, slots_a_tile(t.x.dtype()));
        all = CoreRangeSet(CoreRange({0, 0}, {s.cols - 1, s.rows - 1}));
        cores = corerange_to_cores(all, s.cores(), /*row_wise=*/true);
        slots = a.head_dim / slot_values / s.cores();
    } else {
        all = num_cores_to_corerangeset(a.heads, grid, /*row_wise=*/true);
        cores = corerange_to_cores(all, a.heads, /*row_wise=*/true);
        slots = a.head_dim / slot_values;
    }
    const uint32_t n_cores = static_cast<uint32_t>(cores.size());
    const bool weighted = t.weight.has_value();

    MakeCircularBuffer(program, all, tt::CBIndex::c_0, tile_bytes, tile_bytes, x_format);   // x's face rows, packed
    if (weighted) {
        MakeCircularBuffer(program, all, tt::CBIndex::c_1, tile_bytes, tile_bytes, x_format);   // w's values, packed alike
    }
    MakeCircularBuffer(program, all, tt::CBIndex::c_2, f32_bytes, f32_bytes, f32);   // the core's sum of squares at (0, 0)
    MakeCircularBuffer(program, all, tt::CBIndex::c_3, f32_bytes, f32_bytes, f32);   // the cores' sums down column 0, rows 1..
    MakeCircularBuffer(program, all, tt::CBIndex::c_4, 16 * side, 16 * side, f32);   // mailbox: core k's sum at 16 k
    MakeCircularBuffer(program, all, tt::CBIndex::c_16, tile_bytes, tile_bytes, x_format);   // the normed face rows
    const uint32_t partial_sem = CreateSemaphore(program, all, 0);

    std::vector<uint32_t> reader_args;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_args);
    const KernelHandle reader = CreateMetaliumKernel(program, "norm_row0_reader", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_args,
        .named_compile_args = {{"slots", slots}, {"slot_bytes", slot_values * elem}, {"face_bytes", 256 * elem},
                               {"tile_bytes", tile_bytes}, {"cores", row_mode ? n_cores : 1u}, {"partial_sem", partial_sem}}});
    std::vector<uint32_t> writer_args;
    TensorAccessorArgs(*out.buffer()).append_to(writer_args);
    TensorAccessorArgs(weighted ? *t.weight->buffer() : *out.buffer()).append_to(writer_args);
    const uint32_t out_rows = row_mode ? 1 : a.heads;
    const KernelHandle writer = CreateMetaliumKernel(program, "norm_row0_writer", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_args,
        .named_compile_args = {{"slots", slots}, {"slot_bytes", slot_values * elem}, {"face_bytes", 256 * elem},
                               {"tile_bytes", tile_bytes}, {"weighted", weighted ? 1u : 0u}, {"out_rows", out_rows},
                               {"weight_page_bytes", weighted ? static_cast<uint32_t>(t.weight->buffer()->page_size()) : 0u}}});
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest[tt::CBIndex::c_2] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[tt::CBIndex::c_3] = UnpackToDestMode::UnpackToDestFp32;
    if (x_format == f32) {
        unpack_to_dest[tt::CBIndex::c_0] = UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest[tt::CBIndex::c_1] = UnpackToDestMode::UnpackToDestFp32;
    }
    CreateMetaliumKernel(program, "norm_row0_compute", all, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"weighted", weighted ? 1u : 0u},
                               {"inv_width", std::bit_cast<uint32_t>(1.0f / static_cast<float>(a.head_dim))},
                               {"eps", std::bit_cast<uint32_t>(a.eps)}, {"scale", std::bit_cast<uint32_t>(a.scale)}}});

    std::vector<uint32_t> group_xy;
    if (row_mode) {
        for (const CoreCoord & c : cores) {
            const CoreCoord p = device->worker_core_from_logical_core(c);
            group_xy.push_back(static_cast<uint32_t>(p.x));
            group_xy.push_back(static_cast<uint32_t>(p.y));
        }
    }
    // the rectangle's NoC corners
    CoreCoord first = device->worker_core_from_logical_core(cores.front()), last = first;
    for (const CoreCoord & c : cores) {
        const CoreCoord p = device->worker_core_from_logical_core(c);
        first = {std::min(first.x, p.x), std::min(first.y, p.y)};
        last = {std::max(last.x, p.x), std::max(last.y, p.y)};
    }
    const uint32_t d_tiles = a.head_dim / side;
    for (uint32_t m = 0; m < n_cores; m++) {
        // the core's first slot of x's row, its first output tile and row, the output tiles whose padding it zeroes
        const uint32_t slot0 = (a.head_offset + (row_mode ? m * slots * slot_values : m * a.head_stride)) / slot_values;
        const uint32_t out_tile0 = row_mode ? m * slots / 2 : 0;
        const uint32_t out_row = row_mode ? 0 : m;
        const uint32_t pad_first = row_mode ? out_tile0 : m, pad_step = row_mode ? 1 : a.heads;
        const uint32_t pad_end = row_mode ? out_tile0 + slots / 2 : d_tiles;
        std::vector<uint32_t> r{static_cast<uint32_t>(t.x.buffer()->address()), slot0, m, static_cast<uint32_t>(first.x),
                                static_cast<uint32_t>(first.y), static_cast<uint32_t>(last.x), static_cast<uint32_t>(last.y)};
        r.insert(r.end(), group_xy.begin(), group_xy.end());
        SetRuntimeArgs(program, reader, cores[m], r);
        SetRuntimeArgs(program, writer, cores[m], std::vector<uint32_t>{
            static_cast<uint32_t>(out.buffer()->address()),
            weighted ? static_cast<uint32_t>(t.weight->buffer()->address()) : 0u,
            row_mode ? m * slots * slot_stride : 0u, out_tile0, out_row, pad_first, pad_step, pad_end});
    }
    return {std::move(program), shared_variables_t{reader, writer, cores}};
}

void NormRow0DeviceOperation::ProgramFactory::override_runtime_arguments(
        cached_program_t & cached_program, const operation_attributes_t &, const tensor_args_t & t, tensor_return_value_t & out) {
    for (const CoreCoord & core : cached_program.shared_variables.cores) {
        GetRuntimeArgs(cached_program.program, cached_program.shared_variables.reader, core)[0] =
            static_cast<uint32_t>(t.x.buffer()->address());
        auto & w = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.writer, core);
        w[0] = static_cast<uint32_t>(out.buffer()->address());
        w[1] = t.weight.has_value() ? static_cast<uint32_t>(t.weight->buffer()->address()) : 0u;
    }
}

}  // namespace

const char * ttggml::norm_row0_refusal(const ttnn::Tensor & x, const ttnn::Tensor * weight, const norm_row0_args & a,
                                       const MemoryConfig & output_memory_config) {
    if (x.storage_type() != ttnn::StorageType::DEVICE || x.buffer() == nullptr || x.layout() != Layout::TILE ||
        !float_dtype(x.dtype()) || x.tensor_spec().tile().get_height() != side || x.tensor_spec().tile().get_width() != side ||
        (x.is_sharded() && x.memory_config().memory_layout() != TensorMemoryLayout::WIDTH_SHARDED)) {
        return "x is not an interleaved or width-sharded BFLOAT16 / FLOAT32 TILE tensor on the device";
    }
    if (x.device()->arch() != tt::ARCH::BLACKHOLE) {
        return "Blackhole only";
    }
    if (output_memory_config.is_sharded() && output_memory_config.memory_layout() != TensorMemoryLayout::WIDTH_SHARDED) {
        return "the output is neither interleaved nor width-sharded";
    }
    const ttnn::Shape s = x.logical_shape();
    const uint32_t n = s[-1];
    if (s.volume() != n || n % side != 0 || x.buffer()->num_pages() != n / side) {
        return "x is not one row of whole tiles";
    }
    const uint32_t d = a.head_dim;
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    if (a.heads == 1) {
        if (d % side != 0 || a.head_offset % slot_values != 0 || a.head_offset + d > n ||
            !row_split_for(d / side, grid, slots_a_tile(x.dtype())).has_value()) {
            return "no core split of the row";
        }
    } else if (a.heads > side || a.heads > grid.x * grid.y || d % side != 0 || d / slot_values > slots_a_tile(x.dtype()) ||
               a.head_offset % slot_values != 0 || a.head_stride % slot_values != 0 || a.head_stride < d ||
               a.head_offset + (a.heads - 1) * a.head_stride + d > n) {
        return "the heads are not whole face rows of x's row, at most 32 of at most 1024 values";
    }
    if (weight != nullptr && (weight->storage_type() != ttnn::StorageType::DEVICE || weight->layout() != Layout::ROW_MAJOR ||
                              weight->dtype() != x.dtype() || weight->is_sharded() ||
                              weight->logical_volume() != d / slot_values * slot_stride / (x.dtype() == DataType::FLOAT32 ? 4 : 2) ||
                              weight->buffer()->num_pages() != 1)) {
        return "the weight is not norm_row0_weight's packed row in x's dtype";
    }
    return nullptr;
}

std::shared_ptr<ttnn::Tensor> ttggml::norm_row0_weight(const ttnn::Tensor & weight, DataType dtype) {
    // by the weight's buffer, which the entry keeps alive so no other weight takes its place
    using Key = std::pair<const Buffer *, DataType>;
    static auto * held = new std::map<Key, std::pair<ttnn::Tensor, std::shared_ptr<ttnn::Tensor>>>();
    const Key key{weight.buffer(), dtype};
    if (const auto it = held->find(key); it != held->end()) {
        return it->second.second;
    }
    if (ggml_metalium_trace_capturing()) {
        return nullptr;
    }
    // each 16 values at the start of a 64 B slot, the rest of the slot zero (the program's packed layout)
    const uint32_t d = static_cast<uint32_t>(weight.logical_volume());
    const uint32_t stride = slot_stride / (dtype == DataType::FLOAT32 ? 4 : 2);
    ttnn::Tensor w = weight.dtype() == DataType::FLOAT32 ? weight : ttnn::typecast(weight, DataType::FLOAT32);
    const std::vector<float> values = w.cpu().to_vector<float>();
    std::vector<float> packed(d / slot_values * stride, 0.0f);
    for (uint32_t i = 0; i < d; i++) {
        packed[i / slot_values * stride + i % slot_values] = values[i];
    }
    const TensorSpec spec(ttnn::Shape({1, 1, 1, static_cast<uint32_t>(packed.size())}),
                          TensorLayout(dtype, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
    auto row = std::make_shared<ttnn::Tensor>(ttnn::Tensor::from_vector(std::move(packed), spec, weight.device()));
    held->emplace(key, std::make_pair(weight, row));
    return row;
}

ttnn::Tensor ttggml::norm_row0(const ttnn::Tensor & x, const std::optional<ttnn::Tensor> & weight, const norm_row0_args & args,
                               const MemoryConfig & output_memory_config) {
    return ttnn::device_operation::launch<NormRow0DeviceOperation>(
        NormRow0DeviceOperation::operation_attributes_t{args, output_memory_config},
        NormRow0DeviceOperation::tensor_args_t{x, weight});
}
