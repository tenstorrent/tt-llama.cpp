// SPDX-License-Identifier: MIT

// The norm_concat path: Inkling 2's loop-controller gate input (norm-concat.hpp) as one program (norm_concat.hpp). Per op it
// is two width-sharded norms (three programs each) and the concat.

#include "norm_concat.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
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
constexpr uint32_t max_row_tiles = 256;      // W up to 8192

// The group: the largest divisor of the row's tiles at most GGML_METALIUM_NORM_CONCAT_CORES (default 12), at most 32 (the
// root's column of partials) and the grid; each core reads, sums and writes its share of every row
uint32_t group_of(uint32_t row_tiles, uint32_t grid_cores) {
    static const uint32_t cap = [] {
        const char * v = std::getenv("GGML_METALIUM_NORM_CONCAT_CORES");
        const int n = v != nullptr ? std::atoi(v) : 12;
        return static_cast<uint32_t>(n >= 1 ? std::min(n, 32) : 1);
    }();
    uint32_t g = 1;
    for (uint32_t d = 1; d <= row_tiles && d <= cap && d <= grid_cores; ++d) {
        if (row_tiles % d == 0) {
            g = d;
        }
    }
    return g;
}

bool float_tiles(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32) &&
        t.tensor_spec().tile().get_height() == tile_side && t.tensor_spec().tile().get_width() == tile_side;
}

bool one_row(const ttnn::Shape& s) {
    for (size_t d = 0; d + 1 < s.rank(); ++d) {
        if (s[d] != 1) {
            return false;
        }
    }
    return s.rank() >= 2;
}

} // namespace

const char * norm_concat_operand_refusal(const Tensor& a, const Tensor& b) {
    if (!float_tiles(a) || !float_tiles(b) || a.dtype() != b.dtype()) {
        return "a and b must be FLOAT32 or BFLOAT16 32 x 32 tiles of one dtype, DRAM interleaved";
    }
    const auto as = a.logical_shape(), bs = b.logical_shape();
    if (!one_row(as) || !one_row(bs) || as[-1] != bs[-1] || as[-1] % tile_side != 0 || as[-1] == 0 ||
        as[-1] / tile_side > max_row_tiles) {
        return "a and b must be one row each of the same width W, a multiple of 32 up to 8192";
    }
    return nullptr;
}

const char * norm_row_operand_refusal(const Tensor& x, const Tensor& w) {
    if (const char * refusal = norm_concat_operand_refusal(x, w)) {
        return refusal;
    }
    return nullptr;
}

namespace norm_concat_device {

NormConcatDeviceOperation::program_factory_t NormConcatDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::NormConcatProgramFactory{};
}

void NormConcatDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = a.weighted ? norm_concat_operand_refusal(t.a, t.w) : norm_concat_operand_refusal(t.a, t.b);
    TT_FATAL(refusal == nullptr && (a.out_dtype == DataType::BFLOAT16 || a.out_dtype == DataType::FLOAT32),
             "norm_concat: {} (a {} {})", refusal ? refusal : "the output must be BFLOAT16 or FLOAT32", t.a.logical_shape(),
             t.a.dtype());
}

void NormConcatDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

NormConcatDeviceOperation::spec_return_value_t NormConcatDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const uint32_t W = t.a.logical_shape()[-1];
    return TensorSpec(ttnn::Shape({1, 1, 1, a.rows * W}), TensorLayout(a.out_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

NormConcatDeviceOperation::tensor_return_value_t NormConcatDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.a.device());
}

ttsl::hash::hash_t NormConcatDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<NormConcatDeviceOperation>,
        std::bit_cast<uint32_t>(a.eps_a), std::bit_cast<uint32_t>(a.eps_b), a.out_dtype, a.rows, a.weighted, t.a.tensor_spec(),
        t.b.tensor_spec(), t.w.tensor_spec());
}

namespace program {

NormConcatProgramFactory::cached_program_t NormConcatProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    IDevice* device = t.a.device();
    const uint32_t W = t.a.logical_shape()[-1];
    const uint32_t row_tiles = W / tile_side;                       // input tiles per row
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t group = group_of(row_tiles, static_cast<uint32_t>(grid.x * grid.y)), w = row_tiles / group;
    const CoreRangeSet all_cores = num_cores_to_corerangeset(group, grid, true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, group, true);

    const tt::DataFormat f32 = tt::DataFormat::Float32;
    const tt::DataFormat x_format = datatype_to_dataformat_converter(t.a.dtype());
    const tt::DataFormat o_format = datatype_to_dataformat_converter(a.out_dtype);
    const uint32_t x_bytes = tt::tile_size(x_format), o_bytes = tt::tile_size(o_format), f_bytes = tt::tile_size(f32);
    const uint32_t x_elem = x_format == f32 ? 4u : 2u, o_elem = o_format == f32 ? 4u : 2u;
    // 64 B chunks per dense tile; the core's 2 w chunks of a row fill `dense` tiles
    const uint32_t slots = x_bytes / 64;
    const uint32_t dense = (2 * w + slots - 1) / slots;
    TT_FATAL(o_elem == x_elem, "norm_concat: the output format must have the input's element size");
    auto make_cb = [&](CB index, uint32_t pages, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(pages * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, dense, x_format, x_bytes);           // a's chunks
    make_cb(CB::c_5, dense, x_format, x_bytes);           // b's chunks
    make_cb(CB::c_6, 1, x_format, x_bytes);               // BFLOAT16: 1 on the even rows (the chunks' row 0), 0 elsewhere
    make_cb(CB::c_2, a.rows, f32, f_bytes);               // root: a row's factor, at (0, 0)
    make_cb(CB::c_3, a.rows, f32, f_bytes);               // a row's factor in column 0
    make_cb(CB::c_8, a.rows, f32, f_bytes);               // root: a row's partials down column 0
    make_cb(CB::c_9, 1, f32, f_bytes);                    // root: the partials as staged (16 B a core and row), the factors sent
    make_cb(CB::c_10, 1, f32, f_bytes);                   // the factors as the root sent them (16 B)
    make_cb(CB::c_11, a.rows, f32, f_bytes);              // the core's partial sum of squares of a row, at (0, 0)
    make_cb(CB::c_16, a.rows * dense, o_format, o_bytes); // the normed chunks of a, then of b
    if (a.weighted) {
        make_cb(CB::c_7, dense, x_format, x_bytes);       // w's chunks
    }
    const uint32_t partial_sem = CreateSemaphore(program, all_cores, 0);
    const uint32_t factor_sem = CreateSemaphore(program, all_cores, 0);

    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest[CB::c_3] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[CB::c_8] = UnpackToDestMode::UnpackToDestFp32;
    if (x_format == f32) {
        unpack_to_dest[CB::c_0] = UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest[CB::c_5] = UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest[CB::c_7] = UnpackToDestMode::UnpackToDestFp32;
    }

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.a.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.w.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*t.b.buffer()).append_to(writer_accessors);
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    KernelHandle reader = CreateMetaliumKernel(program, "norm_concat_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"dense", dense}, {"x_bytes", x_bytes}, {"x_elem", x_elem}, {"weighted", a.weighted ? 1u : 0u},
                               {"rows", a.rows}, {"group", group}, {"partial_sem", partial_sem}, {"factor_sem", factor_sem}}});
    KernelHandle writer = CreateMetaliumKernel(program, "norm_concat_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"row_tiles", row_tiles}, {"dense", dense}, {"x_bytes", x_bytes}, {"x_elem", x_elem},
                               {"o_bytes", o_bytes}, {"rows", a.rows}, {"group", group}, {"partial_sem", partial_sem}}});
    KernelHandle compute = CreateMetaliumKernel(program, "norm_concat_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"dense", dense}, {"masked", x_elem == 2 ? 1u : 0u},
                               {"inv_width", std::bit_cast<uint32_t>(1.0f / static_cast<float>(W))},
                               {"eps_a", std::bit_cast<uint32_t>(a.eps_a)}, {"eps_b", std::bit_cast<uint32_t>(a.eps_b)},
                               {"rows", a.rows}, {"weighted", a.weighted ? 1u : 0u}}});
    const CoreCoord root = device->worker_core_from_logical_core(cores[0]);
    std::vector<uint32_t> group_xy;
    for (const CoreCoord& c : cores) {
        const CoreCoord member = device->worker_core_from_logical_core(c);
        group_xy.push_back(static_cast<uint32_t>(member.x));
        group_xy.push_back(static_cast<uint32_t>(member.y));
    }
    for (uint32_t m = 0; m < group; ++m) {
        std::vector<uint32_t> r{static_cast<uint32_t>(t.a.buffer()->address()), static_cast<uint32_t>(t.w.buffer()->address()),
                                m * w, w, m};
        if (m == 0) {
            r.insert(r.end(), group_xy.begin(), group_xy.end());
        }
        SetRuntimeArgs(program, reader, cores[m], r);
        SetRuntimeArgs(program, writer, cores[m], std::vector<uint32_t>{static_cast<uint32_t>(t.b.buffer()->address()),
            static_cast<uint32_t>(output.buffer()->address()), m * w, w, m, static_cast<uint32_t>(root.x),
            static_cast<uint32_t>(root.y)});
        SetRuntimeArgs(program, compute, cores[m], std::vector<uint32_t>{m});
    }
    return {std::move(program), shared_variables_t{reader, writer, cores}};
}

void NormConcatProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreCoord& core : vars.cores) {
        auto& reader = GetRuntimeArgs(program, vars.reader, core);
        reader[0] = static_cast<uint32_t>(t.a.buffer()->address());
        reader[1] = static_cast<uint32_t>(t.w.buffer()->address());
        auto& writer = GetRuntimeArgs(program, vars.writer, core);
        writer[0] = static_cast<uint32_t>(t.b.buffer()->address());
        writer[1] = static_cast<uint32_t>(output.buffer()->address());
    }
}

} // namespace program

} // namespace norm_concat_device

ttnn::Tensor norm_concat(const Tensor& a, const Tensor& b, float eps_a, float eps_b, DataType out_dtype) {
    return ttnn::device_operation::detail::launch<norm_concat_device::NormConcatDeviceOperation>(
        norm_concat_device::operation_attributes_t{eps_a, eps_b, out_dtype, 2, false},
        norm_concat_device::tensor_args_t{a, b, a});
}

ttnn::Tensor norm_row(const Tensor& x, const Tensor& w, float eps, DataType out_dtype) {
    return ttnn::device_operation::detail::launch<norm_concat_device::NormConcatDeviceOperation>(
        norm_concat_device::operation_attributes_t{eps, eps, out_dtype, 1, true},
        norm_concat_device::tensor_args_t{x, x, w});
}

} // namespace ttggml
