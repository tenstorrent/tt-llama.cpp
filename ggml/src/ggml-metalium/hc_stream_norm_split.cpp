// SPDX-License-Identifier: MIT

// hc_stream_norm_split: hc_stream_norm's per-stream-weighted RMS norm of held hyper-connection token rows, spread over the
// grid by stream and column chunk. hc_stream_norm gives a core one stream of one tile row, so a 512-token ubatch of 4
// streams runs on 64 cores that each read their whole row of x and all of gamma; here every core of a stream's group reads
// its gamma columns once, streams its x tiles behind the first pass, and the group's row sums meet on one core.

#include "hc_stream_norm_split.hpp"

#include "ggml-metalium-internal.hpp"

#include <bit>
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
// the L1 the program's buffers may take a core
constexpr uint64_t l1_limit_bytes = 1024 * 1024;

bool float_tiles_in_dram(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32) &&
        t.tensor_spec().tile().get_height() == tile_side && t.tensor_spec().tile().get_width() == tile_side;
}

uint64_t l1_bytes(uint32_t rows, uint32_t width, uint32_t group, uint32_t x_bytes, uint32_t g_bytes) {
    const uint64_t f32 = tt::tile_size(tt::DataFormat::Float32);
    return (uint64_t) rows * width * x_bytes + 2ull * width * g_bytes + 2 * f32 + (uint64_t) rows * f32 + (uint64_t) group * f32 +
        3 * f32 + 6ull * x_bytes;
}

} // namespace

const char * hc_stream_norm_split_operand_refusal(const Tensor& x, const Tensor& gamma, uint32_t hc) {
    if (!float_tiles_in_dram(x) || !float_tiles_in_dram(gamma)) {
        return "x and gamma must be BFLOAT16 or FLOAT32 32 x 32 tiles, DRAM interleaved";
    }
    const auto xs = x.logical_shape(), gs = gamma.logical_shape();
    if (xs.rank() != 4 || gs.rank() != 4 || xs[0] != 1 || xs[1] != 1 || gs[0] != 1 || gs[1] != 1) {
        return "x must be token rows [1, 1, T, hc x n] and gamma [1, 1, hc, n]";
    }
    if (hc == 0 || hc > tile_side || gs[2] != hc || xs[3] != hc * gs[3] || gs[3] % tile_side != 0 || xs[2] % tile_side != 0 ||
        x.padded_shape()[2] != xs[2] || x.padded_shape()[3] != xs[3] || gamma.padded_shape()[2] != tile_side ||
        gamma.padded_shape()[3] != gs[3]) {
        return "x [T, hc x n] (T a tile multiple) and gamma [hc, n] must agree, n a multiple of 32";
    }
    const uint32_t rows = xs[2] / tile_side, cols = gs[3] / tile_side;
    if (rows > tile_side) {
        return "more than 32 tile rows of tokens (the root's partial tile holds one row per tile row)";
    }
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    const ggml_metalium_hc_stream_norm_split_plan plan =
        ggml_metalium_hc_stream_norm_split_plan_of(hc, cols, static_cast<uint32_t>(grid.x * grid.y));
    if (plan.group == 0) {
        return "the grid gives a stream fewer than two cores";
    }
    if (l1_bytes(rows, plan.max_width, plan.group, tt::tile_size(datatype_to_dataformat_converter(x.dtype())),
                 tt::tile_size(datatype_to_dataformat_converter(gamma.dtype()))) > l1_limit_bytes) {
        return "a core's held x tiles exceed its L1 share";
    }
    return nullptr;
}

namespace hc_stream_norm_split_device {

HcStreamNormSplitDeviceOperation::program_factory_t HcStreamNormSplitDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::HcStreamNormSplitProgramFactory{};
}

void HcStreamNormSplitDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = hc_stream_norm_split_operand_refusal(t.x, t.gamma, a.hc);
    TT_FATAL(refusal == nullptr, "hc_stream_norm_split: {} (x {} {}, gamma {} {})", refusal ? refusal : "", t.x.logical_shape(),
             t.x.dtype(), t.gamma.logical_shape(), t.gamma.dtype());
}

void HcStreamNormSplitDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

HcStreamNormSplitDeviceOperation::spec_return_value_t HcStreamNormSplitDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return TensorSpec(t.x.logical_shape(), TensorLayout(t.x.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

HcStreamNormSplitDeviceOperation::tensor_return_value_t HcStreamNormSplitDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t HcStreamNormSplitDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<HcStreamNormSplitDeviceOperation>, a.hc,
                                                      std::bit_cast<uint32_t>(a.eps), t.x.tensor_spec(), t.gamma.tensor_spec());
}

namespace program {

HcStreamNormSplitProgramFactory::cached_program_t HcStreamNormSplitProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    IDevice* device = t.x.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t rows = t.x.padded_shape()[2] / tile_side, cols = t.gamma.padded_shape()[3] / tile_side;
    const ggml_metalium_hc_stream_norm_split_plan plan =
        ggml_metalium_hc_stream_norm_split_plan_of(a.hc, cols, static_cast<uint32_t>(grid.x * grid.y));
    const uint32_t n_cores = a.hc * plan.group;
    const CoreRangeSet all_cores = num_cores_to_corerangeset(n_cores, grid, true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, n_cores, true);

    const tt::DataFormat x_format = datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat g_format = datatype_to_dataformat_converter(t.gamma.dtype());
    const tt::DataFormat f32 = tt::DataFormat::Float32;
    const uint32_t x_bytes = tt::tile_size(x_format), g_bytes = tt::tile_size(g_format), f32_bytes = tt::tile_size(f32);
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, rows * plan.max_width, x_format, x_bytes);   // the core's x tiles of every tile row, held through both passes
    make_cb(CB::c_1, plan.max_width, g_format, g_bytes);          // gamma's row s per tile column, in row 0
    make_cb(CB::c_2, 2, f32, f32_bytes);                          // a tile row's row sums of squares, in column 0
    make_cb(CB::c_3, rows, f32, f32_bytes);                       // scale tile a: tile row a's scales in column 0
    make_cb(CB::c_4, plan.group, f32, f32_bytes);                 // root: the group's partial tiles, core k's in slot k
    make_cb(CB::c_5, 1, f32, f32_bytes);                          // root: the scales, tile row a's in row a
    make_cb(CB::c_6, 1, f32, f32_bytes);                          // writer: the core's partial tile, tile row a's sums in row a
    make_cb(CB::c_7, 1, f32, f32_bytes);                          // the scales as the root sent them
    make_cb(CB::c_8, plan.max_width, g_format, g_bytes);          // reader scratch: gamma's tiles as stored
    make_cb(CB::c_16, 6, x_format, x_bytes);                      // two batches of three output tiles

    const uint32_t partial_sem = CreateSemaphore(program, all_cores, 0);
    const uint32_t scale_sem = CreateSemaphore(program, all_cores, 0);

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.gamma.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    // FLOAT32 operands go to the destination unpacked as FP32 (no TF32 source register on the way)
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest[CB::c_3] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[CB::c_4] = UnpackToDestMode::UnpackToDestFp32;
    if (x_format == f32) {
        unpack_to_dest[CB::c_0] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (g_format == f32) {
        unpack_to_dest[CB::c_1] = UnpackToDestMode::UnpackToDestFp32;
    }

    KernelHandle reader = CreateMetaliumKernel(program, "hc_stream_norm_split_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"hc", a.hc}, {"rows", rows}, {"cols", cols}, {"group", plan.group}, {"x_tile_bytes", x_bytes},
                               {"gamma_tile_bytes", g_bytes}, {"gamma_elem_bytes", g_format == f32 ? 4u : 2u},
                               {"partial_sem", partial_sem}, {"scale_sem", scale_sem}}});
    KernelHandle writer = CreateMetaliumKernel(program, "hc_stream_norm_split_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"hc", a.hc}, {"rows", rows}, {"cols", cols}, {"partial_sem", partial_sem}, {"tile_bytes", x_bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "hc_stream_norm_split_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .dst_full_sync_en = true,
        .unpack_to_dest_mode = unpack_to_dest, .math_approx_mode = false,
        .named_compile_args = {{"rows", rows}, {"group", plan.group},
                               {"inv_width", std::bit_cast<uint32_t>(1.0f / (cols * tile_side))},
                               {"eps", std::bit_cast<uint32_t>(a.eps)},
                               {"fpu_gamma", x_format == tt::DataFormat::Float16_b && g_format == tt::DataFormat::Float16_b ? 1u : 0u}}});

    for (uint32_t s = 0; s < a.hc; ++s) {
        const CoreCoord root = device->worker_core_from_logical_core(cores[s * plan.group]);
        std::vector<uint32_t> group_xy;
        for (uint32_t k = 0; k < plan.group; ++k) {
            const CoreCoord member = device->worker_core_from_logical_core(cores[s * plan.group + k]);
            group_xy.push_back(static_cast<uint32_t>(member.x));
            group_xy.push_back(static_cast<uint32_t>(member.y));
        }
        for (uint32_t k = 0; k < plan.group; ++k) {
            const CoreCoord& core = cores[s * plan.group + k];
            const uint32_t col0 = plan.col0(k), w = plan.width(k);
            std::vector<uint32_t> reader_args{static_cast<uint32_t>(t.x.buffer()->address()),
                                              static_cast<uint32_t>(t.gamma.buffer()->address()), s, col0, w, k};
            if (k == 0) {
                reader_args.insert(reader_args.end(), group_xy.begin(), group_xy.end());
            }
            SetRuntimeArgs(program, reader, core, reader_args);
            SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{w, k});
            SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), s, col0, w,
                k, static_cast<uint32_t>(root.x), static_cast<uint32_t>(root.y)});
        }
    }
    return {std::move(program), shared_variables_t{reader, writer, cores}};
}

void HcStreamNormSplitProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreCoord& core : vars.cores) {
        auto& reader = GetRuntimeArgs(program, vars.reader, core);
        reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
        reader[1] = static_cast<uint32_t>(t.gamma.buffer()->address());
        GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
    }
}

} // namespace program

} // namespace hc_stream_norm_split_device

ttnn::Tensor hc_stream_norm_split(const Tensor& x, const Tensor& gamma, uint32_t hc, float eps) {
    return ttnn::device_operation::detail::launch<hc_stream_norm_split_device::HcStreamNormSplitDeviceOperation>(
        hc_stream_norm_split_device::operation_attributes_t{hc, eps}, hc_stream_norm_split_device::tensor_args_t{x, gamma});
}

} // namespace ttggml
