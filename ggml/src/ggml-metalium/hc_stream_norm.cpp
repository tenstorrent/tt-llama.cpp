// SPDX-License-Identifier: MIT

// The hc_stream_norm_weight path: MUL(RMS_NORM(x), gamma) over held hyper-connection stream rows (hc_rows_held), gamma
// [n_embd, hc] one weight row per stream, as one program, ttggml::hc_stream_norm (compiler.cpp HcStreamNormLowering).
// Apart, the norm writes the normed rows (rounded to the streams' dtype) and a second program reads them back for the
// per-stream weight; here the norm and the weight run on the FP32 destination and only the result is written.

#include "hc_stream_norm.hpp"
#include "hc_stream_norm_split.hpp"

#include "ggml-metalium-internal.hpp"
#include "compute-policy.hpp"

#include <bit>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <fmt/format.h>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace {

constexpr uint32_t tile_side = tt::constants::TILE_HEIGHT;
// a unit's x tiles stay in L1 between the two passes
constexpr uint32_t max_unit_bytes = 768 * 1024;

// Tiles the reader fetches gamma in and the writer writes in: the largest of 8, 4, 2, 1 dividing the tile columns.
uint32_t group_tiles(uint32_t cols) {
    for (uint32_t g : {8u, 4u, 2u}) {
        if (cols % g == 0) {
            return g;
        }
    }
    return 1;
}

bool float_tiles_in_dram(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32) &&
        t.tensor_spec().tile().get_height() == tile_side && t.tensor_spec().tile().get_width() == tile_side;
}

} // namespace

const char * hc_stream_norm_operand_refusal(const Tensor& x, const Tensor& gamma, uint32_t hc) {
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
    if (gs[3] / tile_side * tt::tile_size(datatype_to_dataformat_converter(x.dtype())) > max_unit_bytes) {
        return "a stream's row of tiles does not fit the L1 budget";
    }
    return nullptr;
}

namespace hc_stream_norm_device {

HcStreamNormDeviceOperation::program_factory_t HcStreamNormDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::HcStreamNormProgramFactory{};
}

void HcStreamNormDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = hc_stream_norm_operand_refusal(t.x, t.gamma, a.hc);
    TT_FATAL(refusal == nullptr, "hc_stream_norm: {} (x {} {}, gamma {} {})", refusal ? refusal : "", t.x.logical_shape(),
             t.x.dtype(), t.gamma.logical_shape(), t.gamma.dtype());
}

void HcStreamNormDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

HcStreamNormDeviceOperation::spec_return_value_t HcStreamNormDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return TensorSpec(t.x.logical_shape(), TensorLayout(t.x.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

HcStreamNormDeviceOperation::tensor_return_value_t HcStreamNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t HcStreamNormDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<HcStreamNormDeviceOperation>, a.hc,
                                                      std::bit_cast<uint32_t>(a.eps), t.x.tensor_spec(), t.gamma.tensor_spec());
}

namespace program {

HcStreamNormProgramFactory::cached_program_t HcStreamNormProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    const uint32_t rows = t.x.padded_shape()[2] / tile_side, cols = t.gamma.padded_shape()[3] / tile_side;
    const uint32_t group = group_tiles(cols);

    IDevice* device = t.x.device();
    auto [num_cores, all_cores, core_group_1, core_group_2, units_1, units_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), rows * a.hc);

    const tt::DataFormat x_format = datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat g_format = datatype_to_dataformat_converter(t.gamma.dtype());
    const tt::DataFormat f32 = tt::DataFormat::Float32;
    const uint32_t x_bytes = tt::tile_size(x_format), g_bytes = tt::tile_size(g_format), f32_bytes = tt::tile_size(f32);
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, cols, x_format, x_bytes);        // a unit's x tiles, held through both passes
    make_cb(CB::c_1, 2 * group, g_format, g_bytes);   // gamma's row s per tile column, in row 0
    make_cb(CB::c_2, group, g_format, g_bytes);       // reader scratch: gamma's tiles as stored
    make_cb(CB::c_3, 1, f32, f32_bytes);              // the unit's rsqrt(mean square + eps), in column 0
    make_cb(CB::c_16, 2 * group, x_format, x_bytes);

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.gamma.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    // FLOAT32 operands go to the destination unpacked as FP32 (no TF32 source register on the way)
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest[CB::c_3] = UnpackToDestMode::UnpackToDestFp32;
    if (x_format == f32) {
        unpack_to_dest[CB::c_0] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (g_format == f32) {
        unpack_to_dest[CB::c_1] = UnpackToDestMode::UnpackToDestFp32;
    }

    KernelHandle reader = CreateMetaliumKernel(program, "hc_stream_norm_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"hc", a.hc}, {"col_tiles", cols}, {"group", group}, {"x_tile_bytes", x_bytes},
                               {"gamma_tile_bytes", g_bytes}, {"gamma_elem_bytes", g_format == f32 ? 4u : 2u}}});
    KernelHandle writer = CreateMetaliumKernel(program, "hc_stream_norm_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"hc", a.hc}, {"col_tiles", cols}, {"group", group}, {"tile_bytes", x_bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "hc_stream_norm_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"col_tiles", cols}, {"inv_width", std::bit_cast<uint32_t>(1.0f / (cols * tile_side))},
                               {"eps", std::bit_cast<uint32_t>(a.eps)},
                               {"fpu_gamma", x_format == tt::DataFormat::Float16_b && g_format == tt::DataFormat::Float16_b ? 1u : 0u}}});

    uint32_t first = 0;
    for (const CoreCoord& core : corerange_to_cores(all_cores, num_cores)) {
        const uint32_t last = first + (core_group_1.contains(core) ? units_1 : units_2);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(t.gamma.buffer()->address()), first, last});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{first, last});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), first, last});
        first = last;
    }
    return {std::move(program), shared_variables_t{reader, writer, all_cores}};
}

void HcStreamNormProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreRange& range : vars.all_cores.ranges()) {
        for (const CoreCoord& core : range) {
            auto& reader = GetRuntimeArgs(program, vars.reader, core);
            reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
            reader[1] = static_cast<uint32_t>(t.gamma.buffer()->address());
            GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
        }
    }
}

} // namespace program

} // namespace hc_stream_norm_device

ttnn::Tensor hc_stream_norm(const Tensor& x, const Tensor& gamma, uint32_t hc, float eps) {
    return ttnn::device_operation::detail::launch<hc_stream_norm_device::HcStreamNormDeviceOperation>(
        hc_stream_norm_device::operation_attributes_t{hc, eps}, hc_stream_norm_device::tensor_args_t{x, gamma});
}

} // namespace ttggml

void ggml_metalium_hc_stream_norm_weight(ggml_backend_metalium_context * ctx, ggml_tensor * mul, ggml_tensor * norm,
                                         const ggml_tensor * weight) {
    const uint32_t n_embd = (uint32_t) norm->ne[0], hc = (uint32_t) norm->ne[1];
    const char * refusal = "the norm's input is not held as token rows";
    if (const std::shared_ptr<ttnn::Tensor> held = ggml_metalium_hc_streams_of(norm->src[0])) {
        const ttnn::Tensor gamma = ttnn::reshape(*realize_ggml_view(weight), ttnn::Shape({1, 1, hc, n_embd}));
        refusal = ttggml::hc_stream_norm_operand_refusal(*held, gamma, hc);
        if (refusal == nullptr) {
            // hc_stream_norm_split: the same norm spread by stream and column chunk
            static const ggml_metalium_arch_switch split = ggml_metalium_env_switch("GGML_METALIUM_HC_STREAM_NORM_SPLIT");
            const char * split_refusal = ttggml::hc_stream_norm_split_operand_refusal(*held, gamma, hc);
            if (split_refusal == nullptr) {
                split_refusal = ggml_metalium_hc_stream_norm_split_refusal(split, ctx->dev_ctx->admission);
            }
            if (split_refusal == nullptr) {
                metalium_log_once(fmt::format("hc stream norm split: [{} x {}] streams normed and weighted by stream and column chunk",
                                              n_embd, hc));
                ggml_metalium_hc_streams_store(mul, ttggml::hc_stream_norm_split(*held, gamma, hc, ggml_get_op_params_f32(norm, 0)));
                return;
            }
            if (std::strstr(split_refusal, "GGML_METALIUM_HC_STREAM_NORM_SPLIT=0") == nullptr) {
                metalium_log_once(fmt::format("hc stream norm split: not taken: {}", split_refusal));
            }
            metalium_log_once(fmt::format("hc stream norm weight: [{} x {}] streams normed and weighted in one program",
                                          n_embd, hc));
            ggml_metalium_hc_streams_store(mul, ttggml::hc_stream_norm(*held, gamma, hc, ggml_get_op_params_f32(norm, 0)));
            return;
        }
    }
    metalium_log_once(fmt::format("hc stream norm weight: the norm and the weight apart: {}", refusal));
    ggml_metalium_run_norm(ctx, norm);
    ggml_metalium_run_binary(ctx, mul);
}
