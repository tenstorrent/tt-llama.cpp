// SPDX-License-Identifier: MIT

// The hc_stream_mix path: a gated DSV4_HC_PRE over token rows (the hc_rows_held streams, or the token rows of ggml's
// stream form) as one program, ttggml::hc_stream_mix. The composed route writes the gated products [T, hc x n] as FLOAT32
// (one binary_ng) and reads them back for the sum over the streams (fast_reduce_nc); here the products and their sum stay
// in the FP32 destination and only the [T, n] mix is written.

#include "hc_stream_mix.hpp"

#include "ggml-metalium-internal.hpp"
#include "compute-policy.hpp"

#include <bit>
#include <cstdlib>
#include <vector>

#include <fmt/format.h>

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

// Output tiles a reader step fetches the streams of (hc x 2 input tiles each, double-buffered).
uint32_t block_tiles(uint32_t hc) {
    return hc >= 16 ? 1 : 16 / hc;
}

bool plain_operand(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32) &&
        t.tensor_spec().tile().get_height() == tile_side && t.tensor_spec().tile().get_width() == tile_side;
}

} // namespace

const char * hc_stream_mix_operand_refusal(const Tensor& x, const Tensor& gate, uint32_t hc) {
    if (!plain_operand(x) || !plain_operand(gate)) {
        return "x and the gate must be BFLOAT16 or FLOAT32 32 x 32 tiles, DRAM interleaved";
    }
    if (x.dtype() != gate.dtype()) {
        return "x and the gate must share a dtype";
    }
    const auto s = x.logical_shape();
    const auto p = x.padded_shape();
    if (s.rank() != 4 || s[0] != 1 || s[1] != 1 || gate.logical_shape() != s || gate.padded_shape() != p) {
        return "x and the gate must be [1, 1, T, hc x n] of one shape and padding";
    }
    if (hc == 0 || hc > tile_side || s[3] % (hc * tile_side) != 0 || p[3] != s[3]) {
        return "the rows must be hc streams of whole tiles";
    }
    return nullptr;
}

namespace hc_stream_mix_device {

HcStreamMixDeviceOperation::program_factory_t HcStreamMixDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::HcStreamMixProgramFactory{};
}

void HcStreamMixDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = hc_stream_mix_operand_refusal(t.x, t.gate, a.hc);
    TT_FATAL(refusal == nullptr, "hc_stream_mix: {} (x {} {}, gate {} {})", refusal ? refusal : "", t.x.logical_shape(),
             t.x.dtype(), t.gate.logical_shape(), t.gate.dtype());
    TT_FATAL(a.output_dtype == DataType::BFLOAT16 || a.output_dtype == DataType::FLOAT32,
             "hc_stream_mix: output dtype {} (BFLOAT16 or FLOAT32)", a.output_dtype);
}

void HcStreamMixDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

HcStreamMixDeviceOperation::spec_return_value_t HcStreamMixDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const auto s = t.x.logical_shape();
    return TensorSpec(ttnn::Shape({1, 1, s[2], s[3] / a.hc}),
                      TensorLayout(a.output_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

HcStreamMixDeviceOperation::tensor_return_value_t HcStreamMixDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t HcStreamMixDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<HcStreamMixDeviceOperation>, a.hc,
                                                      std::bit_cast<uint32_t>(a.scale), a.output_dtype, t.x.tensor_spec(),
                                                      t.gate.tensor_spec());
}

namespace program {

HcStreamMixProgramFactory::cached_program_t HcStreamMixProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    const auto padded = t.x.padded_shape();
    const uint32_t rows = padded[2] / tile_side, cols = padded[3] / tile_side / a.hc;
    const uint32_t block = block_tiles(a.hc);

    IDevice* device = t.x.device();
    auto [num_cores, all_cores, core_group_1, core_group_2, tiles_1, tiles_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), rows * cols);

    const tt::DataFormat in_format = datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat out_format = datatype_to_dataformat_converter(a.output_dtype);
    const uint32_t in_bytes = tt::tile_size(in_format), out_bytes = tt::tile_size(out_format);
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, 2 * block * a.hc, in_format, in_bytes);   // x: the streams of a block of output tiles, double-buffered
    make_cb(CB::c_1, 2 * block * a.hc, in_format, in_bytes);   // the gate, the same tiles
    make_cb(CB::c_16, 2, out_format, out_bytes);

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.gate.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    // FLOAT32 operands go to the destination unpacked as FP32 (no TF32 source register on the way)
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (in_format == tt::DataFormat::Float32) {
        unpack_to_dest[CB::c_0] = UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest[CB::c_1] = UnpackToDestMode::UnpackToDestFp32;
    }

    KernelHandle reader = CreateMetaliumKernel(program, "hc_stream_mix_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"hc", a.hc}, {"col_tiles", cols}, {"block", block}, {"tile_bytes", in_bytes}}});
    KernelHandle writer = CreateMetaliumKernel(program, "hc_stream_mix_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"tile_bytes", out_bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "hc_stream_mix_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"hc", a.hc}, {"block", block}, {"scaled", a.scale != 1.0f ? 1u : 0u},
                               {"scale_bits", std::bit_cast<uint32_t>(a.scale)}}});

    uint32_t first = 0;
    for (const CoreCoord& core : corerange_to_cores(all_cores, num_cores)) {
        const uint32_t last = first + (core_group_1.contains(core) ? tiles_1 : tiles_2);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(t.gate.buffer()->address()), first, last});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{first, last});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), first, last});
        first = last;
    }
    return {std::move(program), shared_variables_t{reader, writer, all_cores}};
}

void HcStreamMixProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreRange& range : vars.all_cores.ranges()) {
        for (const CoreCoord& core : range) {
            auto& reader = GetRuntimeArgs(program, vars.reader, core);
            reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
            reader[1] = static_cast<uint32_t>(t.gate.buffer()->address());
            GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
        }
    }
}

} // namespace program

} // namespace hc_stream_mix_device

ttnn::Tensor hc_stream_mix(const Tensor& x, const Tensor& gate, uint32_t hc, float scale, DataType output_dtype) {
    return ttnn::device_operation::detail::launch<hc_stream_mix_device::HcStreamMixDeviceOperation>(
        hc_stream_mix_device::operation_attributes_t{hc, scale, output_dtype},
        hc_stream_mix_device::tensor_args_t{x, gate});
}

} // namespace ttggml

namespace {

ggml_metalium_arch_switch mix_switch() {
    static const ggml_metalium_arch_switch setting =
        ggml_metalium_env_switch("GGML_METALIUM_HC_STREAM_MIX");
    return setting;
}

} // namespace

std::optional<ttnn::Tensor> ggml_metalium_hc_stream_mix(ggml_backend_metalium_context * ctx, const ttnn::Tensor & x,
                                                        const ttnn::Tensor & gate, uint32_t hc, float scale,
                                                        tt::tt_metal::DataType mix_dtype) {
    const char * refusal = ttggml::hc_stream_mix_operand_refusal(x, gate, hc);
    if (refusal == nullptr && mix_dtype != tt::tt_metal::DataType::BFLOAT16 && mix_dtype != tt::tt_metal::DataType::FLOAT32) {
        refusal = "the mix is neither BFLOAT16 nor FLOAT32";
    }
    if (refusal == nullptr) {
        refusal = ggml_metalium_hc_stream_mix_refusal(mix_switch(), ctx->dev_ctx->admission);
    }
    if (refusal != nullptr) {
        metalium_log_once(fmt::format("hc stream mix: not taken: {}", refusal));
        return std::nullopt;
    }
    metalium_log_once(fmt::format("hc stream mix: {} streams of [{}] token rows mixed in one program",
                                  hc, x.logical_shape()));
    return ttggml::hc_stream_mix(x, gate, hc, scale, mix_dtype);
}
