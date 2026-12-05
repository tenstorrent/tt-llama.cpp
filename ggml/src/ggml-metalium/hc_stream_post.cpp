// SPDX-License-Identifier: MIT

// The hc_stream_post path: an identity-comb DSV4_HC_POST over token rows (the hc_rows_held streams) as one program,
// ttggml::hc_stream_post. The composed route writes the scattered products [T, hc x n] (one binary_ng, rounded to the
// streams' dtype) and reads them back for the residual add (a second binary_ng); here each product meets its residual
// tile in the FP32 destination and only the sum is written.

#include "hc_stream_post.hpp"

#include "ggml-metalium-internal.hpp"
#include "compute-policy.hpp"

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

// Units (an x tile and its hc residual tiles) a reader step fetches; at most one tile row change per step.
uint32_t block_units(uint32_t hc, uint32_t cols) {
    const uint32_t b = 32 / (hc + 1);
    return std::max(1u, std::min(b, cols));
}

bool tiles_in_dram(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && t.tensor_spec().tile().get_height() == tile_side &&
        t.tensor_spec().tile().get_width() == tile_side;
}

} // namespace

const char * hc_stream_post_operand_refusal(const Tensor& x, const Tensor& weights, const Tensor& residual, uint32_t hc) {
    if (!tiles_in_dram(x) || !tiles_in_dram(weights) || !tiles_in_dram(residual)) {
        return "x, the stream weights and the residual must be 32 x 32 tiles, DRAM interleaved";
    }
    if (x.dtype() != DataType::BFLOAT16 || weights.dtype() != DataType::BFLOAT16 ||
        (residual.dtype() != DataType::BFLOAT16 && residual.dtype() != DataType::FLOAT32)) {
        return "x and the stream weights must be BFLOAT16, the residual BFLOAT16 or FLOAT32";
    }
    const auto xs = x.logical_shape(), ws = weights.logical_shape(), rs = residual.logical_shape();
    if (xs.rank() != 4 || ws.rank() != 4 || rs.rank() != 4 || xs[0] != 1 || xs[1] != 1 || ws[0] != 1 || ws[1] != 1 ||
        rs[0] != 1 || rs[1] != 1) {
        return "the operands must be token rows [1, 1, T, width]";
    }
    if (hc == 0 || hc > tile_side || ws[3] != hc || xs[3] % tile_side != 0 || rs[3] != hc * xs[3] || ws[2] != xs[2] ||
        rs[2] != xs[2] || x.padded_shape()[2] != residual.padded_shape()[2] || x.padded_shape()[2] != weights.padded_shape()[2] ||
        x.padded_shape()[3] != xs[3] || residual.padded_shape()[3] != rs[3]) {
        return "x [T, n], the weights [T, hc] and the residual [T, hc x n] must agree, n a multiple of 32";
    }
    return nullptr;
}

namespace hc_stream_post_device {

HcStreamPostDeviceOperation::program_factory_t HcStreamPostDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::HcStreamPostProgramFactory{};
}

void HcStreamPostDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = hc_stream_post_operand_refusal(t.x, t.weights, t.residual, a.hc);
    TT_FATAL(refusal == nullptr, "hc_stream_post: {} (x {} {}, weights {} {}, residual {} {})", refusal ? refusal : "",
             t.x.logical_shape(), t.x.dtype(), t.weights.logical_shape(), t.weights.dtype(), t.residual.logical_shape(),
             t.residual.dtype());
}

void HcStreamPostDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

HcStreamPostDeviceOperation::spec_return_value_t HcStreamPostDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return TensorSpec(t.residual.logical_shape(),
                      TensorLayout(t.residual.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

HcStreamPostDeviceOperation::tensor_return_value_t HcStreamPostDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t HcStreamPostDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<HcStreamPostDeviceOperation>, a.hc,
                                                      t.x.tensor_spec(), t.weights.tensor_spec(), t.residual.tensor_spec());
}

namespace program {

HcStreamPostProgramFactory::cached_program_t HcStreamPostProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    const uint32_t rows = t.x.padded_shape()[2] / tile_side, cols = t.x.padded_shape()[3] / tile_side;
    const uint32_t block = block_units(a.hc, cols);

    IDevice* device = t.x.device();
    auto [num_cores, all_cores, core_group_1, core_group_2, units_1, units_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), rows * cols);

    const tt::DataFormat bf16 = tt::DataFormat::Float16_b;
    const tt::DataFormat res_format = datatype_to_dataformat_converter(t.residual.dtype());
    const uint32_t bf16_bytes = tt::tile_size(bf16), res_bytes = tt::tile_size(res_format);
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, 2 * block, bf16, bf16_bytes);              // x: a step's units, double-buffered
    make_cb(CB::c_1, 2 * block * a.hc, res_format, res_bytes);  // the residual tiles of those units
    make_cb(CB::c_2, 2 * a.hc, bf16, bf16_bytes);               // a tile row's stream weights as column-broadcast tiles
    make_cb(CB::c_3, 1, bf16, bf16_bytes);                      // reader scratch: the weights tile of a tile row
    make_cb(CB::c_16, 2, res_format, res_bytes);

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.weights.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.residual.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (res_format == tt::DataFormat::Float32) {
        unpack_to_dest[CB::c_1] = UnpackToDestMode::UnpackToDestFp32;
    }

    KernelHandle reader = CreateMetaliumKernel(program, "hc_stream_post_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"hc", a.hc}, {"col_tiles", cols}, {"block", block}, {"tile_bytes", bf16_bytes},
                               {"res_tile_bytes", res_bytes}}});
    KernelHandle writer = CreateMetaliumKernel(program, "hc_stream_post_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"hc", a.hc}, {"col_tiles", cols}, {"tile_bytes", res_bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "hc_stream_post_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"hc", a.hc}, {"col_tiles", cols}, {"block", block},
                               {"res_mixed", res_format != bf16 ? 1u : 0u}}});

    uint32_t first = 0;
    for (const CoreCoord& core : corerange_to_cores(all_cores, num_cores)) {
        const uint32_t last = first + (core_group_1.contains(core) ? units_1 : units_2);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(t.weights.buffer()->address()), static_cast<uint32_t>(t.residual.buffer()->address()),
            first, last});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{first, last});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), first, last});
        first = last;
    }
    return {std::move(program), shared_variables_t{reader, writer, all_cores}};
}

void HcStreamPostProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreRange& range : vars.all_cores.ranges()) {
        for (const CoreCoord& core : range) {
            auto& reader = GetRuntimeArgs(program, vars.reader, core);
            reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
            reader[1] = static_cast<uint32_t>(t.weights.buffer()->address());
            reader[2] = static_cast<uint32_t>(t.residual.buffer()->address());
            GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
        }
    }
}

} // namespace program

} // namespace hc_stream_post_device

ttnn::Tensor hc_stream_post(const Tensor& x, const Tensor& weights, const Tensor& residual, uint32_t hc) {
    return ttnn::device_operation::detail::launch<hc_stream_post_device::HcStreamPostDeviceOperation>(
        hc_stream_post_device::operation_attributes_t{hc}, hc_stream_post_device::tensor_args_t{x, weights, residual});
}

} // namespace ttggml

namespace {

ggml_metalium_arch_switch post_switch() {
    static const ggml_metalium_arch_switch setting =
        ggml_metalium_env_switch("GGML_METALIUM_HC_STREAM_POST");
    return setting;
}

} // namespace

std::optional<ttnn::Tensor> ggml_metalium_hc_stream_post(ggml_backend_metalium_context * ctx, const ttnn::Tensor & x,
                                                         const ttnn::Tensor & weights, const ttnn::Tensor & residual, uint32_t hc) {
    const char * refusal = ttggml::hc_stream_post_operand_refusal(x, weights, residual, hc);
    if (refusal == nullptr) {
        refusal = ggml_metalium_hc_stream_post_refusal(post_switch(), ctx->dev_ctx->admission);
    }
    if (refusal != nullptr) {
        metalium_log_once(fmt::format("hc stream post: not taken: {}", refusal));
        return std::nullopt;
    }
    metalium_log_once(fmt::format("hc stream post: {} streams of [{}] token rows written in one program", hc,
                                  residual.logical_shape()));
    return ttggml::hc_stream_post(x, weights, residual, hc);
}
