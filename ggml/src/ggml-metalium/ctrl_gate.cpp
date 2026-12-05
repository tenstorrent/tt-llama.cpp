// SPDX-License-Identifier: MIT

// The ctrl_gate program (ctrl_gate.hpp) and the fusion's run (compiler.cpp CtrlGateLowering). Per op it is the norm_concat
// program (or two norms and a concat) and the down projection's matmul.

#include "ctrl_gate.hpp"

#include "ggml-metalium-internal.hpp"
#include "norm-concat.hpp"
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
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "utils.hpp"

#include <fmt/format.h>

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace {

constexpr uint32_t tile_side = tt::constants::TILE_HEIGHT;

bool dram_tiles(const Tensor& t) {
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

// The group: the largest divisor of the W / 32 tile columns at most GGML_METALIUM_CTRL_GATE_CORES (default 12, at most 32:
// the rows of a gather tile) and the grid
uint32_t group_of(uint32_t w_tiles, uint32_t grid_cores) {
    static const uint32_t cap = [] {
        const char * v = std::getenv("GGML_METALIUM_CTRL_GATE_CORES");
        const int n = v != nullptr ? std::atoi(v) : 12;
        return static_cast<uint32_t>(n >= 1 ? std::min(n, 32) : 1);
    }();
    uint32_t g = 1;
    for (uint32_t d = 1; d <= w_tiles && d <= cap && d <= grid_cores; ++d) {
        if (w_tiles % d == 0) {
            g = d;
        }
    }
    return g;
}

} // namespace

const char * ctrl_gate_operand_refusal(const Tensor& a, const Tensor& b, const Tensor& w) {
    if (!dram_tiles(a) || !dram_tiles(b) || !dram_tiles(w)) {
        return "a, b and w must be FLOAT32 or BFLOAT16 32 x 32 tiles, DRAM interleaved";
    }
    const auto as = a.logical_shape(), bs = b.logical_shape(), ws = w.logical_shape();
    if (!one_row(as) || !one_row(bs) || as[-1] != bs[-1] || as[-1] % tile_side != 0 || as[-1] == 0) {
        return "a and b must be one row each of the same width W, a multiple of 32";
    }
    if (ws.rank() < 2 || ws[-1] != 2 * as[-1] || (ws[-2] != 32 && ws[-2] != 64)) {
        return "w must be [N, 2 W] with N 32 or 64";
    }
    for (size_t d = 0; d + 2 < ws.rank(); ++d) {
        if (ws[d] != 1) {
            return "w must be one matrix";
        }
    }
    return nullptr;
}

namespace ctrl_gate_device {

CtrlGateDeviceOperation::program_factory_t CtrlGateDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::CtrlGateProgramFactory{};
}

void CtrlGateDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = ctrl_gate_operand_refusal(t.a, t.b, t.w);
    TT_FATAL(refusal == nullptr && (a.out_dtype == DataType::BFLOAT16 || a.out_dtype == DataType::FLOAT32), "ctrl_gate: {}",
             refusal ? refusal : "the output must be BFLOAT16 or FLOAT32");
}

void CtrlGateDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

CtrlGateDeviceOperation::spec_return_value_t CtrlGateDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return TensorSpec(ttnn::Shape({1, 1, 1, t.w.logical_shape()[-2]}),
                      TensorLayout(a.out_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

CtrlGateDeviceOperation::tensor_return_value_t CtrlGateDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.a.device());
}

ttsl::hash::hash_t CtrlGateDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<CtrlGateDeviceOperation>,
        std::bit_cast<uint32_t>(a.eps_a), std::bit_cast<uint32_t>(a.eps_b), a.out_dtype, t.a.tensor_spec(), t.b.tensor_spec(),
        t.w.tensor_spec());
}

namespace program {

CtrlGateProgramFactory::cached_program_t CtrlGateProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    IDevice* device = t.a.device();
    const uint32_t W = t.a.logical_shape()[-1];
    const uint32_t w_tiles = W / tile_side, n_tiles = t.w.logical_shape()[-2] / tile_side;
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t group = group_of(w_tiles, static_cast<uint32_t>(grid.x * grid.y)), w = w_tiles / group;
    const uint32_t parts = 2 + 2 * n_tiles;   // x.x of a and b, then a w_a^T and b w_b^T by output tile
    const CoreRangeSet all_cores = num_cores_to_corerangeset(group, grid, true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, group, true);

    const auto format = [](const Tensor& x) { return datatype_to_dataformat_converter(x.dtype()); };
    const tt::DataFormat a_format = format(t.a), b_format = format(t.b), w_format = format(t.w), f32 = tt::DataFormat::Float32,
                         o_format = datatype_to_dataformat_converter(a.out_dtype);
    const uint32_t a_bytes = tt::tile_size(a_format), b_bytes = tt::tile_size(b_format), w_bytes = tt::tile_size(w_format),
                   f_bytes = tt::tile_size(f32), o_bytes = tt::tile_size(o_format);
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat f, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, f}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, w, a_format, a_bytes);               // the core's tiles of a
    make_cb(CB::c_1, w, b_format, b_bytes);               // of b
    make_cb(CB::c_2, n_tiles * w, w_format, w_bytes);     // w_a's tiles (n, the core's columns), n major
    make_cb(CB::c_3, n_tiles * w, w_format, w_bytes);     // w_b's
    make_cb(CB::c_4, parts, f32, f_bytes);                // the core's partial tiles
    make_cb(CB::c_5, parts, f32, f_bytes);                // root: the gather tiles, core k's partial row 0 in row k
    make_cb(CB::c_6, 2, f32, f_bytes);                    // root: r_a and r_b
    make_cb(CB::c_16, n_tiles, o_format, o_bytes);        // root: the result
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest[CB::c_5] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[CB::c_6] = UnpackToDestMode::UnpackToDestFp32;
    const uint32_t partial_sem = CreateSemaphore(program, all_cores, 0);

    std::vector<uint32_t> reader_accessors;
    for (const Tensor* x : {&t.a, &t.b, &t.w}) {
        TensorAccessorArgs(*x->buffer()).append_to(reader_accessors);
    }
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    KernelHandle reader = CreateMetaliumKernel(program, "ctrl_gate_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"w_tiles", w_tiles}, {"n_tiles", n_tiles}, {"a_bytes", a_bytes}, {"b_bytes", b_bytes},
                               {"w_bytes", w_bytes}, {"group", group}, {"parts", parts}, {"partial_sem", partial_sem}}});
    KernelHandle writer = CreateMetaliumKernel(program, "ctrl_gate_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"n_tiles", n_tiles}, {"o_bytes", o_bytes}, {"parts", parts}, {"partial_sem", partial_sem}}});
    KernelHandle compute = CreateMetaliumKernel(program, "ctrl_gate_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"n_tiles", n_tiles}, {"parts", parts},
                               {"inv_width", std::bit_cast<uint32_t>(1.0f / static_cast<float>(W))},
                               {"eps_a", std::bit_cast<uint32_t>(a.eps_a)}, {"eps_b", std::bit_cast<uint32_t>(a.eps_b)}}});
    const CoreCoord root = device->worker_core_from_logical_core(cores[0]);
    for (uint32_t m = 0; m < group; ++m) {
        SetRuntimeArgs(program, reader, cores[m], std::vector<uint32_t>{static_cast<uint32_t>(t.a.buffer()->address()),
            static_cast<uint32_t>(t.b.buffer()->address()), static_cast<uint32_t>(t.w.buffer()->address()), m * w, w, m});
        SetRuntimeArgs(program, writer, cores[m], std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), m,
            static_cast<uint32_t>(root.x), static_cast<uint32_t>(root.y)});
        SetRuntimeArgs(program, compute, cores[m], std::vector<uint32_t>{w, m});
    }
    return {std::move(program), shared_variables_t{reader, writer, cores}};
}

void CtrlGateProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreCoord& core : vars.cores) {
        auto& reader = GetRuntimeArgs(program, vars.reader, core);
        reader[0] = static_cast<uint32_t>(t.a.buffer()->address());
        reader[1] = static_cast<uint32_t>(t.b.buffer()->address());
        reader[2] = static_cast<uint32_t>(t.w.buffer()->address());
        GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
    }
}

} // namespace program

} // namespace ctrl_gate_device

ttnn::Tensor ctrl_gate(const Tensor& a, const Tensor& b, const Tensor& w, float eps_a, float eps_b, DataType out_dtype) {
    return ttnn::device_operation::detail::launch<ctrl_gate_device::CtrlGateDeviceOperation>(
        ctrl_gate_device::operation_attributes_t{eps_a, eps_b, out_dtype}, ctrl_gate_device::tensor_args_t{a, b, w});
}

} // namespace ttggml

void ggml_metalium_ctrl_gate_run(ggml_backend_metalium_context * ctx, const ggml_metalium_ctrl_gate_site & site)
{
    auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    const uint32_t W = static_cast<uint32_t>(site.gate.src[0]->ne[0]), N = static_cast<uint32_t>(site.w->ne[1]);
    const auto shaped = [](const ggml_tensor * node, const ttnn::Shape & shape) {
        const std::shared_ptr<ttnn::Tensor> t = realize_ggml_view(node);
        return t->logical_shape() == shape ? *t : ttnn::reshape(*t, shape);
    };
    const ttnn::Tensor a = shaped(site.gate.src[0], ttnn::Shape({1, 1, 1, W}));
    const ttnn::Tensor b = shaped(site.gate.src[1], ttnn::Shape({1, 1, 1, W}));
    const ttnn::Tensor w = shaped(site.w, ttnn::Shape({1, 1, N, 2 * W}));
    const tt::tt_metal::DataType mapping = ggml_metalium_precise_mode() ? ggml2tt_type_for_tensor(site.root, ctx->device->arch())
                                                                        : ggml2tt_type(site.root->type, ctx->device->arch());
    const tt::tt_metal::DataType out_dtype = mapping == tt::tt_metal::DataType::FLOAT32 ? mapping : tt::tt_metal::DataType::BFLOAT16;
    if (const char * refusal = ttggml::ctrl_gate_operand_refusal(a, b, w)) {
        // the gate input as its own node computes it, then the matmul as its own node
        metalium_log_once(fmt::format("ctrl_gate {} runs per op: {} (w {}, sharded {})", site.root->name, refusal, w.dtype(),
                                      w.is_sharded()));
        ggml_metalium_norm_concat_run(ctx, site.gate);
        ggml_metalium_run_mul_mat(ctx, site.root);
        return;
    }
    metalium_log_once(fmt::format("ctrl_gate: one program, two rows of {} into {} ({} weight)", W, N, w.dtype()));
    ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(
        ttggml::ctrl_gate(a, b, w, site.gate.eps[0], site.gate.eps[1], out_dtype), site.root));
}
