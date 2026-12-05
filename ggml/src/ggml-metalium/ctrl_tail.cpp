// SPDX-License-Identifier: MIT

// The ctrl_tail path: Inkling 2's loop-controller tail (ctrl-tail.hpp) as one program (ctrl_tail.hpp). Per op it is the
// forget and gain matmuls and the tail's elementwise chain (three programs).

#include "ctrl_tail.hpp"

#include <algorithm>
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
// output tiles a core: one where the grid holds a core per output tile (Inkling 2's 72), else two
constexpr uint32_t wide_tiles_per_core = 2;
uint32_t tiles_per_core_of(uint32_t n_tiles, uint32_t grid_cores) {
    return n_tiles <= grid_cores ? 1u : wide_tiles_per_core;
}

bool dram_tiles(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && t.tensor_spec().tile().get_height() == tile_side &&
        t.tensor_spec().tile().get_width() == tile_side;
}

bool float_dtype(DataType d) { return d == DataType::BFLOAT16 || d == DataType::FLOAT32; }

// The program starts the hardware in matmul's operand order (SrcOrder::Reverse): block-float weights unpack right on SrcA
// (with the regular order they measured NMSE ~1.5).
bool weight_dtype(DataType d) {
    return d == DataType::BFLOAT16 || d == DataType::BFLOAT8_B || d == DataType::BFLOAT4_B;
}

bool one_matrix(const ttnn::Shape& s) {
    for (size_t d = 0; d + 2 < s.rank(); ++d) {
        if (s[d] != 1) {
            return false;
        }
    }
    return s.rank() >= 2;
}

} // namespace

const char * ctrl_tail_operand_refusal(const Tensor& gate, const Tensor& w_forget, const Tensor& w_gain, const Tensor& cur,
                                       const Tensor& msg) {
    if (!dram_tiles(gate) || !dram_tiles(w_forget) || !dram_tiles(w_gain) || !dram_tiles(cur) || !dram_tiles(msg)) {
        return "every operand must be 32 x 32 tiles, DRAM interleaved";
    }
    if (!float_dtype(gate.dtype()) || cur.dtype() != DataType::BFLOAT16 || msg.dtype() != DataType::BFLOAT16 ||
        !weight_dtype(w_forget.dtype()) || w_gain.dtype() != w_forget.dtype()) {
        return "gate must be FLOAT32 or BFLOAT16, cur and msg BFLOAT16 (an FP32 tile unpacked to the destination after the "
               "product lands wrong), the weights BFLOAT16, BFLOAT8_B or BFLOAT4_B of one dtype";
    }
    const auto gs = gate.logical_shape(), fs = w_forget.logical_shape(), cs = cur.logical_shape();
    const uint32_t K = gs[-1], N = cs[-1];
    if (!one_matrix(gs) || gs[-2] != 1 || !one_matrix(cs) || cs[-2] != 1 || msg.logical_shape() != cs || !one_matrix(fs) ||
        fs[-2] != N || fs[-1] != K || w_gain.logical_shape() != fs || K % tile_side != 0 || N % tile_side != 0 || K == 0 ||
        N == 0 || K > 1024) {
        return "gate must be [1, K], the weights [N, K], cur and msg [1, N], K and N multiples of 32, K at most 1024";
    }
    return nullptr;
}

namespace ctrl_tail_device {

CtrlTailDeviceOperation::program_factory_t CtrlTailDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::CtrlTailProgramFactory{};
}

void CtrlTailDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = ctrl_tail_operand_refusal(t.gate, t.w_forget, t.w_gain, t.cur, t.msg);
    TT_FATAL(refusal == nullptr && float_dtype(a.out_dtype), "ctrl_tail: {}",
             refusal ? refusal : "the output must be BFLOAT16 or FLOAT32");
}

void CtrlTailDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

CtrlTailDeviceOperation::spec_return_value_t CtrlTailDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return TensorSpec(ttnn::Shape({1, 1, 1, t.cur.logical_shape()[-1]}),
                      TensorLayout(a.out_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

CtrlTailDeviceOperation::tensor_return_value_t CtrlTailDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.cur.device());
}

ttsl::hash::hash_t CtrlTailDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<CtrlTailDeviceOperation>, a.out_dtype,
        t.gate.tensor_spec(), t.w_forget.tensor_spec(), t.w_gain.tensor_spec(), t.cur.tensor_spec(), t.msg.tensor_spec());
}

namespace program {

CtrlTailProgramFactory::cached_program_t CtrlTailProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    const uint32_t K = t.gate.logical_shape()[-1], N = t.cur.logical_shape()[-1];
    const uint32_t k_tiles = K / tile_side, n_tiles = N / tile_side;
    const CoreCoord grid = t.cur.device()->compute_with_storage_grid_size();
    const uint32_t tiles_per_core = tiles_per_core_of(n_tiles, static_cast<uint32_t>(grid.x * grid.y));
    const uint32_t n_cores = (n_tiles + tiles_per_core - 1) / tiles_per_core;
    TT_FATAL(n_cores <= grid.x * grid.y, "ctrl_tail: {} cores over a {} x {} grid", n_cores, grid.x, grid.y);
    const CoreRangeSet all_cores = num_cores_to_corerangeset(n_cores, grid, true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, n_cores, true);

    const auto format = [](const Tensor& x) { return datatype_to_dataformat_converter(x.dtype()); };
    const tt::DataFormat g_format = format(t.gate), w_format = format(t.w_forget), c_format = format(t.cur),
                         m_format = format(t.msg), o_format = datatype_to_dataformat_converter(a.out_dtype);
    const uint32_t g_bytes = tt::tile_size(g_format), w_bytes = tt::tile_size(w_format), c_bytes = tt::tile_size(c_format),
                   m_bytes = tt::tile_size(m_format), o_bytes = tt::tile_size(o_format);
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat f, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, f}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, k_tiles, g_format, g_bytes);         // the gate, held
    make_cb(CB::c_1, 2 * k_tiles, w_format, w_bytes);     // w_forget's K tiles of one output tile, double-buffered
    make_cb(CB::c_2, 2 * k_tiles, w_format, w_bytes);     // w_gain's
    make_cb(CB::c_3, 2, c_format, c_bytes);               // cur
    make_cb(CB::c_4, 2, m_format, m_bytes);               // msg
    make_cb(CB::c_16, 2, o_format, o_bytes);

    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (c_format == tt::DataFormat::Float32) {
        unpack_to_dest[CB::c_3] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (m_format == tt::DataFormat::Float32) {
        unpack_to_dest[CB::c_4] = UnpackToDestMode::UnpackToDestFp32;
    }

    std::vector<uint32_t> reader_accessors;
    for (const Tensor* x : {&t.gate, &t.w_forget, &t.w_gain, &t.cur, &t.msg}) {
        TensorAccessorArgs(*x->buffer()).append_to(reader_accessors);
    }
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    KernelHandle reader = CreateMetaliumKernel(program, "ctrl_tail_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"k_tiles", k_tiles}, {"g_bytes", g_bytes}, {"w_bytes", w_bytes}, {"c_bytes", c_bytes},
                               {"m_bytes", m_bytes}}});
    KernelHandle writer = CreateMetaliumKernel(program, "ctrl_tail_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"o_bytes", o_bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "ctrl_tail_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false, .named_compile_args = {{"k_tiles", k_tiles}}});
    for (uint32_t i = 0; i < n_cores; ++i) {
        const uint32_t first = i * tiles_per_core, count = std::min(n_tiles, first + tiles_per_core) - first;
        SetRuntimeArgs(program, reader, cores[i], std::vector<uint32_t>{
            static_cast<uint32_t>(t.gate.buffer()->address()), static_cast<uint32_t>(t.w_forget.buffer()->address()),
            static_cast<uint32_t>(t.w_gain.buffer()->address()), static_cast<uint32_t>(t.cur.buffer()->address()),
            static_cast<uint32_t>(t.msg.buffer()->address()), first, count});
        SetRuntimeArgs(program, writer, cores[i], std::vector<uint32_t>{
            static_cast<uint32_t>(output.buffer()->address()), first, count});
        SetRuntimeArgs(program, compute, cores[i], std::vector<uint32_t>{count});
    }
    return {std::move(program), shared_variables_t{reader, writer, cores}};
}

void CtrlTailProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreCoord& core : vars.cores) {
        auto& reader = GetRuntimeArgs(program, vars.reader, core);
        reader[0] = static_cast<uint32_t>(t.gate.buffer()->address());
        reader[1] = static_cast<uint32_t>(t.w_forget.buffer()->address());
        reader[2] = static_cast<uint32_t>(t.w_gain.buffer()->address());
        reader[3] = static_cast<uint32_t>(t.cur.buffer()->address());
        reader[4] = static_cast<uint32_t>(t.msg.buffer()->address());
        GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
    }
}

} // namespace program

} // namespace ctrl_tail_device

ttnn::Tensor ctrl_tail(const Tensor& gate, const Tensor& w_forget, const Tensor& w_gain, const Tensor& cur, const Tensor& msg,
                       DataType out_dtype) {
    return ttnn::device_operation::detail::launch<ctrl_tail_device::CtrlTailDeviceOperation>(
        ctrl_tail_device::operation_attributes_t{out_dtype},
        ctrl_tail_device::tensor_args_t{gate, w_forget, w_gain, cur, msg});
}

} // namespace ttggml
