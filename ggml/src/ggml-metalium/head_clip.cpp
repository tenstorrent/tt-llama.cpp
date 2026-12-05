// SPDX-License-Identifier: MIT

// The head_clip path: Inkling 2's per-head norm clip (head-clip.hpp) as one program (head_clip.hpp). Per op it is the
// scale's multiply, the square, the row sum (three programs), the norm's tail and the clip's multiply.

#include "head_clip.hpp"

#include <algorithm>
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
#include "config.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace {

constexpr uint32_t tile_side = tt::constants::TILE_HEIGHT;

bool float_tiles(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32) &&
        t.tensor_spec().tile().get_height() == tile_side && t.tensor_spec().tile().get_width() == tile_side;
}

bool one_plane(const ttnn::Shape& s) {
    for (size_t d = 0; d + 2 < s.rank(); ++d) {
        if (s[d] != 1) {
            return false;
        }
    }
    return s.rank() >= 2;
}

} // namespace

const char * head_clip_operand_refusal(const Tensor& x, const Tensor * scale, uint32_t row_heads, bool scale_plane) {
    if (!float_tiles(x) || (scale != nullptr && !float_tiles(*scale))) {
        return "x and the scale must be FLOAT32 or BFLOAT16 32 x 32 tiles, DRAM interleaved";
    }
    const auto xs = x.logical_shape();
    const uint32_t H = row_heads != 0 ? row_heads : xs[-2];
    const uint32_t D = row_heads != 0 ? xs[-1] / row_heads : xs[-1];
    if (row_heads != 0 && (!one_plane(xs) || xs[-2] != 1 || xs[-1] % row_heads != 0 || row_heads > tile_side)) {
        return "a row x must be one row of row_heads heads side by side, at most 32 heads";
    }
    if (!one_plane(xs) || H == 0 || H > tile_side || D % 16 != 0 || D == 0 || D > 1024) {
        return "x must be one [H, D] plane, H at most 32, D a multiple of 16 up to 1024";
    }
    if (scale != nullptr && (!one_plane(scale->logical_shape()) || scale->logical_shape()[-2] != (scale_plane ? H : 1u) ||
                             scale->logical_shape()[-1] != D)) {
        return "the scale must be one row of D values or an [H, D] plane";
    }
    return nullptr;
}

namespace head_clip_device {

HeadClipDeviceOperation::program_factory_t HeadClipDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::HeadClipProgramFactory{};
}

void HeadClipDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = head_clip_operand_refusal(t.x, a.scaled ? &t.scale : nullptr, a.row_heads, a.scale_plane);
    TT_FATAL(!a.has_tau || float_tiles(t.tau), "head_clip: tau must be FLOAT32 or BFLOAT16 tiles, DRAM interleaved");
    TT_FATAL(refusal == nullptr && (a.out_dtype == DataType::BFLOAT16 || a.out_dtype == DataType::FLOAT32),
             "head_clip: {} (x {} {})", refusal ? refusal : "the output must be BFLOAT16 or FLOAT32", t.x.logical_shape(), t.x.dtype());
}

void HeadClipDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

HeadClipDeviceOperation::spec_return_value_t HeadClipDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const auto xs = t.x.logical_shape();
    const uint32_t H = a.row_heads != 0 ? a.row_heads : xs[-2];
    const uint32_t D = a.row_heads != 0 ? xs[-1] / a.row_heads : xs[-1];
    const MemoryConfig memory = a.placed
        ? MemoryConfig(TensorMemoryLayout::BLOCK_SHARDED, BufferType::L1,
                       ShardSpec(CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{0, 0})), {tile_side, (D + tile_side - 1) / tile_side * tile_side},
                                 ShardOrientation::ROW_MAJOR))
        : ttnn::DRAM_MEMORY_CONFIG;
    return TensorSpec(ttnn::Shape({1, 1, H, D}), TensorLayout(a.out_dtype, PageConfig(Layout::TILE), memory));
}

HeadClipDeviceOperation::tensor_return_value_t HeadClipDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t HeadClipDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<HeadClipDeviceOperation>,
        std::bit_cast<uint32_t>(a.eps), std::bit_cast<uint32_t>(a.threshold), a.scaled, a.out_dtype, a.placed, a.row_heads, a.scale_plane, a.rms, a.has_tau, t.x.tensor_spec(),
        t.scale.tensor_spec(), t.tau.tensor_spec());
}

namespace program {

HeadClipProgramFactory::cached_program_t HeadClipProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    const uint32_t H = a.row_heads != 0 ? a.row_heads : t.x.logical_shape()[-2];
    const uint32_t D = a.row_heads != 0 ? t.x.logical_shape()[-1] / a.row_heads : t.x.logical_shape()[-1];
    const uint32_t cols = (D + tile_side - 1) / tile_side;
    // GGML_METALIUM_HEAD_CLIP_HEADS: heads a core (default 1: Inkling 2 tg128 median 36.59 ms vs 36.64 at 2, 36.92 at 4); 0 keeps
    // one core
    static const uint32_t per_core = static_cast<uint32_t>(ggml_metalium_env_int("GGML_METALIUM_HEAD_CLIP_HEADS", 1, 0, 32));
    IDevice * device = t.x.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t groups = per_core == 0 ? 1u
        : std::min<uint32_t>((H + per_core - 1) / per_core, static_cast<uint32_t>(grid.x * grid.y));
    const uint32_t per = (H + groups - 1) / groups;
    const CoreRangeSet cores = num_cores_to_corerangeset(groups, grid, /*row_wise=*/true);
    const std::vector<CoreCoord> core_list = corerange_to_cores(cores, groups, /*row_wise=*/true);

    const tt::DataFormat f32 = tt::DataFormat::Float32;
    const tt::DataFormat x_format = datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat s_format = datatype_to_dataformat_converter(t.scale.dtype());
    const tt::DataFormat o_format = datatype_to_dataformat_converter(a.out_dtype);
    const uint32_t x_bytes = tt::tile_size(x_format), s_bytes = tt::tile_size(s_format), o_bytes = tt::tile_size(o_format),
                   f_bytes = tt::tile_size(f32);
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, cores, CircularBufferConfig(tiles * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, cols, x_format, x_bytes);   // the row of x tiles, held for both passes
    make_cb(CB::c_1, cols, s_format, s_bytes);   // the scale, values in row 0
    make_cb(CB::c_2, 1, f32, f_bytes);           // the factor, in column 0
    make_cb(CB::c_16, groups > 1 ? cols : 2, o_format, o_bytes);   // several groups: the tiles held for the gather
    const tt::DataFormat t_format = datatype_to_dataformat_converter(t.tau.dtype());
    if (a.has_tau) {
        make_cb(CB::c_4, 1, t_format, tt::tile_size(t_format));   // tau's tile, read
        make_cb(CB::c_5, 1, f32, f_bytes);                        // tau down column 0
    }
    if (a.row_heads != 0) {
        make_cb(CB::c_3, 1, x_format, H * (D / 16) * 64 + 64);   // the gathered face rows, 64 B each
    }

    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest[CB::c_2] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest[CB::c_5] = UnpackToDestMode::UnpackToDestFp32;
    if (x_format == f32) {
        unpack_to_dest[CB::c_0] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (s_format == f32) {
        unpack_to_dest[CB::c_1] = UnpackToDestMode::UnpackToDestFp32;
    }

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.scale.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.tau.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    KernelHandle reader = CreateMetaliumKernel(program, "head_clip_reader", cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"col_tiles", cols}, {"heads", H}, {"width", D}, {"scaled", a.scaled ? 1u : 0u},
                               {"x_bytes", x_bytes}, {"s_bytes", s_bytes}, {"x_elem", x_format == f32 ? 4u : 2u},
                               {"row_heads", a.row_heads}, {"has_tau", a.has_tau ? 1u : 0u},
                               {"t_bytes", tt::tile_size(t_format)}, {"t_elem", t_format == f32 ? 4u : 2u}}});
    const uint32_t packed_sem = CreateSemaphore(program, cores, 0), done_sem = CreateSemaphore(program, cores, 0);
    KernelHandle writer = CreateMetaliumKernel(program, "head_clip_writer", cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"col_tiles", cols}, {"tile_bytes", o_bytes}, {"groups", groups},
                               {"o_elem", o_format == f32 ? 4u : 2u}, {"packed_sem", packed_sem}, {"done_sem", done_sem}}});
    CreateMetaliumKernel(program, "head_clip_compute", cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"col_tiles", cols}, {"scaled", a.scaled ? (a.scale_plane ? 2u : 1u) : 0u},
                               {"eps", std::bit_cast<uint32_t>(a.eps)},
                               {"threshold", std::bit_cast<uint32_t>(a.rms ? 1.0f / static_cast<float>(D) : a.threshold)},
                               {"rms", a.rms ? 1u : 0u}, {"has_tau", a.has_tau ? 1u : 0u}}});
    std::vector<uint32_t> noc_xy;   // the cores' NOC coordinates, first core first
    for (const CoreCoord & c : core_list) {
        const CoreCoord v = device->worker_core_from_logical_core(c);
        noc_xy.push_back(static_cast<uint32_t>(v.x));
        noc_xy.push_back(static_cast<uint32_t>(v.y));
    }
    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t h0 = std::min(g * per, H), h1 = std::min(h0 + per, H);
        SetRuntimeArgs(program, reader, core_list[g], std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(t.scale.buffer()->address()), static_cast<uint32_t>(t.tau.buffer()->address()), h0, h1});
        std::vector<uint32_t> w{static_cast<uint32_t>(output.buffer()->address()), h0, h1, g};
        w.insert(w.end(), noc_xy.begin(), noc_xy.end());
        SetRuntimeArgs(program, writer, core_list[g], w);
    }
    return {std::move(program), shared_variables_t{reader, writer, core_list}};
}

void HeadClipProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreCoord & core : vars.cores) {
        auto& reader = GetRuntimeArgs(program, vars.reader, core);
        reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
        reader[1] = static_cast<uint32_t>(t.scale.buffer()->address());
        reader[2] = static_cast<uint32_t>(t.tau.buffer()->address());
        GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
    }
}

} // namespace program

} // namespace head_clip_device

ttnn::Tensor head_clip(const Tensor& x, const Tensor * scale, float eps, float threshold, DataType out_dtype, bool placed,
                       uint32_t row_heads, bool scale_plane, bool rms, const Tensor * tau) {
    return ttnn::device_operation::detail::launch<head_clip_device::HeadClipDeviceOperation>(
        head_clip_device::operation_attributes_t{eps, threshold, scale != nullptr, out_dtype, placed, row_heads, scale_plane, rms,
                                                 tau != nullptr},
        head_clip_device::tensor_args_t{x, scale != nullptr ? *scale : x, tau != nullptr ? *tau : x});
}

} // namespace ttggml
