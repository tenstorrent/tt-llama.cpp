// SPDX-License-Identifier: MIT

// The hc_post_norm path: one token's gated identity-comb DSV4_HC_POST and the next module's per-stream RMS norm and weight
// (MUL(RMS_NORM(post), gamma)) as one program, ttggml::hc_post_norm. Apart they run the post (a transpose, a broadcast
// multiply with the gate's activations, an add), the norm (reshard, layer norm, reshard) and the weight multiply: six
// programs over the same 4 x n values.

#include "hc_post_norm.hpp"

#include "ggml-metalium-internal.hpp"
#include "compute-policy.hpp"
#include "hc-stream-norm-split-plan.hpp"

#include <algorithm>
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
// the L1 the program's buffers may take a core
constexpr uint64_t l1_limit_bytes = 1024 * 1024;

bool float_tiles_in_dram(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32) &&
        t.tensor_spec().tile().get_height() == tile_side && t.tensor_spec().tile().get_width() == tile_side;
}

// One tile row [1, 1, rows, width] (rows at most 32), width whole tiles.
bool one_tile_row(const Tensor& t, uint32_t rows, uint32_t width) {
    const auto s = t.logical_shape(), p = t.padded_shape();
    return s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] == rows && s[3] == width && p[2] == tile_side && p[3] == width;
}

// The core plan: a rectangle of gx x gy cores (the scales go back as one multicast), core k (row-major) taking tile columns
// [col0(k), col0(k) + width(k)) of the one tile row, at most max_tiles a core.
constexpr uint32_t max_tiles = 3;

struct post_norm_plan {
    uint32_t gx = 0, gy = 0;
    ggml_metalium_hc_stream_norm_split_plan cols;   // the column split over gx x gy cores
    uint32_t group() const { return gx * gy; }
};

post_norm_plan plan_of(const Tensor& x, uint32_t n_cols) {
    static const uint32_t tiles_a_core = [] {
        const char * v = std::getenv("GGML_METALIUM_HC_POST_NORM_TILES");
        const int t = v != nullptr ? std::atoi(v) : 2;
        return static_cast<uint32_t>(t >= 1 && t <= (int) max_tiles ? t : 2);
    }();
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    post_norm_plan p;
    const uint32_t want = (n_cols + tiles_a_core - 1) / tiles_a_core;
    p.gx = std::min<uint32_t>(grid.x, want);
    p.gy = std::min<uint32_t>(grid.y, (want + p.gx - 1) / p.gx);
    if (p.group() > n_cols) {
        p.gy = std::max<uint32_t>(1, n_cols / p.gx);
    }
    const uint32_t g = p.group();
    if (g < 2) {
        return post_norm_plan{};
    }
    p.cols.group = g;
    p.cols.per = n_cols / g;
    p.cols.extra = n_cols % g;
    p.cols.max_width = p.cols.per + (p.cols.extra > 0 ? 1 : 0);
    if (p.cols.max_width > max_tiles || p.cols.per == 0) {
        return post_norm_plan{};
    }
    return p;
}

uint32_t tile_bytes_of(const Tensor& t) {
    return tt::tile_size(datatype_to_dataformat_converter(t.dtype()));
}

} // namespace

const char * hc_post_norm_operand_refusal(const Tensor& x, const Tensor& residual, const Tensor& rows, const Tensor& gamma,
                                          uint32_t hc, uint32_t first) {
    if (!float_tiles_in_dram(x) || !float_tiles_in_dram(residual) || !float_tiles_in_dram(rows) || !float_tiles_in_dram(gamma)) {
        return "x, the residual, the gate rows and gamma must be BFLOAT16 or FLOAT32 32 x 32 tiles, DRAM interleaved";
    }
    if (x.device()->arch() != tt::ARCH::BLACKHOLE) {
        return "the program's SFPU broadcasts and reduces are built for Blackhole";
    }
    if (hc < 2 || hc % 4 != 0 || hc > 16) {
        return "the streams must number 4, 8, 12 or 16 (16-byte runs of sums a core in the gather tile)";
    }
    const uint32_t n = x.logical_shape()[-1];
    if (n == 0 || n % tile_side != 0 || !one_tile_row(x, 1, n) || !one_tile_row(residual, hc, n) || !one_tile_row(gamma, hc, n)) {
        return "x must be [1, 1, 1, n], the residual and gamma [1, 1, hc, n], n a multiple of 32";
    }
    const auto rs = rows.logical_shape();
    if (rs.rank() != 4 || rs[0] != 1 || rs[1] != 1 || rs[2] != 1 || first + hc > rs[3] || rows.padded_shape()[2] != tile_side) {
        return "the gate rows must be one row [1, 1, 1, m] holding the hc stream weights at first";
    }
    const post_norm_plan plan = plan_of(x, n / tile_side);
    if (plan.group() == 0) {
        return "the columns do not split over a rectangle of cores at most 3 tiles a core";
    }
    const uint32_t groups = (plan.group() + tile_side - 1) / tile_side;
    if (groups > 3 || groups * hc > 16) {
        return "the cores' sums do not fit 16 columns of one gather tile in at most 3 groups";
    }
    const uint64_t f32 = tt::tile_size(tt::DataFormat::Float32);
    const uint64_t w = plan.cols.max_width;
    const uint64_t bytes = w * (tile_bytes_of(x) + 2 * tile_bytes_of(residual) + tile_bytes_of(gamma) + f32) +
        2 * tile_bytes_of(rows) + 10 * f32;
    if (bytes > l1_limit_bytes) {
        return "a core's held tiles exceed its L1 share";
    }
    return nullptr;
}

namespace hc_post_norm_device {

HcPostNormDeviceOperation::program_factory_t HcPostNormDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::HcPostNormProgramFactory{};
}

void HcPostNormDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = hc_post_norm_operand_refusal(t.x, t.residual, t.rows, t.gamma, a.hc, a.first);
    TT_FATAL(refusal == nullptr, "hc_post_norm: {} (x {} {}, residual {} {}, rows {} {}, gamma {} {})", refusal ? refusal : "",
             t.x.logical_shape(), t.x.dtype(), t.residual.logical_shape(), t.residual.dtype(), t.rows.logical_shape(),
             t.rows.dtype(), t.gamma.logical_shape(), t.gamma.dtype());
}

void HcPostNormDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

HcPostNormDeviceOperation::spec_return_value_t HcPostNormDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    const TensorSpec spec(t.residual.logical_shape(),
                          TensorLayout(t.residual.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    return {spec, spec};
}

HcPostNormDeviceOperation::tensor_return_value_t HcPostNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    tensor_return_value_t out;
    for (const TensorSpec& spec : compute_output_specs(a, t)) {
        out.push_back(create_device_tensor(spec, t.x.device()));
    }
    return out;
}

ttsl::hash::hash_t HcPostNormDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<HcPostNormDeviceOperation>, a.hc, a.first,
                                                      std::bit_cast<uint32_t>(a.inner), std::bit_cast<uint32_t>(a.outer),
                                                      std::bit_cast<uint32_t>(a.eps), t.x.tensor_spec(),
                                                      t.residual.tensor_spec(), t.rows.tensor_spec(), t.gamma.tensor_spec());
}

namespace program {

HcPostNormProgramFactory::cached_program_t HcPostNormProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    IDevice* device = t.x.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t n = t.x.logical_shape()[-1], cols = n / tile_side;
    const post_norm_plan plan = plan_of(t.x, cols);
    const uint32_t group = plan.group();
    const CoreRange rect({0, 0}, {plan.gx - 1, plan.gy - 1});
    const CoreRangeSet all_cores(rect);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, group, true);
    const uint32_t groups = (group + tile_side - 1) / tile_side;

    const tt::DataFormat f32 = tt::DataFormat::Float32;
    const tt::DataFormat x_format = datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat res_format = datatype_to_dataformat_converter(t.residual.dtype());
    const tt::DataFormat rows_format = datatype_to_dataformat_converter(t.rows.dtype());
    const tt::DataFormat g_format = datatype_to_dataformat_converter(t.gamma.dtype());
    const uint32_t f32_bytes = tt::tile_size(f32), x_bytes = tt::tile_size(x_format), res_bytes = tt::tile_size(res_format),
                   rows_bytes = tt::tile_size(rows_format), g_bytes = tt::tile_size(g_format);
    const uint32_t w = plan.cols.max_width;
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, w, x_format, x_bytes);          // x's tiles of the core's columns (row 0)
    make_cb(CB::c_1, w, res_format, res_bytes);      // the residual's tiles
    make_cb(CB::c_2, w, g_format, g_bytes);          // gamma's tiles
    make_cb(CB::c_3, 1, rows_format, rows_bytes);    // the gate rows: row s every column rows[first + s], others 0
    make_cb(CB::c_5, w, f32, f32_bytes);             // r, held through both passes
    make_cb(CB::c_6, 1, f32, f32_bytes);             // the core's row sums of squares, in column 0
    make_cb(CB::c_7, 1, f32, f32_bytes);             // root: core k's hc sums in row k % 32, columns (k / 32) x hc on
    make_cb(CB::c_8, 1, f32, f32_bytes);             // root: the groups' sums in row 0
    make_cb(CB::c_9, 1, f32, f32_bytes);             // the groups' sums as the root sent them (row 0)
    make_cb(CB::c_10, groups, f32, f32_bytes);       // group g's sums in column 0, row s, of tile g
    make_cb(CB::c_11, 1, f32, f32_bytes);            // writer stage: the core's row sums as one row
    make_cb(CB::c_12, 1, tt::DataFormat::Float32, 64 * a.hc);   // reader scratch: 64 bytes of the stored gate rows a stream
    make_cb(CB::c_16, w, res_format, res_bytes);     // r out
    make_cb(CB::c_17, w, res_format, res_bytes);     // xn out

    const uint32_t partial_sem = CreateSemaphore(program, all_cores, 0);
    const uint32_t scale_sem = CreateSemaphore(program, all_cores, 0);

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.residual.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.rows.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.gamma.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output[0].buffer()).append_to(writer_accessors);
    TensorAccessorArgs(*output[1].buffer()).append_to(writer_accessors);

    // FLOAT32 operands go to the destination unpacked as FP32 (no TF32 source register on the way)
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (CB cb : {CB::c_5, CB::c_7, CB::c_10}) {
        unpack_to_dest[cb] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (x_format == f32) {
        unpack_to_dest[CB::c_0] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (res_format == f32) {
        unpack_to_dest[CB::c_1] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (g_format == f32) {
        unpack_to_dest[CB::c_2] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (rows_format == f32) {
        unpack_to_dest[CB::c_3] = UnpackToDestMode::UnpackToDestFp32;
    }

    KernelHandle reader = CreateMetaliumKernel(program, "hc_post_norm_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"hc", a.hc}, {"group", group}, {"groups", groups}, {"first", a.first}, {"x_tile_bytes", x_bytes},
                               {"res_tile_bytes", res_bytes}, {"rows_tile_bytes", rows_bytes}, {"gamma_tile_bytes", g_bytes},
                               {"rows_elem_bytes", rows_format == f32 ? 4u : 2u},
                               {"partial_sem", partial_sem}, {"scale_sem", scale_sem}}});
    KernelHandle writer = CreateMetaliumKernel(program, "hc_post_norm_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"hc", a.hc}, {"partial_sem", partial_sem}, {"tile_bytes", res_bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "hc_post_norm_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .dst_full_sync_en = true,
        .unpack_to_dest_mode = unpack_to_dest, .math_approx_mode = false,
        .named_compile_args = {{"groups", groups}, {"inner", std::bit_cast<uint32_t>(a.inner)}, {"outer", std::bit_cast<uint32_t>(a.outer)},
                               {"inv_width", std::bit_cast<uint32_t>(1.0f / n)}, {"eps", std::bit_cast<uint32_t>(a.eps)}}});

    const CoreCoord root = device->worker_core_from_logical_core(cores[0]);
    const CoreCoord mc0 = device->worker_core_from_logical_core(rect.start_coord);
    const CoreCoord mc1 = device->worker_core_from_logical_core(rect.end_coord);
    for (uint32_t k = 0; k < group; ++k) {
        const CoreCoord& core = cores[k];
        const uint32_t col0 = plan.cols.col0(k), width = plan.cols.width(k);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(t.residual.buffer()->address()), static_cast<uint32_t>(t.rows.buffer()->address()),
            static_cast<uint32_t>(t.gamma.buffer()->address()), col0, width, k,
            static_cast<uint32_t>(mc0.x), static_cast<uint32_t>(mc0.y), static_cast<uint32_t>(mc1.x), static_cast<uint32_t>(mc1.y)});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{width, k});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output[0].buffer()->address()),
            static_cast<uint32_t>(output[1].buffer()->address()), col0, width, k, static_cast<uint32_t>(root.x),
            static_cast<uint32_t>(root.y)});
    }
    return {std::move(program), shared_variables_t{reader, writer, cores}};
}

void HcPostNormProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreCoord& core : vars.cores) {
        auto& reader = GetRuntimeArgs(program, vars.reader, core);
        reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
        reader[1] = static_cast<uint32_t>(t.residual.buffer()->address());
        reader[2] = static_cast<uint32_t>(t.rows.buffer()->address());
        reader[3] = static_cast<uint32_t>(t.gamma.buffer()->address());
        auto& writer = GetRuntimeArgs(program, vars.writer, core);
        writer[0] = static_cast<uint32_t>(output[0].buffer()->address());
        writer[1] = static_cast<uint32_t>(output[1].buffer()->address());
    }
}

} // namespace program

} // namespace hc_post_norm_device

std::vector<Tensor> hc_post_norm(const Tensor& x, const Tensor& residual, const Tensor& rows, const Tensor& gamma, uint32_t hc,
                                 uint32_t first, float inner, float outer, float eps) {
    return ttnn::device_operation::detail::launch<hc_post_norm_device::HcPostNormDeviceOperation>(
        hc_post_norm_device::operation_attributes_t{hc, first, inner, outer, eps},
        hc_post_norm_device::tensor_args_t{x, residual, rows, gamma});
}

} // namespace ttggml

namespace {

ggml_metalium_arch_switch post_norm_switch() {
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_HC_POST_NORM");
    return setting;
}

} // namespace

const char * ggml_metalium_hc_post_norm_path_refusal(const ggml_metalium_admission & admission) {
    return ggml_metalium_hc_post_norm_refusal(post_norm_switch(), admission);
}

void ggml_metalium_hc_post_norm(ggml_backend_metalium_context * ctx, ggml_tensor * post, const ggml_tensor * rows, uint32_t first,
                                float inner, float outer, ggml_tensor * norm, ggml_tensor * mul, const ggml_tensor * gamma) {
    const uint32_t n_embd = static_cast<uint32_t>(post->ne[0]), hc = static_cast<uint32_t>(post->ne[1]);
    const std::shared_ptr<ttnn::Tensor> x = realize_ggml_view(post->src[0]);
    const std::shared_ptr<ttnn::Tensor> residual = realize_ggml_view(post->src[1]);
    const std::shared_ptr<ttnn::Tensor> held_rows = realize_ggml_view(rows);
    const std::shared_ptr<ttnn::Tensor> held_gamma = realize_ggml_view(gamma);
    const char * refusal = x->dtype() != residual->dtype() ? "x and the residual differ in dtype" : nullptr;
    if (refusal == nullptr) {
        refusal = ttggml::hc_post_norm_operand_refusal(*x, *residual, *held_rows, *held_gamma, hc, first);
    }
    if (refusal != nullptr) {
        metalium_log_once(fmt::format("hc post norm: not taken: {}", refusal));
        ggml_metalium_dsv4_hc_post_gated(post, rows, first, inner, outer);
        ggml_metalium_run_norm(ctx, norm);
        ggml_metalium_run_binary(ctx, mul);
        return;
    }
    metalium_log_once(fmt::format("hc post norm: [{} x {}] one-token post, norm and weight in one program", n_embd, hc));
    std::vector<ttnn::Tensor> out =
        ttggml::hc_post_norm(*x, *residual, *held_rows, *held_gamma, hc, first, inner, outer, ggml_get_op_params_f32(norm, 0));
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(post->extra), reshape_tt_tensor_into_ggml(out[0], post));
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(mul->extra), reshape_tt_tensor_into_ggml(out[1], mul));
}
