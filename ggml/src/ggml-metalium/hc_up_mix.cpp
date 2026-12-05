// SPDX-License-Identifier: MIT

// The hc_up_mix path: a gated DSV4_HC_PRE over held token rows whose gate is a matmul of a weight leaf (a hyper-connection
// module's up projection), as one program, ttggml::hc_up_mix. On the hc_stream_mix route the up projection writes the gate
// [T, hc x n] and the mix reads it back; here the gate stays in the destination.

#include "hc_up_mix.hpp"
#include "hc-up-mix-split.hpp"

#include "ggml-metalium-internal.hpp"
#include "compute-policy.hpp"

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
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace {

constexpr uint32_t tile_side = tt::constants::TILE_HEIGHT;
// lo tile rows in flight on every core (the multicast's slots)
constexpr uint32_t lo_slots = 8;
// the L1 the program's buffers may take a core
constexpr uint64_t l1_limit_bytes = 1024 * 1024;

bool interleaved_tiles(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && t.tensor_spec().tile().get_height() == tile_side &&
        t.tensor_spec().tile().get_width() == tile_side;
}

// The core split (hc-up-mix-split.hpp) in runs of `run_rows` output tile rows; 1 is one tile at a time.
ggml_metalium_hc_up_mix_split split_of(uint32_t rows, uint32_t cols, CoreCoord grid, uint32_t run_rows = 1) {
    return ggml_metalium_hc_up_mix_split_of(rows, cols, static_cast<uint32_t>(grid.x * grid.y), run_rows);
}

uint64_t l1_bytes(uint32_t hc, uint32_t k_tiles, uint32_t rows, uint32_t max_columns, uint32_t x_bytes, uint32_t w_bytes,
                  uint32_t out_bytes) {
    const uint64_t lo_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    return std::min(rows, lo_slots) * k_tiles * lo_bytes + (uint64_t) max_columns * k_tiles * hc * w_bytes +
        2ull * hc * x_bytes + 2ull * out_bytes;
}

} // namespace

const char * hc_up_mix_operand_refusal(const Tensor& x, const Tensor& lo, const Tensor& w, uint32_t hc, uint32_t run_rows) {
    if (!interleaved_tiles(x) || !interleaved_tiles(lo) || !interleaved_tiles(w)) {
        return "x, lo and the weight must be 32 x 32 tiles, DRAM interleaved";
    }
    if (x.device()->arch() != tt::ARCH::BLACKHOLE) {
        return "the program's SFPU pass addresses the Blackhole destination's tile layout";
    }
    if (x.dtype() != DataType::BFLOAT16 && x.dtype() != DataType::FLOAT32) {
        return "x must be BFLOAT16 or FLOAT32";
    }
    if (lo.dtype() != DataType::BFLOAT16) {
        return "lo must be BFLOAT16";
    }
    if (w.dtype() != DataType::BFLOAT16 && w.dtype() != DataType::BFLOAT8_B && w.dtype() != DataType::BFLOAT4_B) {
        return "the weight must be BFLOAT16, BFLOAT8_B or BFLOAT4_B";
    }
    // the hc gate tiles and the hc x tiles of an output tile share the FP32 destination's 8 tiles
    if (hc == 0 || 2 * hc > 8) {
        return "more than 4 streams do not fit the destination";
    }
    const auto xs = x.logical_shape(), xp = x.padded_shape();
    const auto ls = lo.logical_shape(), lp = lo.padded_shape();
    const auto ws = w.logical_shape(), wp = w.padded_shape();
    if (xs.rank() != 4 || xs[0] != 1 || xs[1] != 1 || ls.rank() != 4 || ls[0] != 1 || ls[1] != 1 || ws.rank() != 4 ||
        ws[0] != 1 || ws[1] != 1) {
        return "x, lo and the weight must be [1, 1, rows, columns]";
    }
    if (xs[3] % (hc * tile_side) != 0 || xp[3] != xs[3] || ws[2] != xs[3] || wp[2] != ws[2]) {
        return "the weight's rows must be the hc streams of x, whole tiles";
    }
    if (lp[2] != xp[2] || ls[2] != xs[2] || ls[3] != ws[3] || lp[3] != wp[3] || ls[3] % tile_side != 0) {
        return "lo must hold x's token rows and the weight's K, whole tiles";
    }
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    const uint32_t rows = xp[2] / tile_side, cols = xs[3] / tile_side / hc, k_tiles = ls[3] / tile_side;
    if (run_rows == 0 || rows % run_rows != 0) {
        return "the split's run length must divide the tile rows";
    }
    const ggml_metalium_hc_up_mix_split s = split_of(rows, cols, grid, run_rows);
    if (l1_bytes(hc, k_tiles, rows, s.max_columns, tt::tile_size(datatype_to_dataformat_converter(x.dtype())),
                 tt::tile_size(datatype_to_dataformat_converter(w.dtype())), tt::tile_size(tt::DataFormat::Float32)) >
        l1_limit_bytes) {
        return "the weight columns and lo rows a core holds exceed its L1 share";
    }
    return nullptr;
}

uint32_t hc_up_mix_balanced_run_rows(const Tensor& x, const Tensor& lo, const Tensor& w, uint32_t hc) {
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    const uint32_t rows = x.padded_shape()[2] / tile_side, cols = x.padded_shape()[3] / tile_side / hc;
    const uint32_t k_tiles = lo.padded_shape()[3] / tile_side;
    const uint64_t tile_bytes = (uint64_t) hc * tt::tile_size(datatype_to_dataformat_converter(x.dtype()));
    const uint64_t column_bytes = (uint64_t) k_tiles * hc * tt::tile_size(datatype_to_dataformat_converter(w.dtype()));
    const uint32_t run_rows =
        ggml_metalium_hc_up_mix_balanced_split(rows, cols, static_cast<uint32_t>(grid.x * grid.y), tile_bytes, column_bytes).run_rows;
    return hc_up_mix_operand_refusal(x, lo, w, hc, run_rows) == nullptr ? run_rows : 1;
}

namespace hc_up_mix_device {

HcUpMixDeviceOperation::program_factory_t HcUpMixDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::HcUpMixProgramFactory{};
}

void HcUpMixDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = hc_up_mix_operand_refusal(t.x, t.lo, t.w, a.hc, a.run_rows);
    TT_FATAL(refusal == nullptr, "hc_up_mix: {} (x {} {}, lo {} {}, w {} {})", refusal ? refusal : "", t.x.logical_shape(),
             t.x.dtype(), t.lo.logical_shape(), t.lo.dtype(), t.w.logical_shape(), t.w.dtype());
    TT_FATAL(a.output_dtype == DataType::BFLOAT16 || a.output_dtype == DataType::FLOAT32,
             "hc_up_mix: output dtype {} (BFLOAT16 or FLOAT32)", a.output_dtype);
}

void HcUpMixDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

HcUpMixDeviceOperation::spec_return_value_t HcUpMixDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const auto s = t.x.logical_shape();
    return TensorSpec(ttnn::Shape({1, 1, s[2], s[3] / a.hc}),
                      TensorLayout(a.output_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

HcUpMixDeviceOperation::tensor_return_value_t HcUpMixDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t HcUpMixDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<HcUpMixDeviceOperation>, a.hc,
                                                      std::bit_cast<uint32_t>(a.scale), a.output_dtype, a.math_fidelity, a.run_rows,
                                                      t.x.tensor_spec(), t.lo.tensor_spec(), t.w.tensor_spec());
}

namespace program {

HcUpMixProgramFactory::cached_program_t HcUpMixProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    IDevice* device = t.x.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t rows = t.x.padded_shape()[2] / tile_side;
    const uint32_t cols = t.x.padded_shape()[3] / tile_side / a.hc;
    const uint32_t k_tiles = t.lo.padded_shape()[3] / tile_side;
    const ggml_metalium_hc_up_mix_split s = split_of(rows, cols, grid, a.run_rows);
    const uint32_t cores = static_cast<uint32_t>(grid.x * grid.y);
    const CoreRangeSet all_cores(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    const uint32_t slots = std::min(rows, lo_slots);

    const tt::DataFormat x_format = datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat lo_format = datatype_to_dataformat_converter(t.lo.dtype());
    const tt::DataFormat w_format = datatype_to_dataformat_converter(t.w.dtype());
    const tt::DataFormat out_format = datatype_to_dataformat_converter(a.output_dtype);
    const uint32_t x_bytes = tt::tile_size(x_format), lo_bytes = tt::tile_size(lo_format), w_bytes = tt::tile_size(w_format),
                   out_bytes = tt::tile_size(out_format);
    auto make_cb = [&](CB index, uint32_t tiles, tt::DataFormat format, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, format}}).set_page_size(index, bytes));
    };
    make_cb(CB::c_0, slots * k_tiles, lo_format, lo_bytes);              // lo tile rows, multicast into every core's slots
    make_cb(CB::c_1, s.max_columns * k_tiles * a.hc, w_format, w_bytes); // the weight of the core's columns, [k][s] a column
    make_cb(CB::c_2, 2 * a.hc, x_format, x_bytes);                       // the hc stream tiles of x of an output tile
    make_cb(CB::c_16, 2, out_format, out_bytes);

    // lo's sender (the grid's first core) waits for every core to free a slot, then multicasts the tile row and its flag
    const uint32_t ready_sem = CreateSemaphore(program, all_cores, 0);
    const uint32_t valid_sem = CreateSemaphore(program, all_cores, 0);
    const CoreCoord first_core = device->worker_core_from_logical_core({0, 0});
    const CoreCoord last_core = device->worker_core_from_logical_core({grid.x - 1, grid.y - 1});

    std::vector<uint32_t> lo_accessor;
    TensorAccessorArgs(*t.lo.buffer()).append_to(lo_accessor);
    std::vector<uint32_t> rw_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(rw_accessors);
    TensorAccessorArgs(*t.w.buffer()).append_to(rw_accessors);
    TensorAccessorArgs(*output.buffer()).append_to(rw_accessors);

    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (x_format == tt::DataFormat::Float32) {
        unpack_to_dest[CB::c_2] = UnpackToDestMode::UnpackToDestFp32;
    }

    KernelHandle lo_reader = CreateMetaliumKernel(program, "hc_up_mix_lo", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = lo_accessor,
        .named_compile_args = {{"rows", rows}, {"k_tiles", k_tiles}, {"tile_bytes", lo_bytes}, {"cores", cores},
                               {"ready_sem", ready_sem}, {"valid_sem", valid_sem},
                               {"sender_x", static_cast<uint32_t>(first_core.x)}, {"sender_y", static_cast<uint32_t>(first_core.y)},
                               {"last_x", static_cast<uint32_t>(last_core.x)}, {"last_y", static_cast<uint32_t>(last_core.y)}}});
    KernelHandle reader_writer = CreateMetaliumKernel(program, "hc_up_mix_rw", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rw_accessors,
        .named_compile_args = {{"hc", a.hc}, {"rows", rows}, {"col_tiles", cols}, {"k_tiles", k_tiles}, {"x_bytes", x_bytes},
                               {"w_bytes", w_bytes}, {"out_bytes", out_bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "hc_up_mix_compute", all_cores, ComputeConfig{
        .math_fidelity = a.math_fidelity, .fp32_dest_acc_en = true, .dst_full_sync_en = true,
        .unpack_to_dest_mode = unpack_to_dest, .math_approx_mode = false,
        .named_compile_args = {{"hc", a.hc}, {"rows", rows}, {"k_tiles", k_tiles}, {"scaled", a.scale != 1.0f ? 1u : 0u},
                               {"scale_bits", std::bit_cast<uint32_t>(a.scale)}}});

    uint32_t c = 0;
    for (const CoreCoord& core : corerange_to_cores(all_cores, std::nullopt, true)) {
        const auto [first, last] = ggml_metalium_hc_up_mix_run(rows, cols, cores, a.run_rows, c);
        SetRuntimeArgs(program, lo_reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.lo.buffer()->address()),
            core.x == 0 && core.y == 0 ? 1u : 0u});
        SetRuntimeArgs(program, reader_writer, core, std::vector<uint32_t>{static_cast<uint32_t>(t.x.buffer()->address()),
            static_cast<uint32_t>(t.w.buffer()->address()), static_cast<uint32_t>(output.buffer()->address()), first, last});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{first, last});
        c++;
    }
    return {std::move(program), shared_variables_t{lo_reader, reader_writer, all_cores}};
}

void HcUpMixProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreRange& range : vars.all_cores.ranges()) {
        for (const CoreCoord& core : range) {
            GetRuntimeArgs(program, vars.lo_reader, core)[0] = static_cast<uint32_t>(t.lo.buffer()->address());
            auto& rw = GetRuntimeArgs(program, vars.reader_writer, core);
            rw[0] = static_cast<uint32_t>(t.x.buffer()->address());
            rw[1] = static_cast<uint32_t>(t.w.buffer()->address());
            rw[2] = static_cast<uint32_t>(output.buffer()->address());
        }
    }
}

} // namespace program

} // namespace hc_up_mix_device

ttnn::Tensor hc_up_mix(const Tensor& x, const Tensor& lo, const Tensor& w, uint32_t hc, float scale, DataType output_dtype,
                       MathFidelity math_fidelity, uint32_t run_rows) {
    return ttnn::device_operation::detail::launch<hc_up_mix_device::HcUpMixDeviceOperation>(
        hc_up_mix_device::operation_attributes_t{hc, scale, output_dtype, math_fidelity, run_rows},
        hc_up_mix_device::tensor_args_t{x, lo, w});
}

} // namespace ttggml

void ggml_metalium_hc_up_mix(ggml_backend_metalium_context * ctx, ggml_tensor * pre, ggml_tensor * up) {
    const uint32_t n_embd = static_cast<uint32_t>(pre->src[0]->ne[0]);
    const uint32_t hc = static_cast<uint32_t>(pre->src[0]->ne[1]);
    const uint32_t n_tokens = static_cast<uint32_t>(pre->src[0]->ne[2]);
    const auto * w_meta = static_cast<const ggml_tensor_extra_metalium *>(up->src[0]->extra);
    const char * refusal = "the weight is not held as its interleaved upload";
    if (w_meta != nullptr && w_meta->tensor != nullptr && !w_meta->is_dram_sharded() && !w_meta->is_split_k() &&
        !w_meta->is_expert_stack() && !w_meta->is_row_folded()) {
        // the held token rows, else the streams relaid out to token rows once
        const ttnn::Tensor x = ggml_metalium_token_rows_of(pre->src[0], n_tokens, hc * n_embd);
        const ttnn::Tensor & w = *w_meta->tensor;
        const std::shared_ptr<ttnn::Tensor> lo = realize_ggml_view(up->src[1]);
        const ttnn::Shape rows({1, 1, n_tokens, static_cast<uint32_t>(up->src[1]->ne[0])});
        const ttnn::Tensor lo_rows = lo->logical_shape() == rows ? *lo : ttnn::reshape(*lo, rows);
        refusal = ttggml::hc_up_mix_operand_refusal(x, lo_rows, w, hc);
        if (refusal == nullptr) {
            const ttnn::DeviceComputeKernelConfig config = make_matmul_compute_kernel_config(
                ctx->device, w.dtype(), up->src[0], false, ggml_metalium_matmul_requested_prec(up));
            const MathFidelity fidelity = config.math_fidelity;
            metalium_log_once(fmt::format("hc up mix: the [{} x {}] {} up projection folded into the mix of {} streams",
                                          up->src[0]->ne[1], up->src[0]->ne[0], ggml_type_name(up->src[0]->type), hc));
            // hc_up_mix_balance: runs of tile-row groups where they lighten the busiest core (marked where they differ)
            static const ggml_metalium_arch_switch balance = ggml_metalium_env_switch("GGML_METALIUM_HC_UP_MIX_BALANCE");
            uint32_t run_rows = 1;
            const ggml_metalium_admission & admission = ctx->dev_ctx->admission;
            if (ggml_metalium_arch_switch_on(balance, ggml_metalium_arch_path::hc_up_mix_balance, admission)) {
                run_rows = ttggml::hc_up_mix_balanced_run_rows(x, lo_rows, w, hc);
                if (run_rows > 1) {
                    admission.mark_taken(ggml_metalium_arch_path::hc_up_mix_balance);
                    metalium_log_once(fmt::format("hc up mix balance: output tiles split in runs of {} tile rows", run_rows));
                }
            }
            const ttnn::Tensor mixed =
                ttggml::hc_up_mix(x, lo_rows, w, hc, ggml_get_op_params_f32(pre, 0), x.dtype(), fidelity, run_rows);
            ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(pre->extra), reshape_tt_tensor_into_ggml(mixed, pre));
            return;
        }
    }
    metalium_log_once(fmt::format("hc up mix: the up projection and the mix apart: {}", refusal));
    ggml_metalium_run_mul_mat(ctx, up);
    ggml_metalium_run_dsv4_hc_pre(ctx, pre);
}
