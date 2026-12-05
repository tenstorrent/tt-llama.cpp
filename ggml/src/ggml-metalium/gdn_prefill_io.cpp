// SPDX-License-Identifier: MIT

#include "gdn_prefill_io.hpp"

#include <algorithm>
#include <cstring>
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

void check_interleaved(const Tensor& t, const char* op, const char* name, DataType dtype) {
    TT_FATAL(t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
                 t.layout() == Layout::TILE && t.dtype() == dtype,
             "{}: {} must be a {} TILE tensor, DRAM interleaved (got {} {} {})", op, name, dtype, t.logical_shape(),
             t.dtype(), t.layout());
    const Tile tile = t.tensor_spec().tile();
    TT_FATAL(tile.get_height() == 32 && tile.get_width() == 32, "{}: {} must be in 32 x 32 tiles", op, name);
}

uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

}  // namespace

namespace gdn_prep_mix_device {

namespace {
ttnn::prim::ChunkGdnPrepInputs stock_inputs(const tensor_args_t& t) {
    return ttnn::prim::ChunkGdnPrepInputs{.q = t.mix, .k = t.mix, .v = t.mix, .g = t.g, .beta = t.beta,
                                          .eye_c = t.eye, .tril_c = t.tril, .ones_c = t.ones, .masks_c = t.masks};
}
}  // namespace

GdnPrepMixDeviceOperation::program_factory_t GdnPrepMixDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return GdnPrepMixProgramFactory{};
}

void GdnPrepMixDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    check_interleaved(t.mix, "gdn_prep_mix", "mix", DataType::BFLOAT16);
    const auto& p = a.prep;
    const auto shape = t.mix.padded_shape();
    TT_FATAL(shape.rank() == 3 && shape[2] == a.row_tiles * 32 && shape[1] == a.seq_rows * 32,
             "gdn_prep_mix: mix must be [B, {}, {}] (got {})", a.seq_rows * 32, a.row_tiles * 32, shape);
    TT_FATAL(p.chunk_size == 32 && p.qk_flat && p.v_flat && p.qk_norm && p.Hk > 0 && p.HV % p.Hk == 0 &&
                 p.key_dim % 32 == 0 && p.val_dim % 32 == 0 && p.BH == shape[0] * p.HV,
             "gdn_prep_mix: a 32-token chunk over flat q / k / v with the in-kernel norm, H_v a multiple of H_k");
    const uint32_t kt = p.key_dim / 32, vt = p.val_dim / 32;
    TT_FATAL(a.q_col + p.Hk * kt <= a.row_tiles && a.k_col + p.Hk * kt <= a.row_tiles && a.v_col + p.HV * vt <= a.row_tiles,
             "gdn_prep_mix: q, k and v must lie inside the mix's {} tile columns", a.row_tiles);
    TT_FATAL(a.row0 + p.num_chunks <= a.seq_rows, "gdn_prep_mix: the call's tokens must lie inside the mix's rows");
    // the stock prep's own checks of the gates and constants
    ttnn::prim::ChunkGdnPrepParams gates = p;
    gates.qk_flat = false;
    gates.v_flat = false;
    const ttnn::prim::ChunkGdnPrepInputs in = stock_inputs(t);
    ttnn::prim::ChunkGdnPrepOperation::validate_on_program_cache_miss(gates, in);
}

void GdnPrepMixDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

GdnPrepMixDeviceOperation::spec_return_value_t GdnPrepMixDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return ttnn::prim::ChunkGdnPrepOperation::compute_output_specs(a.prep, stock_inputs(t));
}

GdnPrepMixDeviceOperation::tensor_return_value_t GdnPrepMixDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    std::vector<Tensor> outs;
    for (const TensorSpec& spec : compute_output_specs(a, t)) {
        outs.push_back(create_device_tensor(spec, t.mix.device()));
    }
    return outs;
}

ttsl::hash::hash_t GdnPrepMixDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    const auto& p = a.prep;
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<GdnPrepMixDeviceOperation>, p.BH, p.num_chunks, p.chunk_size, p.key_dim, p.val_dim, p.HV, p.Hk,
        f32_bits(p.scale), static_cast<uint32_t>(p.tinv), a.row_tiles, a.q_col, a.k_col, a.v_col, a.row0, a.seq_rows,
        t.mix.tensor_spec(), t.g.tensor_spec(), t.beta.tensor_spec());
}

tt::tt_metal::ProgramDescriptor GdnPrepMixProgramFactory::create_descriptor(const operation_attributes_t& a,
                                                                            const tensor_args_t& t,
                                                                            tensor_return_value_t& outputs) {
    ProgramDescriptor desc =
        ttnn::prim::ChunkGdnPrepProgramFactory::create_descriptor(a.prep, stock_inputs(t), outputs);
    // the stock program's kernels in order: reader, writer, compute
    TT_FATAL(desc.kernels.size() == 3 && desc.kernels[0].kernel_source.find("reader_chunk_gdn_prep") != std::string::npos,
             "gdn_prep_mix: the stock prep program's reader is not where it was");
    KernelDescriptor& reader = desc.kernels[0];
    const auto [source, embedded] = MetaliumKernelSource("gdn_prep_mix_reader");
    reader.kernel_source = source;
    reader.source_type = embedded ? KernelDescriptor::SourceType::SOURCE_CODE : KernelDescriptor::SourceType::FILE_PATH;
    for (auto& [core, args] : reader.runtime_args) {
        TT_FATAL(args.size() == 19, "gdn_prep_mix: the stock prep reader takes {} runtime args, not 19", args.size());
        args.insert(args.end(), {a.row_tiles, a.q_col, a.k_col, a.v_col, a.row0, a.seq_rows});
    }
    return desc;
}

}  // namespace gdn_prep_mix_device

std::vector<Tensor> gdn_prep_mix(const Tensor& mix, const Tensor& g, const Tensor& beta, const Tensor& eye,
                                 const Tensor& tril, const Tensor& ones, const Tensor& masks, uint32_t head_width,
                                 uint32_t key_heads, uint32_t value_heads, uint32_t row0, uint32_t chunks, float scale,
                                 const ttnn::DeviceComputeKernelConfig& compute_kernel_config, ttnn::prim::GdnTinv tinv) {
    const auto shape = mix.padded_shape();
    const uint32_t S = head_width, B = shape[0];
    gdn_prep_mix_device::operation_attributes_t a{
        .prep = ttnn::prim::ChunkGdnPrepParams{
            .BH = B * value_heads,
            .num_chunks = chunks,
            .chunk_size = 32,
            .key_dim = S,
            .val_dim = S,
            .v_flat = true,
            .HV = value_heads,
            .qk_flat = true,
            .Hk = key_heads,
            .qk_norm = true,
            .scale = scale,
            .prep_serial = false,
            .tinv = tinv,
            .output_mem_config = ttnn::DRAM_MEMORY_CONFIG,
            .compute_kernel_config = compute_kernel_config,
        },
        .row_tiles = shape[2] / 32,
        .q_col = 0,
        .k_col = key_heads * S / 32,
        .v_col = 2 * key_heads * S / 32,
        .row0 = row0,
        .seq_rows = shape[1] / 32,
    };
    return ttnn::device_operation::detail::launch<gdn_prep_mix_device::GdnPrepMixDeviceOperation>(
        a, gdn_prep_mix_device::tensor_args_t{mix, g, beta, eye, tril, ones, masks});
}

namespace gdn_state_tiles_device {

GdnStateTilesDeviceOperation::program_factory_t GdnStateTilesDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return GdnStateTilesProgramFactory{};
}

void GdnStateTilesDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    check_interleaved(t.src, "gdn_state_tiles", "the source", DataType::FLOAT32);
    check_interleaved(t.dst, "gdn_state_tiles", "the destination", DataType::FLOAT32);
    TT_FATAL(t.src.buffer() != t.dst.buffer(), "gdn_state_tiles: the source and the destination must be distinct");
    TT_FATAL(a.tiles >= 1 && (uint64_t) a.dst_page + a.tiles <= t.dst.buffer()->num_pages(),
             "gdn_state_tiles: destination pages [{}, {}) exceed its {} pages", a.dst_page, a.dst_page + a.tiles,
             t.dst.buffer()->num_pages());
    // the source pages the mode reads: the output tiles' worth
    TT_FATAL((uint64_t) a.src_page + a.tiles <= t.src.buffer()->num_pages(),
             "gdn_state_tiles: source pages [{}, {}) exceed its {} pages", a.src_page, a.src_page + a.tiles,
             t.src.buffer()->num_pages());
    switch (a.mode) {
        case gdn_state_tiles_mode::fold_to_kv:
            TT_FATAL(32 % a.kt == 0, "gdn_state_tiles: a fold_to_kv group of kt = {} tiles must divide 32", a.kt);
            [[fallthrough]];
        case gdn_state_tiles_mode::kv_to_rows:
            TT_FATAL(a.kt >= 1 && a.vt >= 1 && a.tiles % (a.kt * a.vt) == 0, "gdn_state_tiles: whole [K, V] states");
            break;
        case gdn_state_tiles_mode::rows_to_fold:
            TT_FATAL(a.wt >= 1 && 32 % a.wt == 0 && a.tiles % a.wt == 0,
                     "gdn_state_tiles: a row width of whole tiles dividing 32 (got {} tiles)", a.wt);
            break;
    }
}

void GdnStateTilesDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

GdnStateTilesDeviceOperation::spec_return_value_t GdnStateTilesDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.dst.tensor_spec();
}

GdnStateTilesDeviceOperation::tensor_return_value_t GdnStateTilesDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.dst;
}

ttsl::hash::hash_t GdnStateTilesDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<GdnStateTilesDeviceOperation>, static_cast<uint32_t>(a.mode), a.tiles, a.kt, a.vt, a.wt,
        a.src_page, a.dst_page, t.src.tensor_spec(), t.dst.tensor_spec());
}

GdnStateTilesProgramFactory::cached_program_t GdnStateTilesProgramFactory::create(const operation_attributes_t& a,
                                                                                  const tensor_args_t& t,
                                                                                  tensor_return_value_t& output) {
    Program program = CreateProgram();
    IDevice* device = t.src.device();
    // fold_to_kv and rows_to_fold gather rows from groups of whole source tiles staged in L1
    const uint32_t group = a.mode == gdn_state_tiles_mode::fold_to_kv ? a.kt
                         : a.mode == gdn_state_tiles_mode::rows_to_fold ? a.wt : 1;
    auto [num_cores, all_cores, group_1, group_2, groups_1, groups_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), a.tiles / group);
    const uint32_t tiles_1 = groups_1 * group, tiles_2 = groups_2 * group;
    constexpr uint32_t tile_bytes = 4096;
    for (const auto [cb, tiles] : {std::pair{tt::CBIndex::c_0, 2u}, std::pair{tt::CBIndex::c_16, 2u}, std::pair{tt::CBIndex::c_1, group}}) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * tile_bytes, {{cb, tt::DataFormat::Float32}})
                                                     .set_page_size(cb, tile_bytes));
    }
    std::vector<uint32_t> reader_accessor, writer_accessor;
    TensorAccessorArgs(*t.src.buffer()).append_to(reader_accessor);
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessor);
    const uint32_t transpose = a.mode == gdn_state_tiles_mode::rows_to_fold ? 0u : 1u;
    KernelHandle reader = CreateMetaliumKernel(program, "gdn_state_tiles_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessor,
        .named_compile_args = {{"mode", static_cast<uint32_t>(a.mode)}, {"kt", std::max(a.kt, 1u)}, {"vt", std::max(a.vt, 1u)},
                               {"wt", std::max(a.wt, 1u)},
                               {"group", group}}});
    KernelHandle writer = CreateMetaliumKernel(program, "gdn_state_tiles_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessor,
        .named_compile_args = {{"mode", static_cast<uint32_t>(a.mode)}, {"kt", std::max(a.kt, 1u)}, {"vt", std::max(a.vt, 1u)}}});
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest[tt::CBIndex::c_0] = UnpackToDestMode::UnpackToDestFp32;
    KernelHandle compute = CreateMetaliumKernel(program, "gdn_state_tiles_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false, .named_compile_args = {{"transpose", transpose}}});
    std::vector<CoreCoord> cores = corerange_to_cores(all_cores, num_cores);
    uint32_t first = 0;
    for (const CoreCoord& core : cores) {
        const uint32_t last = first + (group_1.contains(core) ? tiles_1 : tiles_2);
        SetRuntimeArgs(program, reader, core, std::vector<uint32_t>{static_cast<uint32_t>(t.src.buffer()->address()),
                                                                    a.src_page, first, last});
        SetRuntimeArgs(program, compute, core, std::vector<uint32_t>{last - first});
        SetRuntimeArgs(program, writer, core, std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()),
                                                                    a.dst_page, first, last});
        first = last;
    }
    return {std::move(program), shared_variables_t{reader, writer, std::move(cores)}};
}

void GdnStateTilesProgramFactory::override_runtime_arguments(cached_program_t& cached_program, const operation_attributes_t&,
                                                             const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    for (const CoreCoord& core : vars.cores) {
        GetRuntimeArgs(program, vars.reader, core)[0] = static_cast<uint32_t>(t.src.buffer()->address());
        GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
    }
}

}  // namespace gdn_state_tiles_device

namespace {
void run_state_tiles(const gdn_state_tiles_device::operation_attributes_t& a, const Tensor& src, const Tensor& dst) {
    ttnn::device_operation::detail::launch<gdn_state_tiles_device::GdnStateTilesDeviceOperation>(
        a, gdn_state_tiles_device::tensor_args_t{src, dst});
}
}  // namespace

Tensor gdn_state_fold_to_kv(const Tensor& src, uint32_t src_page, uint32_t heads, uint32_t kt, uint32_t vt) {
    const Tensor out = create_device_tensor(
        TensorSpec(ttnn::Shape({heads, kt * 32, vt * 32}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE),
                                                                        ttnn::DRAM_MEMORY_CONFIG)),
        src.device());
    run_state_tiles({gdn_state_tiles_mode::fold_to_kv, heads * kt * vt, kt, vt, 0, src_page, 0}, src, out);
    return out;
}

void gdn_state_kv_to_rows(const Tensor& src, const Tensor& dst, uint32_t dst_page) {
    const auto shape = src.padded_shape();
    TT_FATAL(shape.rank() == 3, "gdn_state_kv_to_rows: the state must be [heads, K, V] (got {})", shape);
    const uint32_t heads = shape[0], kt = shape[1] / 32, vt = shape[2] / 32;
    run_state_tiles({gdn_state_tiles_mode::kv_to_rows, heads * kt * vt, kt, vt, 0, 0, dst_page}, src, dst);
}

void gdn_state_rows_to_fold(const Tensor& src, uint32_t src_row, uint32_t rows, const Tensor& dst, uint32_t dst_page) {
    const uint32_t wt = src.padded_shape()[-1] / 32;
    TT_FATAL(src_row % 32 == 0 && rows % 32 == 0 && rows >= 32, "gdn_state_rows_to_fold: whole tile rows ({} from {})",
             rows, src_row);
    run_state_tiles({gdn_state_tiles_mode::rows_to_fold, rows * wt / 32, 0, 0, wt, src_row / 32 * wt, dst_page}, src, dst);
}

}  // namespace ttggml
