// SPDX-License-Identifier: MIT

#include "gdn_prefill_fused.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

#include <tt-metalium/kernel_types.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace {

void check_tile_dram(const Tensor& t, const char* name, DataType dtype) {
    TT_FATAL(t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
                 t.layout() == Layout::TILE && t.dtype() == dtype,
             "gdn_fused_mix: {} must be a {} TILE tensor, DRAM interleaved (got {} {} {})", name, dtype, t.logical_shape(),
             t.dtype(), t.layout());
}

uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

ttnn::prim::ChunkGdnInputs stock_inputs(const gdn_fused_mix_device::tensor_args_t& t) {
    return ttnn::prim::ChunkGdnInputs{.q = t.mix, .k = t.mix, .v = t.mix, .g = t.g, .beta = t.beta, .eye_c = t.eye,
                                      .tril_c = t.tril, .ones_c = t.ones, .masks_c = t.masks,
                                      .initial_state = t.initial_state, .o_out = t.o, .final_state_out = t.final_state};
}

// The stock launcher's resolution of an unpinned fused config for a wave of `heads` heads (chunk_gdn_device_operation.cpp).
void resolve_geometry(ttnn::prim::ChunkGdnParams& p, CoreCoord grid) {
    const uint32_t Vt = p.val_dim / 32;
    const ttnn::prim::FusedGeometryChoice choice =
        ttnn::prim::choose_fused_geometry(grid.x, grid.y, p.BH, p.num_chunks, Vt);
    TT_FATAL(choice.nv >= 1, "gdn_fused_mix: no fused geometry fits {} heads on the {}x{} grid", p.BH, grid.x, grid.y);
    p.nv = choice.nv;
    if (choice.placement == 2) {
        p.np = choice.np;
        p.placement = 2;
        const uint32_t nph = ttnn::prim::fused_pool_home_producers(grid.x, grid.y, p.BH, p.nv, p.np);
        const uint32_t nx = nph >= 1 ? p.np - p.BH * nph : 0;
        if (nx >= 1) {
            p.pool_extra_num = choice.pool_extra_num;
            p.pool_extra_den = p.np;
        }
    } else {
        p.np = std::min<uint32_t>(choice.np, p.num_chunks);
        p.placement = ttnn::prim::fused_row_local_feasible(grid.x, grid.y, p.BH, p.nv, p.np) ? 1u : 0u;
    }
    p.nbuf = choice.nbuf;
    p.unicast = true;
    p.posted = false;
}

}  // namespace

namespace gdn_fused_mix_device {

GdnFusedMixDeviceOperation::program_factory_t GdnFusedMixDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return GdnFusedMixProgramFactory{};
}

void GdnFusedMixDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const auto& p = a.chunk;
    check_tile_dram(t.mix, "mix", DataType::BFLOAT16);
    check_tile_dram(t.initial_state, "initial_state", DataType::FLOAT32);
    check_tile_dram(t.o, "o", DataType::FLOAT32);
    check_tile_dram(t.final_state, "final_state", DataType::FLOAT32);
    const auto shape = t.mix.padded_shape();
    TT_FATAL(shape.rank() == 3 && shape[2] == a.row_tiles * 32 && shape[1] == a.seq_rows * 32,
             "gdn_fused_mix: mix must be [B, {}, {}] (got {})", a.seq_rows * 32, a.row_tiles * 32, shape);
    TT_FATAL(p.impl == ttnn::prim::ChunkGdnImpl::Fused && p.chunk_size == 32 && p.qk_flat && p.v_flat && p.qk_norm &&
                 p.Hk > 0 && p.HV % p.Hk == 0 && p.key_dim % 32 == 0 && p.val_dim % 32 == 0 && p.rows == shape[0] * p.HV &&
                 p.BH >= 1 && p.head_offset + p.BH <= p.rows && p.output_final_state,
             "gdn_fused_mix: a fused program over 32-token chunks of flat q / k / v with the in-kernel norm, H_v a multiple "
             "of H_k, its heads inside the rows");
    const uint32_t kt = p.key_dim / 32, vt = p.val_dim / 32;
    TT_FATAL(a.q_col + p.Hk * kt <= a.row_tiles && a.k_col + p.Hk * kt <= a.row_tiles && a.v_col + p.HV * vt <= a.row_tiles,
             "gdn_fused_mix: q, k and v must lie inside the mix's {} tile columns", a.row_tiles);
    TT_FATAL(a.row0 + p.num_chunks <= a.seq_rows, "gdn_fused_mix: the call's tokens must lie inside the mix's rows");
    TT_FATAL(t.o.logical_shape() == ttnn::Shape({p.rows, p.num_chunks, p.chunk_size, p.val_dim}) &&
                 t.final_state.logical_shape() == ttnn::Shape({p.rows, p.key_dim, p.val_dim}) &&
                 t.initial_state.logical_shape() == ttnn::Shape({p.rows, p.key_dim, p.val_dim}),
             "gdn_fused_mix: o [{}, {}, 32, {}], the states [{}, {}, {}]", p.rows, p.num_chunks, p.val_dim, p.rows,
             p.key_dim, p.val_dim);
    const auto g_shape = t.g.logical_shape();
    TT_FATAL(t.g.logical_shape() == t.beta.logical_shape() && g_shape.rank() == 3 && g_shape[0] == shape[0] &&
                 g_shape[1] == p.num_chunks * 32 && g_shape[2] == p.HV,
             "gdn_fused_mix: g and beta must be [B, {}, {}] (got {})", p.num_chunks * 32, p.HV, g_shape);
    const CoreCoord grid = t.mix.device()->compute_with_storage_grid_size();
    TT_FATAL(p.nv >= 1 && p.np >= 1 && vt % p.nv == 0 && p.BH * p.nbuf <= 1024 &&
                 (p.placement == 2 ? ttnn::prim::fused_pool_feasible(grid.x, grid.y, p.BH, p.nv, p.np)
                                   : p.BH * (p.nv + p.np) <= grid.x * grid.y),
             "gdn_fused_mix: the geometry nv {} np {} nbuf {} placement {} does not fit {} heads on the {}x{} grid", p.nv,
             p.np, p.nbuf, p.placement, p.BH, grid.x, grid.y);
}

void GdnFusedMixDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

GdnFusedMixDeviceOperation::spec_return_value_t GdnFusedMixDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return {t.o.tensor_spec(), t.final_state.tensor_spec()};
}

GdnFusedMixDeviceOperation::tensor_return_value_t GdnFusedMixDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& t) {
    return {t.o, t.final_state};
}

ttsl::hash::hash_t GdnFusedMixDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    const auto& p = a.chunk;
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<GdnFusedMixDeviceOperation>, p.BH, p.head_offset, p.rows, p.num_chunks, p.chunk_size,
        p.key_dim, p.val_dim, p.HV, p.Hk, f32_bits(p.scale), p.np, p.nv, p.nbuf, p.unicast, p.posted, p.placement,
        p.pool_extra_num, p.pool_extra_den, static_cast<uint32_t>(p.tinv), a.row_tiles, a.q_col, a.k_col, a.v_col, a.row0,
        a.seq_rows, t.mix.tensor_spec(), t.g.tensor_spec(), t.beta.tensor_spec(), t.initial_state.tensor_spec(),
        t.o.tensor_spec());
}

tt::tt_metal::ProgramDescriptor GdnFusedMixProgramFactory::create_descriptor(const operation_attributes_t& a,
                                                                            const tensor_args_t& t,
                                                                            tensor_return_value_t& outputs) {
    ProgramDescriptor desc = ttnn::prim::ChunkGdnFusedProgramFactory::create_descriptor(a.chunk, stock_inputs(t), outputs);
    TT_FATAL(desc.kernels.size() == 6 &&
                 desc.kernels[ttnn::prim::fused_rt::kPrepReaderKernel].kernel_source.find("reader_chunk_gdn_prep") !=
                     std::string::npos,
             "gdn_fused_mix: the stock fused program's prep reader is not where it was");
    KernelDescriptor& reader = desc.kernels[ttnn::prim::fused_rt::kPrepReaderKernel];
    const auto [source, embedded] = MetaliumKernelSource("gdn_prep_mix_reader");
    reader.kernel_source = source;
    reader.source_type = embedded ? KernelDescriptor::SourceType::SOURCE_CODE : KernelDescriptor::SourceType::FILE_PATH;
    for (auto& [core, args] : reader.runtime_args) {
        TT_FATAL(args.size() == ttnn::prim::fused_rt::kPrepReaderHeadOffsetArg + 1,
                 "gdn_fused_mix: the stock fused prep reader takes {} runtime args, not {}", args.size(),
                 ttnn::prim::fused_rt::kPrepReaderHeadOffsetArg + 1);
        args.insert(args.end(), {a.row_tiles, a.q_col, a.k_col, a.v_col, a.row0, a.seq_rows});
    }
    return desc;
}

}  // namespace gdn_fused_mix_device

std::vector<uint32_t> gdn_fused_mix_waves(const tt::tt_metal::IDevice* device, uint32_t heads, uint32_t chunks,
                                          uint32_t value_tiles, const char** reason) {
    if (device->arch() != tt::ARCH::BLACKHOLE) {
        *reason = "the fused GDN chunk program's geometry model is Blackhole's";
        return {};
    }
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const ttnn::prim::FusedWavePlan plan = ttnn::prim::plan_fused_waves(grid.x, grid.y, heads, chunks, value_tiles);
    if (plan.waves.empty()) {
        *reason = "no fused GDN chunk geometry fits the grid";
        return {};
    }
    if (!plan.fused_pays) {
        *reason = "the fused GDN chunk program's model predicts the phased pair faster";
        return {};
    }
    *reason = nullptr;
    return plan.waves;
}

std::pair<Tensor, Tensor> gdn_fused_mix(const Tensor& mix, const Tensor& g, const Tensor& beta, const Tensor& eye,
                                        const Tensor& tril, const Tensor& ones, const Tensor& masks,
                                        const Tensor& initial_state, const std::vector<uint32_t>& waves,
                                        uint32_t head_width, uint32_t key_heads, uint32_t value_heads, uint32_t row0,
                                        uint32_t chunks, float scale,
                                        const ttnn::DeviceComputeKernelConfig& compute_kernel_config,
                                        ttnn::prim::GdnTinv tinv) {
    const auto shape = mix.padded_shape();
    const uint32_t S = head_width, B = shape[0], rows = B * value_heads;
    auto spec = [](ttnn::Shape s) {
        return TensorSpec(s, TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    };
    auto* device = mix.device();
    const Tensor o = create_device_tensor(spec(ttnn::Shape({rows, chunks, 32, S})), device);
    const Tensor final_state = create_device_tensor(spec(ttnn::Shape({rows, S, S})), device);
    const CoreCoord grid = device->compute_with_storage_grid_size();
    uint32_t head_offset = 0;
    for (const uint32_t heads : waves) {
        gdn_fused_mix_device::operation_attributes_t a{
            .chunk = ttnn::prim::ChunkGdnParams{
                .impl = ttnn::prim::ChunkGdnImpl::Fused,
                .BH = heads,
                .head_offset = head_offset,
                .rows = rows,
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
                .tinv = tinv,
                .output_final_state = true,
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
        resolve_geometry(a.chunk, grid);
        ttnn::device_operation::detail::launch<gdn_fused_mix_device::GdnFusedMixDeviceOperation>(
            a, gdn_fused_mix_device::tensor_args_t{mix, g, beta, eye, tril, ones, masks, initial_state, o, final_state});
        head_offset += heads;
    }
    TT_FATAL(head_offset == rows, "gdn_fused_mix: the waves cover {} of {} heads", head_offset, rows);
    return {o, final_state};
}

}  // namespace ttggml
