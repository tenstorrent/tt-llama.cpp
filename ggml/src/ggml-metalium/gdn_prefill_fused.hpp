// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <utility>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <ttnn/operations/transformer/chunk_gated_delta_rule/device/chunk_gdn_device_operation.hpp>

// The chunked GDN prefill core as ttnn's fused chunk program: per head, prep producer cores hand each chunk's seven FLOAT32
// intermediates to the head's scan receiver cores over the NoC, none through DRAM, with the producers' reader replaced by
// gdn_prep_mix's (q, k, v read as column ranges of the conv output `mix`, value head hv reading key head hv mod H_k). The
// compute kernels and intermediates are those of gdn_prep_mix + chunk_gdn_scan, so the result is the same. Heads run in
// the waves of ttnn's fused cost model, one program a wave.
namespace ttggml {
using namespace ttnn;

namespace gdn_fused_mix_device {

struct operation_attributes_t {
    ttnn::prim::ChunkGdnParams chunk;      // impl Fused over flat q / k / v with the in-kernel norm, the wave's geometry
    uint32_t row_tiles;                    // tiles per mix row
    uint32_t q_col, k_col, v_col;          // first tile column of q, k and v
    uint32_t row0;                         // first tile row of the call's tokens within each sequence
    uint32_t seq_rows;                     // tile rows per sequence of the mix
};

struct tensor_args_t {
    const Tensor& mix;
    const Tensor& g;
    const Tensor& beta;
    const Tensor& eye;
    const Tensor& tril;
    const Tensor& ones;
    const Tensor& masks;
    const Tensor& initial_state;           // [B H_v, K, V] FLOAT32
    const Tensor& o;                       // [B H_v, NC, 32, V] FLOAT32, the wave writes its heads
    const Tensor& final_state;             // [B H_v, K, V] FLOAT32, likewise
};

using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
using tensor_return_value_t = std::vector<Tensor>;

struct GdnFusedMixProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(const operation_attributes_t&, const tensor_args_t&,
                                                             tensor_return_value_t&);
};

struct GdnFusedMixDeviceOperation {
    using operation_attributes_t = gdn_fused_mix_device::operation_attributes_t;
    using tensor_args_t = gdn_fused_mix_device::tensor_args_t;
    using spec_return_value_t = gdn_fused_mix_device::spec_return_value_t;
    using tensor_return_value_t = gdn_fused_mix_device::tensor_return_value_t;
    using program_factory_t = std::variant<GdnFusedMixProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace gdn_fused_mix_device

// The fused program's waves for `heads` heads of `chunks` 32-token chunks and value width `value_tiles` tiles: the heads
// per program, in order; empty with `reason` set where the fused program does not run (not Blackhole, no geometry fits the
// grid, or the cost model predicts the phased pair faster).
std::vector<uint32_t> gdn_fused_mix_waves(const tt::tt_metal::IDevice* device, uint32_t heads, uint32_t chunks,
                                          uint32_t value_tiles, const char** reason);

// gdn_prep_mix + chunk_gdn_scan as the fused program, over the waves gdn_fused_mix_waves returned: tokens
// [32 row0, 32 row0 + 32 chunks) of every sequence of `mix` [B, T, C], gates g and beta [B, 32 chunks, H_v], state
// `initial_state` [B H_v, S, S] in the scan's [K, V]. Returns {o [B H_v, chunks, 32, S], final state [B H_v, S, S]}, FLOAT32.
std::pair<Tensor, Tensor> gdn_fused_mix(const Tensor& mix, const Tensor& g, const Tensor& beta, const Tensor& eye,
                                        const Tensor& tril, const Tensor& ones, const Tensor& masks,
                                        const Tensor& initial_state, const std::vector<uint32_t>& waves,
                                        uint32_t head_width, uint32_t key_heads, uint32_t value_heads, uint32_t row0,
                                        uint32_t chunks, float scale,
                                        const ttnn::DeviceComputeKernelConfig& compute_kernel_config,
                                        ttnn::prim::GdnTinv tinv = ttnn::prim::GdnTinv::HORNER);

}  // namespace ttggml
