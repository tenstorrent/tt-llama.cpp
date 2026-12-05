// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <ttnn/operations/transformer/chunk_gated_delta_rule/device/chunk_gdn_phased.hpp>

// The chunked GDN prefill's operand and state I/O in the layouts its neighbours hold (the gdn_prefill_io path):
// * gdn_prep_mix: the stock phased prep program (ttnn::prim::ChunkGdnPrepProgramFactory) with its reader replaced by one
//   that reads q, k and v as column ranges of the conv output `mix` [B, rows, C] BFLOAT16 TILE, value head hv reading
//   key head hv mod H_k; no q / k / v slices and no key-head repeat. Its outputs feed ttnn::prim::chunk_gdn_scan as the
//   stock prep's do.
// * gdn_state_tiles: one program per FLOAT32 state relayout, each output tile built in L1 (a whole source tile or 32
//   gathered rows) and, for the [K, V] orientation, transposed in the FP32 destination (exact):
//     fold_to_kv    the [BH, V, K] state held in rows of 32 (a recurrent store's row fold) -> the scan's [BH, K, V]
//     kv_to_rows    the scan's [BH, K, V] state -> the [BH V, K] rows of a GDN result's held state rows
//     rows_to_fold  rows [N, W] (W a tile multiple) -> the same values in rows of 32 (a recurrent store's row fold)
//   The source and destination are read and written from page offsets, so a store or a held result is written in place.
namespace ttggml {
using namespace ttnn;

namespace gdn_prep_mix_device {

struct operation_attributes_t {
    ttnn::prim::ChunkGdnPrepParams prep;   // qk_flat, v_flat, qk_norm set; Hk the key heads, HV the value heads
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
};

using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
using tensor_return_value_t = std::vector<Tensor>;

struct GdnPrepMixProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(const operation_attributes_t&, const tensor_args_t&,
                                                             tensor_return_value_t&);
};

struct GdnPrepMixDeviceOperation {
    using operation_attributes_t = gdn_prep_mix_device::operation_attributes_t;
    using tensor_args_t = gdn_prep_mix_device::tensor_args_t;
    using spec_return_value_t = gdn_prep_mix_device::spec_return_value_t;
    using tensor_return_value_t = gdn_prep_mix_device::tensor_return_value_t;
    using program_factory_t = std::variant<GdnPrepMixProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace gdn_prep_mix_device

// The prep of tokens [32 row0, 32 row0 + 32 NC) of every sequence of `mix` [B, T, C] (BFLOAT16 TILE, DRAM interleaved)
// for value heads H_v over key heads H_k (H_v a multiple of H_k), q at column 0, k at H_k S, v at 2 H_k S (S = head
// width); g and beta [B, NC 32, H_v] are that call's gates; `tinv` the WY inverse's method. Returns the stock prep's seven
// tensors.
std::vector<Tensor> gdn_prep_mix(const Tensor& mix, const Tensor& g, const Tensor& beta, const Tensor& eye,
                                 const Tensor& tril, const Tensor& ones, const Tensor& masks, uint32_t head_width,
                                 uint32_t key_heads, uint32_t value_heads, uint32_t row0, uint32_t chunks, float scale,
                                 const ttnn::DeviceComputeKernelConfig& compute_kernel_config,
                                 ttnn::prim::GdnTinv tinv = ttnn::prim::GdnTinv::HORNER);

enum class gdn_state_tiles_mode : uint32_t { fold_to_kv = 0, kv_to_rows = 1, rows_to_fold = 2 };

namespace gdn_state_tiles_device {

struct operation_attributes_t {
    gdn_state_tiles_mode mode;
    uint32_t tiles;      // output tiles
    uint32_t kt, vt;     // the state's key and value tiles (fold_to_kv, kv_to_rows)
    uint32_t wt;         // row width in tiles (rows_to_fold)
    uint32_t src_page;   // first source page
    uint32_t dst_page;   // first destination page
};

struct tensor_args_t {
    const Tensor& src;
    const Tensor& dst;
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

struct GdnStateTilesProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        std::vector<CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
    static void override_runtime_arguments(cached_program_t&, const operation_attributes_t&, const tensor_args_t&,
                                           tensor_return_value_t&);
};

struct GdnStateTilesDeviceOperation {
    using operation_attributes_t = gdn_state_tiles_device::operation_attributes_t;
    using tensor_args_t = gdn_state_tiles_device::tensor_args_t;
    using spec_return_value_t = gdn_state_tiles_device::spec_return_value_t;
    using tensor_return_value_t = gdn_state_tiles_device::tensor_return_value_t;
    using program_factory_t = std::variant<GdnStateTilesProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace gdn_state_tiles_device

// fold_to_kv: the state of `heads` heads of [K, V] = [32 kt, 32 vt] read from `src` pages from src_page on (its
// [heads, V, K] values in rows of 32) into a new [heads, K, V] FLOAT32 TILE tensor.
Tensor gdn_state_fold_to_kv(const Tensor& src, uint32_t src_page, uint32_t heads, uint32_t kt, uint32_t vt);
// kv_to_rows: the [heads, K, V] state `src` written into `dst` as [heads V, K] rows from page dst_page on.
void gdn_state_kv_to_rows(const Tensor& src, const Tensor& dst, uint32_t dst_page);
// rows_to_fold: `rows` rows of `src` from tile row src_row on ([rows, 32 wt] values) written into `dst` in rows of 32
// from page dst_page on.
void gdn_state_rows_to_fold(const Tensor& src, uint32_t src_row, uint32_t rows, const Tensor& dst, uint32_t dst_page);

}  // namespace ttggml
