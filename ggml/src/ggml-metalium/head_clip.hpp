// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <variant>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// Inkling 2's per-head norm clip (head-clip.hpp) as one program over x [1, 1, H, D] (H <= 32, D a multiple of 16):
//   x' = x [* scale],  out = x' min(1, threshold / (sqrt(sum_d x'^2) + eps))   per row (head)
// x and scale ([.., D], row 0 of its tiles, or [.., H, D]) FLOAT32 or BFLOAT16 TILE, DRAM interleaved; out [1, 1, H, D] TILE in
// out_dtype. x may also be the heads side by side in one row [.., 1, H * D] (row_heads): the reader gathers each head's
// 16-value face rows into its row.
// Heads are split in groups over cores (GGML_METALIUM_HEAD_CLIP_HEADS a core, default 1; 0 one core): each core computes its
// rows; the first core's tiles are packed first, the others then write their rows into them in its L1, and it writes the
// tiles. Per core: the reader holds the row's D / 32 tiles (columns past D and rows past H zeroed), the compute sums the squares
// on the FP32 destination (SFPU), reduces the rows, forms the factor and multiplies each tile by its column.
namespace ttggml {
using namespace ttnn;

namespace head_clip_device {

struct operation_attributes_t {
    float eps;
    float threshold;
    bool scaled;
    tt::tt_metal::DataType out_dtype;
    bool placed;   // the output BLOCK-sharded on core (0, 0) as one [32, D] shard (a KV cache update's input), else DRAM
    uint32_t row_heads;   // x one row [.., 1, H * D] (the heads side by side) with H = row_heads, else 0 (x [.., H, D])
    bool scale_plane;     // the scale [.., H, D] (one value an element), else one row of D values
    bool rms;             // each row's RMS norm, x / sqrt(mean(x^2) + eps), in place of the clip (threshold unused)
    bool has_tau;         // the factor times tau's one value
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& scale;   // x again where there is no scale (never read)
    const Tensor& tau;     // one value (its tile's (0, 0)); x again where there is none (never read)
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct HeadClipProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        std::vector<tt::tt_metal::CoreCoord> cores;   // a head group each; the first gathers and writes the tiles
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct HeadClipDeviceOperation {
    using operation_attributes_t = head_clip_device::operation_attributes_t;
    using tensor_args_t          = head_clip_device::tensor_args_t;
    using spec_return_value_t    = head_clip_device::spec_return_value_t;
    using tensor_return_value_t  = head_clip_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::HeadClipProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace head_clip_device

// Why x and the scale are not operands head_clip takes, or nullptr. row_heads: x is one row of row_heads heads.
const char * head_clip_operand_refusal(const Tensor& x, const Tensor * scale, uint32_t row_heads = 0, bool scale_plane = false);

ttnn::Tensor head_clip(const Tensor& x, const Tensor * scale, float eps, float threshold, tt::tt_metal::DataType out_dtype,
                       bool placed = false, uint32_t row_heads = 0, bool scale_plane = false, bool rms = false,
                       const Tensor * tau = nullptr);

} // namespace ttggml

struct ggml_backend_metalium_context;
struct ggml_metalium_head_clip_site;
struct ggml_metalium_head_norm_site;

// The fusion's run (compiler.cpp): the site's root written, through the program or per op.
void ggml_metalium_head_clip_run(ggml_backend_metalium_context * ctx, const ggml_metalium_head_clip_site & site);
// The head_norm fusion's run: a per-head RMS norm read only by KV cache writes, through the program (row input, placed).
void ggml_metalium_head_norm_run(ggml_backend_metalium_context * ctx, const ggml_metalium_head_norm_site & site);
