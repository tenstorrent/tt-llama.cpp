// SPDX-License-Identifier: MIT

#pragma once

#include "rope-lowering.hpp"

#include <optional>
#include <tuple>
#include <variant>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

namespace ttggml {
using namespace ttnn;

// What one ROPE program computes. tokens: src [1, T, H, D] (or the flat row block of gather_heads) rotated, a tile = 32
// head rows of one token. table: no source; per token its window's cos and sin rows, [1, 2, T, window] FLOAT32 tiles, 1
// and 0 on pass-through columns. heads: src [1, H, T, D] head-major rotated with those tables. cache: as tokens, each
// rotated head row written into a KV cache [1, H, capacity, D] at the row a device slot tensor names; the cache is the output.
// rows: one token's heads read from its flat projection row [1, 1, 1, H * D] as the rows of one row block, normalized, times
// the weight and rotated with the replicated one-token tables: [1, 1, H, D], or written into a cache as the cache form.
enum class rope_form : uint8_t { tokens, table, heads, cache, rows };

namespace rope_device {

struct operation_attributes_t {
    tt::tt_metal::MemoryConfig output_mem_config;
    // Nonzero: src is one flat row block [1, 1, T, gather_heads * D] and the reader gathers the head rows into [1, T, gather_heads, D] tiles.
    // heads form: src is the flat [1, 1, T, gather_heads * D] and the reader takes head h's tiles from it in place of a
    // head-major [1, H, T, D] (rope_heads_norm).
    uint32_t gather_heads;
    ggml_metalium_rope_lowering lowering;
    // The rope_tile_stream path: a whole partner tile read as is, the window's coefficient tiles resident in L1, writes
    // flushed per tile and acknowledged once, four tiles in flight a stream.
    bool stream;
    rope_form form;
    uint32_t table_tokens;   // table: the token count T
    // tokens and cache forms (and the heads form over a flat source): the source is RMS-normalized over each head row (eps)
    // and multiplied by `weight` before the rotation (ROPE(MUL(RMS_NORM(x), w))); the window covers the whole head.
    bool norm = false;
    float norm_eps = 0.0f;
    // table form at one token: the token's cos and sin in every row of their tiles (the rows form reads them so)
    bool table_replicate = false;
    // rows form: the heads a core gathers and the head tiles it writes
    uint32_t rows_heads_per_core = 0;
    uint32_t rows_tiles_per_core = 0;
};

// positions: (U)INT32 row-major, lowering.position_rows * n_token entries. coefficients: the FLOAT32 tile row
// [1, 1, 32, head_cols] whose first GGML_METALIUM_ROPE_SECTION_ROWS * position_rows rows are ggml_metalium_rope_coefficients.
// plan: the UINT32 words of ggml_metalium_rope_plan. cache form: `cache` BFLOAT16 TILE DRAM-interleaved
// [1, H, capacity, D] written in place, `slots` the 32-bit ROW_MAJOR device row whose entry t is token t's cache row
// (an entry at or past capacity writes nothing).
struct tensor_args_t {
    const Tensor& src;
    const Tensor& positions;
    const Tensor& coefficients;
    const Tensor& plan;
    std::optional<Tensor> cache;
    std::optional<Tensor> slots;
    // norm: w [D] as a TILE tensor whose first row holds it (BFLOAT16 or FLOAT32)
    std::optional<Tensor> weight;
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct RoPEProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        tt::tt_metal::CoreRangeSet all_cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value);

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value);
};

} // namespace program

struct RoPEDeviceOperation {
    using operation_attributes_t = rope_device::operation_attributes_t;
    using tensor_args_t = rope_device::tensor_args_t;
    using spec_return_value_t = rope_device::spec_return_value_t;
    using tensor_return_value_t = rope_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::RoPEProgramFactory>;

    static program_factory_t select_program_factory(
        const operation_attributes_t&,
        const tensor_args_t&);

    static void validate_on_program_cache_hit(
        const operation_attributes_t&,
        const tensor_args_t&);

    static void validate_on_program_cache_miss(
        const operation_attributes_t&,
        const tensor_args_t&);

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t&,
        const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t&,
        const tensor_args_t&);

    // output_mem_config: the placement the consumer reads (a sharded KV update input); the source's by default.
    static std::tuple<operation_attributes_t, tensor_args_t> invoke(
        const Tensor& src,
        const Tensor& positions,
        const Tensor& coefficients,
        const Tensor& plan,
        const ggml_metalium_rope_lowering& lowering,
        std::optional<tt::tt_metal::MemoryConfig> output_mem_config,
        uint32_t gather_heads,
        bool stream,
        rope_form form = rope_form::tokens,
        uint32_t table_tokens = 0,
        std::optional<Tensor> cache = std::nullopt,
        std::optional<Tensor> slots = std::nullopt,
        std::optional<Tensor> norm_weight = std::nullopt,
        float norm_eps = 0.0f,
        bool table_replicate = false,
        uint32_t rows_heads_per_core = 0,
        uint32_t rows_tiles_per_core = 0);
};

} // namespace rope_device

// The window's cos and sin per token of `positions` ([1, 2, T, active_tiles x 32] FLOAT32 TILE, DRAM interleaved). One program.
// replicate (T = 1): the token's values in all 32 rows.
ttnn::Tensor rope_tables(
    const Tensor& positions,
    const Tensor& coefficients,
    const ggml_metalium_rope_lowering& lowering,
    uint32_t n_tokens,
    bool replicate = false);

// src [1, H, T, D] head-major (T a tile multiple) rotated per ggml's ROPE with rope_tables' output. One program.
ttnn::Tensor rope_heads(
    const Tensor& src,
    const Tensor& tables,
    const Tensor& plan,
    const ggml_metalium_rope_lowering& lowering,
    std::optional<tt::tt_metal::MemoryConfig> output_mem_config = std::nullopt,
    bool stream = false);

// The heads [1, H, T, D] of the flat projection rows src [1, 1, T, H * D] (T a tile multiple), each head row RMS-normalized
// (eps), times weight [D], then rotated with rope_tables' output: ROPE(MUL(RMS_NORM(x), w)) head-major, with no head-split
// copy and no separate norm. The window is the whole head, half pairing with whole partner tiles. One program.
ttnn::Tensor rope_heads_norm(
    const Tensor& src,
    uint32_t heads,
    const Tensor& tables,
    const Tensor& plan,
    const ggml_metalium_rope_lowering& lowering,
    const Tensor& norm_weight,
    float norm_eps);

// The partner tile of each window tile when a half pairing's partners are whole tiles (4 bits each, tile t at bits 4 t),
// else nullopt (also for the adjacent pairing). rope_heads_norm takes a lowering with a value.
std::optional<uint32_t> rope_heads_norm_partners(const ggml_metalium_rope_lowering& lowering);

// One token's heads of its flat projection row src [1, 1, 1, H * D] (BFLOAT16 or FLOAT32 TILE, interleaved), each head row
// RMS-normalized (eps), times weight [D], rotated with rope_tables' replicated one-token tables: the heads are the rows of
// one row block, gathered from the row in place. Returns [1, 1, H, D] in src's dtype (DRAM interleaved), or with `cache` and
// `slots` writes the rows into the cache as rope_into_cache does and returns the cache. heads_per_core heads gathered and
// tiles_per_core head tiles written a core. One program.
ttnn::Tensor rope_rows_norm(
    const Tensor& src,
    uint32_t heads,
    const Tensor& tables,
    const Tensor& plan,
    const ggml_metalium_rope_lowering& lowering,
    const Tensor& norm_weight,
    float norm_eps,
    std::optional<Tensor> cache,
    std::optional<Tensor> slots,
    uint32_t heads_per_core,
    uint32_t tiles_per_core);

// The most heads one core of rope_rows_norm gathers from a src of this dtype (a head row per 64-byte read: every row of a
// FLOAT32 tile, every other row of a BFLOAT16 one).
uint32_t rope_rows_norm_max_heads_per_core(tt::tt_metal::DataType src_dtype);

// src [1, T, H, D] (or the flat row block, gather_heads != 0) rotated per ggml's ROPE with the lowering, coefficient tile
// row and plan. With norm_weight, src is RMS-normalized per head row (norm_eps) and multiplied by it first. One program.
ttnn::Tensor rope(
    const Tensor& src,
    const Tensor& positions,
    const Tensor& coefficients,
    const Tensor& plan,
    const ggml_metalium_rope_lowering& lowering,
    std::optional<tt::tt_metal::MemoryConfig> output_mem_config = std::nullopt,
    uint32_t gather_heads = 0,
    bool stream = false,
    std::optional<Tensor> norm_weight = std::nullopt,
    float norm_eps = 0.0f);

// rope's rotation of src written straight into `cache` ([1, H, capacity, D], BFLOAT16 TILE DRAM interleaved), each token's
// head rows at the row slots[t] (32-bit ROW_MAJOR on device) so a captured trace replays with the current slots. src BFLOAT16. Returns `cache`. One program.
ttnn::Tensor rope_into_cache(
    const Tensor& src,
    const Tensor& positions,
    const Tensor& coefficients,
    const Tensor& plan,
    const ggml_metalium_rope_lowering& lowering,
    const Tensor& cache,
    const Tensor& slots,
    uint32_t gather_heads = 0,
    bool stream = false,
    std::optional<Tensor> norm_weight = std::nullopt,
    float norm_eps = 0.0f);

} // namespace ttggml
