// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <tuple>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <tt-metalium/base_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

#include "ggml.h"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

// Decode attention of one stream over a Q8_0 / Q4_0 KV cache's records (kv_quant.hpp), read in place: no dequantized
// copy of the cache. Each pass is the GGUF decode matmul y = x @ W (kernels/kvq_attend_compute.cpp) over the stream's
// records, its units (N tile, K tile) split over the grid in contiguous runs, fp32 partials of a split N tile added on
// the core that holds its last K tile.
namespace ttggml {
using namespace ttnn;

namespace kvq_attend_device {

struct operation_attributes_t {
    uint32_t pass;  // 0: scores (x = q), 1: values (x = the softmax weights)
    ggml_type type;
    uint32_t kv_heads, head_dim, q_heads;
    uint32_t capacity;  // cache rows a stream
    uint32_t n_kv;      // rows read, from row 0 (a runtime argument)
    uint32_t stream;    // the stream read and its index in the position page (runtime arguments)
    uint32_t blocks;    // pass 0: the scores as [1, blocks, 32, n_kv / blocks] (the same tiles in the same order)
    // A block of the heads: KV heads [head0, head0 + kv_heads) of the records' heads_total, q rows [q_row0, q_row0 +
    // q_heads) of slab `slab` of q and of the output, [1, slabs, rows, head_dim] (q_row0 a multiple of 32; runtime
    // arguments but heads_total).
    uint32_t heads_total, head0, q_row0, slab;
    uint32_t mask_slab, mask_row;  // pass 0 with a mask: the mask row [mask_slab, 0, mask_row, :] (runtime arguments)
    // Problems: the call runs `problems` blocks at once, problem p being block first_problem + p of a run of slabs of
    // head_blocks blocks each: slab s = (first_problem + p) / head_blocks, block b = the remainder, so KV heads from
    // head0 + b kv_heads, q rows from q_row0 + b q_heads of slab slab + s, stream stream + s stream_step, the mask row
    // of slab mask_slab + s (mask_per_slab) or row mask_row + s. All but `problems` are runtime arguments.
    uint32_t problems = 1, first_problem = 0, head_blocks = 1, stream_step = 0, mask_per_slab = 1;

    static constexpr auto attribute_names =
        std::forward_as_tuple("pass", "type", "kv_heads", "head_dim", "q_heads", "problems");
    auto attribute_values() const { return std::forward_as_tuple(pass, type, kv_heads, head_dim, q_heads, problems); }
};

struct tensor_args_t {
    // pass 0: q, [1, slabs, q rows, head_dim]; pass 1: the weights transposed, [1, 1, problems n_kv, 32] (problem p's
    // token tile T at tile p n_kv / 32 + T, [token][q row]). BFLOAT16 TILE, DRAM interleaved.
    const Tensor & x;
    const Tensor & records;           // the K (pass 0) or V (pass 1) cache's records
    std::optional<Tensor> positions;  // pass 0: INT32 position page; each stream's rows past its position are -inf
    std::optional<Tensor> out;        // pass 1: the [1, 1, q rows, head_dim] result to write the block's rows into
    // The softmax statistics, [1, 1, problems stats rows, 32] FLOAT32 TILE, a block of rows a problem, one row a core
    // of the grid: pass 0 writes each core's row maxima (kvq_softmax reads them); pass 1 reads kvq_softmax's row sums
    // and divides by their total.
    std::optional<Tensor> stats;
    // pass 0: an additive 0 / -inf mask [slabs, 1, rows, n_kv] (TILE, BFLOAT16 or FLOAT32) in place of the causal
    // limit; needs `stats`.
    std::optional<Tensor> mask;
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

namespace program {

struct KvqAttendProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader, writer, compute;
        std::vector<CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
    static cached_program_t create(const operation_attributes_t &, const tensor_args_t &, tensor_return_value_t &);
    static void override_runtime_arguments(cached_program_t &, const operation_attributes_t &, const tensor_args_t &,
                                           tensor_return_value_t &);
};

}  // namespace program

struct KvqAttendDeviceOperation {
    using operation_attributes_t = kvq_attend_device::operation_attributes_t;
    using tensor_args_t = kvq_attend_device::tensor_args_t;
    using spec_return_value_t = kvq_attend_device::spec_return_value_t;
    using tensor_return_value_t = kvq_attend_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::KvqAttendProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_hit(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_miss(const operation_attributes_t &, const tensor_args_t &);
    static spec_return_value_t compute_output_specs(const operation_attributes_t &, const tensor_args_t &);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t &, const tensor_args_t &);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t &, const tensor_args_t &);
};

}  // namespace kvq_attend_device

namespace kvq_softmax_device {

struct operation_attributes_t {
    float scale;

    static constexpr auto attribute_names = std::forward_as_tuple("scale");
    auto attribute_values() const { return std::forward_as_tuple(scale); }
};

struct tensor_args_t {
    const Tensor & scores;   // kvq_scores' FLOAT32 tiles
    const Tensor & maxima;   // kvq_scores' row maxima
    const Tensor & weights;  // BFLOAT16, the scores' shape: written in place
    const Tensor & sums;     // each core's row sums: written in place
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

namespace program {

struct KvqSoftmaxProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader, writer, compute;
        std::vector<CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
    static cached_program_t create(const operation_attributes_t &, const tensor_args_t &, tensor_return_value_t &);
    static void override_runtime_arguments(cached_program_t &, const operation_attributes_t &, const tensor_args_t &,
                                           tensor_return_value_t &);
};

}  // namespace program

struct KvqSoftmaxDeviceOperation {
    using operation_attributes_t = kvq_softmax_device::operation_attributes_t;
    using tensor_args_t = kvq_softmax_device::tensor_args_t;
    using spec_return_value_t = kvq_softmax_device::spec_return_value_t;
    using tensor_return_value_t = kvq_softmax_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::KvqSoftmaxProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_hit(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_miss(const operation_attributes_t &, const tensor_args_t &);
    static spec_return_value_t compute_output_specs(const operation_attributes_t &, const tensor_args_t &);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t &, const tensor_args_t &);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t &, const tensor_args_t &);
};

}  // namespace kvq_softmax_device

namespace kvq_rotate_write_device {

struct operation_attributes_t {
    ggml_type type;
    uint32_t width;   // channels a row
    uint32_t n_rows;  // cache rows the records hold
    bool heads;       // the source is [1, 1, H, D] (head rows), else [1, 1, 1, width]
    tt::tt_metal::MathFidelity fidelity;
    bool fp32_acc;

    static constexpr auto attribute_names = std::forward_as_tuple("type", "width", "heads");
    auto attribute_values() const { return std::forward_as_tuple(type, width, heads); }
};

struct tensor_args_t {
    const Tensor & src;      // one token's rows before the rotation, BFLOAT16 or FLOAT32 TILE, DRAM interleaved
    const Tensor & rot;      // [1, 1, D, D] TILE: llama's rotation of a head's D channels (ggml's src0 of the MUL_MAT)
    const Tensor & index;    // [1, 1] INT32 ROW_MAJOR: the token's cache row, negative to skip
    const Tensor & records;  // written in place (also the op output)
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

namespace program {

struct KvqRotateWriteProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader, writer;
        std::vector<CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
    static cached_program_t create(const operation_attributes_t &, const tensor_args_t &, tensor_return_value_t &);
    static void override_runtime_arguments(cached_program_t &, const operation_attributes_t &, const tensor_args_t &,
                                           tensor_return_value_t &);
};

}  // namespace program

struct KvqRotateWriteDeviceOperation {
    using operation_attributes_t = kvq_rotate_write_device::operation_attributes_t;
    using tensor_args_t = kvq_rotate_write_device::tensor_args_t;
    using spec_return_value_t = kvq_rotate_write_device::spec_return_value_t;
    using tensor_return_value_t = kvq_rotate_write_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::KvqRotateWriteProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_hit(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_miss(const operation_attributes_t &, const tensor_args_t &);
    static spec_return_value_t compute_output_specs(const operation_attributes_t &, const tensor_args_t &);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t &, const tensor_args_t &);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t &, const tensor_args_t &);
};

}  // namespace kvq_rotate_write_device

// One token's K or V rows rotated by llama's attention rotation (rows times rot^T, each head's D channels, the FPU at the
// given fidelity and accumulation, rounded to the source's format) and quantized into a Q8_0 / Q4_0 cache's records at
// the cache row in `index`: one program, a core a channel tile. Source [1, 1, 1, width] or [1, 1, H, D] (`heads`).
Tensor kvq_rotate_write(const Tensor & src, const Tensor & rot, const Tensor & index, const Tensor & records, ggml_type type,
                        uint32_t width, uint32_t n_rows, tt::tt_metal::MathFidelity fidelity, bool fp32_acc);

// A block of a cache's KV heads and the q rows that read them: KV heads [head0, head0 + kv_heads) of the records'
// heads_total (0: kv_heads), q rows from q_row0 (a multiple of 32) of slab `slab` of a [1, slabs, rows, head_dim] q
// and output (one slab a stream).
struct kvq_heads {
    uint32_t heads_total = 0, head0 = 0, q_row0 = 0, slab = 0;
};

// An additive 0 / -inf mask's row for a call: row `row` of slab `slab` of a [slabs, 1, rows, n_kv] TILE tensor.
struct kvq_mask {
    const Tensor * mask = nullptr;
    uint32_t slab = 0, row = 0;
};

// Several blocks in one call (operation_attributes_t): `count` problems from `first` of a run of slabs of head_blocks
// blocks; the scores are [1, count, 32, n_kv], the weights [1, 1, count n_kv, 32], the statistics count blocks.
struct kvq_problems {
    uint32_t count = 1, first = 0, head_blocks = 1, stream_step = 0, mask_per_slab = 1;
};

// q K^T over rows [0, n_kv) of `stream` of a K cache's records: [1, blocks, 32, n_kv / blocks] FLOAT32, token tile n
// at tile n, row h q row q_row0 + h's scores against KV head head0 + h / (q_heads / kv_heads) (rows past q_heads zero),
// unscaled, q_heads the rows q has from q_row0 up to 32; with `positions`, rows past the stream's position are -inf;
// with `maxima`, each core's row maxima of the scores it finished (kvq_attend_stats).
Tensor kvq_scores(const Tensor & q, const Tensor & records, const std::optional<Tensor> & positions, ggml_type type,
                  uint32_t kv_heads, uint32_t head_dim, uint32_t capacity, uint32_t n_kv, uint32_t stream,
                  const std::optional<Tensor> & maxima = std::nullopt, uint32_t blocks = 1, kvq_heads heads = {},
                  kvq_mask mask = {}, kvq_problems problems = {});

// The softmax numerators exp(scale (s - M)) of kvq_scores' tiles in BFLOAT16, M the row maxima's maximum, written
// transposed into the [1, 1, n_kv, 32] `weights`; each core's row sums into `sums`. Returns `weights`.
Tensor kvq_softmax(const Tensor & scores, const Tensor & maxima, const Tensor & weights, const Tensor & sums, float scale);

// weights V over rows [0, n_kv) of `stream` of a V cache's records, the weights transposed ([1, 1, n_kv, 32]):
// [1, 1, q_heads, head_dim] BFLOAT16, row h the weights' column h against KV head head0 + h / (q_heads / kv_heads); with `sums`, divided by the sums' total; with `out`
// (q rows from q_row0), written there.
Tensor kvq_values(const Tensor & weights, const Tensor & records, ggml_type type, uint32_t kv_heads, uint32_t head_dim,
                  uint32_t q_heads, uint32_t capacity, uint32_t n_kv, uint32_t stream,
                  const std::optional<Tensor> & sums = std::nullopt, kvq_heads heads = {},
                  const std::optional<Tensor> & out = std::nullopt, kvq_problems problems = {});

// Whether kvq_attend takes q_heads over kv_heads: up to 32 q heads, or blocks of KV heads whose q rows fill a tile.
bool kvq_attend_heads(uint32_t q_heads, uint32_t kv_heads);

// A [1, 1, problems rows, 32] FLOAT32 tensor for the softmax statistics, one row a core of the grid a problem.
Tensor kvq_attend_stats(tt::tt_metal::distributed::MeshDevice * device, uint32_t problems = 1);

// softmax(scale q K^T) V of q's [1, slabs, q_heads, head_dim], three programs and no ttnn op: kvq_scores (with the row
// maxima), kvq_softmax, kvq_values (with the sums), each over every slab and every block of KV heads whose q rows fill
// a tile (more than 32 q heads: several) at once, as many as the scores' tile budget holds. Slab s reads stream first + s (stream_per_slab) or `first` (several query tokens of one
// stream), causal to its position in `positions`, or under row s of `mask` ([1 | slabs, 1, rows, n_kv], an additive
// 0 / -inf mask, slab s's row s of mask slab 0, or row 0 of mask slab s with stream_per_slab).
// Returns [1, slabs, q_heads, head_dim] BFLOAT16.
Tensor kvq_attend(const Tensor & q, const Tensor & k_records, ggml_type k_type, const Tensor & v_records, ggml_type v_type,
                  const std::optional<Tensor> & positions, uint32_t kv_heads, uint32_t head_dim, uint32_t capacity,
                  uint32_t n_kv, uint32_t first, float scale, const std::optional<Tensor> & mask = std::nullopt,
                  bool stream_per_slab = true);

}  // namespace ttggml
