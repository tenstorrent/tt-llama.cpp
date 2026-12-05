// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// The RMS norm of few tile rows over the whole grid in two programs (the prefill_norm_wide path). x [1, 1, T, n] TILE,
// DRAM interleaved, BFLOAT16 or FLOAT32, n a multiple of 32. Work is split into units of one tile row and one column
// chunk (chunks per row from the grid and the row count).
//   rms_norm_wide_stats: per unit the row sums of x^2 over the chunk, one FLOAT32 partial tile (first column) of the
//     partials [1, 1, T, chunks x 32]; with a residual r (x's shape and dtype) x + r first, written as s (x's dtype),
//     the statistics of s. Returns {partials} or {partials, s}.
//   rms_norm_wide_apply: per unit 1 / sqrt(sum of the row's partials / n + eps), x times it, times the weight's first row
//     where given ([1, 1, 1, n] TILE, BFLOAT16 or FLOAT32), in the output dtype.
// FP32 destination throughout; the squares, the row reduce and the broadcasts run on the FPU as ttnn's interleaved norm
// runs them, the partials' sum and the rsqrt on the SFPU at FP32.
namespace ttggml {
using namespace ttnn;

namespace rms_norm_wide_device {

struct split_t {
    uint32_t rows;     // tile rows
    uint32_t width;    // tile columns
    uint32_t chunks;   // column chunks a row
};

struct stats_attributes_t {
    split_t split;
};

struct stats_tensors_t {
    const Tensor& x;
    const std::optional<const Tensor> residual;
};

struct apply_attributes_t {
    split_t split;
    float eps;
    uint32_t n;
    tt::tt_metal::DataType output_dtype;
};

struct apply_tensors_t {
    const Tensor& x;
    const Tensor& partials;
    const std::optional<const Tensor> weight;
};

// The one-pass form (rms_norm_wide_fused): s = x + residual and the norm of s in one program, one unit (a tile row's
// column chunk) a core; the row's chunk cores exchange their FLOAT32 partial tiles over the NoC instead of through DRAM, and
// each core keeps its chunk of s in L1 for the apply. Returns {s, normed}.
struct fused_attributes_t {
    split_t split;
    float eps;
    uint32_t n;
    tt::tt_metal::DataType output_dtype;
};

struct fused_tensors_t {
    const Tensor& x;
    const Tensor& residual;
    const std::optional<const Tensor> weight;
};

namespace program {

struct FusedProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        std::vector<CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
    static cached_program_t create(const fused_attributes_t&, const fused_tensors_t&, std::vector<Tensor>&);
    static void override_runtime_arguments(cached_program_t&, const fused_attributes_t&, const fused_tensors_t&, std::vector<Tensor>&);
};

struct StatsProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        tt::tt_metal::CoreRangeSet all_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
    static cached_program_t create(const stats_attributes_t&, const stats_tensors_t&, std::vector<Tensor>&);
    static void override_runtime_arguments(cached_program_t&, const stats_attributes_t&, const stats_tensors_t&, std::vector<Tensor>&);
};

struct ApplyProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        tt::tt_metal::CoreRangeSet all_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
    static cached_program_t create(const apply_attributes_t&, const apply_tensors_t&, Tensor&);
    static void override_runtime_arguments(cached_program_t&, const apply_attributes_t&, const apply_tensors_t&, Tensor&);
};

} // namespace program

struct StatsDeviceOperation {
    using operation_attributes_t = stats_attributes_t;
    using tensor_args_t          = stats_tensors_t;
    using spec_return_value_t    = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t  = std::vector<Tensor>;
    using program_factory_t      = std::variant<program::StatsProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

struct FusedDeviceOperation {
    using operation_attributes_t = fused_attributes_t;
    using tensor_args_t          = fused_tensors_t;
    using spec_return_value_t    = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t  = std::vector<Tensor>;
    using program_factory_t      = std::variant<program::FusedProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

struct ApplyDeviceOperation {
    using operation_attributes_t = apply_attributes_t;
    using tensor_args_t          = apply_tensors_t;
    using spec_return_value_t    = tt::tt_metal::TensorSpec;
    using tensor_return_value_t  = Tensor;
    using program_factory_t      = std::variant<program::ApplyProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace rms_norm_wide_device

std::vector<Tensor> rms_norm_wide_stats(const Tensor& x, const std::optional<const Tensor>& residual, uint32_t chunks);
// The most chunks a row the one-pass form exchanges partials among.
constexpr uint32_t RMS_NORM_WIDE_FUSED_MAX_CHUNKS = 16;
std::vector<Tensor> rms_norm_wide_fused(const Tensor& x, const Tensor& residual, const std::optional<const Tensor>& weight, float eps,
                                        uint32_t chunks);
Tensor rms_norm_wide_apply(const Tensor& x, const Tensor& partials, const std::optional<const Tensor>& weight, float eps,
                           tt::tt_metal::DataType output_dtype, uint32_t chunks);

} // namespace ttggml
