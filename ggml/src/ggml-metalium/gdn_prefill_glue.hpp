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

// The token-major conv window's history rows moved between a recurrent store's row fold and tiles by one data-movement
// program each way (the gdn_prefill_glue path): the K = taps - 1 rows of each sequence's [K, C] window, k fastest in
// ggml order, read from the fold (FLOAT32, rows of 32) into the conv program's [1, B, K, C] BFLOAT16 tiles (round to
// nearest even, as the typecast), and the last K token rows of x [1, B, T, C] BFLOAT16 written into the fold in place
// (exact). No transposes, reshapes, slices, tilizes or typecasts.
namespace ttggml {
using namespace ttnn;

enum class conv_state_rows_mode : uint32_t { fold_to_history = 0, tokens_to_fold = 1 };

namespace conv_state_rows_device {

struct operation_attributes_t {
    conv_state_rows_mode mode;
    uint32_t k;           // history rows, taps - 1
    uint32_t sequences;   // B
    uint32_t base_row;    // the fold's first row of sequence 0
    uint32_t tokens;      // T of x (tokens_to_fold)
};

struct tensor_args_t {
    const Tensor& src;
    const Tensor& dst;
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

struct ConvStateRowsProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle kernel;
        std::vector<CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
    static void override_runtime_arguments(cached_program_t&, const operation_attributes_t&, const tensor_args_t&,
                                           tensor_return_value_t&);
};

struct ConvStateRowsDeviceOperation {
    using operation_attributes_t = conv_state_rows_device::operation_attributes_t;
    using tensor_args_t = conv_state_rows_device::tensor_args_t;
    using spec_return_value_t = conv_state_rows_device::spec_return_value_t;
    using tensor_return_value_t = conv_state_rows_device::tensor_return_value_t;
    using program_factory_t = std::variant<ConvStateRowsProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace conv_state_rows_device

// The [K, C] windows of `sequences` sequences from `fold` (FLOAT32 rows of 32 from fold row base_row on) as a new
// [1, B, K, C] BFLOAT16 TILE tensor.
Tensor conv_history_from_fold(const Tensor& fold, uint32_t base_row, uint32_t sequences, uint32_t k, uint32_t channels);
// The last k token rows of x [1, B, T, C] (BFLOAT16 TILE, T >= k) written into `fold` from fold row base_row on.
void conv_tokens_to_fold(const Tensor& x, uint32_t k, const Tensor& fold, uint32_t base_row);

}  // namespace ttggml
