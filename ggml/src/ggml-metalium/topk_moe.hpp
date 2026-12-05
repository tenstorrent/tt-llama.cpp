// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// The MoE router of build_moe_ffn as one data-movement program (kernels/topk_moe_dm.cpp): from the [1, 1, T, E] logits
// (FLOAT32 or BFLOAT16 TILE) and an optional FLOAT32 [1, 1, 1, E] selection bias, the k ids of every row ([1, 1, T, k]
// UINT32 TILE, in descending order of the score) and their weights ([1, 1, T, k] FLOAT32 TILE): the gate (identity,
// softmax, sigmoid or sqrt(softplus)) in FLOAT32, the k largest of gate + bias compared exactly, then the optional
// softmax over the k weights, the normalization by max(sum, clamp_min) and the scale; with expert groups the pick takes
// the experts of the groups_used groups whose two largest scores add up largest. On request the ids also as [1, 1, T, k]
// UINT16 ROW_MAJOR (the form ttnn::experimental::moe_compute reads). The rows are spread over the
// compute grid, a core a run of rows. The program is cached per attributes and operand specs; the addresses are runtime
// arguments.
namespace ttggml {
using namespace ttnn;

enum class topk_moe_gate : uint32_t {
    identity = 0,
    softmax = 1,
    sigmoid = 2,
    sqrt_softplus = 3,
};

namespace topk_moe_device {

struct operation_attributes_t {
    uint32_t experts;
    uint32_t k;
    topk_moe_gate gate;
    bool weight_softmax;  // a softmax over the k weights
    bool norm;            // w / max(sum w, clamp_min)
    bool scaled;          // w * scale
    float clamp_min;
    float scale;
    uint32_t groups = 1;       // expert groups; a group's score is the sum of its two largest scores
    uint32_t groups_used = 1;  // the groups whose experts are picked from
    bool ids_rows_u16 = false; // also the ids as [1, 1, T, k] UINT16 ROW_MAJOR (E <= 65536)
    bool fast = false;         // the fast router (ROUTE_FAST / ROUTE_FAST_UNSCORED): the same picks and weights
    bool norm_add = false;     // the normalization is w / (sum + clamp_min) (an epsilon), not w / max(sum, clamp_min)
    bool weights_column = false; // the weights as one [1, 1, k, 1] column tile, w[q] at (q, 0) (T = 1, k <= 32)
};

struct tensor_args_t {
    const Tensor & logits;
    std::optional<Tensor> bias;
};

// the ids, the weights, and the UINT16 ROW_MAJOR ids where requested
using spec_return_value_t   = std::vector<tt::tt_metal::TensorSpec>;
using tensor_return_value_t = std::vector<ttnn::Tensor>;

namespace program {

struct TopkMoeProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle dm;
        std::vector<tt::tt_metal::CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t &, const tensor_args_t &, tensor_return_value_t &);
    static void override_runtime_arguments(cached_program_t &, const operation_attributes_t &, const tensor_args_t &,
                                           tensor_return_value_t &);
};

} // namespace program

struct TopkMoeDeviceOperation {
    using operation_attributes_t = topk_moe_device::operation_attributes_t;
    using tensor_args_t          = topk_moe_device::tensor_args_t;
    using spec_return_value_t    = topk_moe_device::spec_return_value_t;
    using tensor_return_value_t  = topk_moe_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::TopkMoeProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_hit(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_miss(const operation_attributes_t &, const tensor_args_t &);
    static spec_return_value_t compute_output_specs(const operation_attributes_t &, const tensor_args_t &);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t &, const tensor_args_t &);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t &, const tensor_args_t &);
};

} // namespace topk_moe_device

struct topk_moe_result {
    ttnn::Tensor ids;
    ttnn::Tensor weights;
    std::optional<ttnn::Tensor> ids_rows_u16;   // with attributes.ids_rows_u16
};

// The ids and the weights of the router over `logits` ([1, 1, T, E]); `bias` a FLOAT32 [1, 1, 1, E] TILE row or none.
topk_moe_result topk_moe(const Tensor & logits, const std::optional<Tensor> & bias,
                         const topk_moe_device::operation_attributes_t & attributes);

// The routers the pruned sigmoid path takes (GGML_METALIUM_ROUTE_FAST): its exact flags and k largest live on the stack.
constexpr uint32_t topk_moe_fast_max_experts = 1024;
constexpr uint32_t topk_moe_fast_max_k = 32;

// The widest row the program holds in one core's L1 (the row, the bias, the gated scores and the output rows).
constexpr uint32_t topk_moe_max_experts = 8192;

} // namespace ttggml
