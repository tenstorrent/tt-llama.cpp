// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <tuple>
#include <variant>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

#include "compute-policy.hpp"

// The Mamba-2 SSM_SCAN of one node as one program (compute-policy.hpp, ggml_metalium_plan_ssm_scan_fused, decides which
// nodes): per sequence b and token t, dt' = softplus(dt), dA = exp(dt' A), S' = S dA + B (x dt'), y = sum_k S' C, head h
// reading group h / (n_head / n_group), FLOAT32 on the SFPU; the state of each sequence stays in L1 from token to token.
// The operands are read where they live: x, B and C may be column ranges of one tensor (the SILU(xBC) rows), each
// operand is a device tensor, the operand's first element in its flat order and its token and sequence strides there;
// the state row of sequence b is ids[b], read on the device from the index page. Two state forms
// (ggml_metalium_ssm_scan_state_form):
//   store: the one-row store's row fold [1, rows, D / 32, 32] FLOAT32 (D = d_state x head_dim x n_head), updated in
//          place in row store_row (one sequence, one snapshot); the output is y, [1, 1, T, head_dim x n_head] FLOAT32.
//   plain: a [rows, n_head, head_dim, d_state] tensor (BFLOAT16 or FLOAT32), read only; the output is y then the K
//          state snapshots, [1, 1, T x B + K x B x d_state, head_dim x n_head] FLOAT32 (the SSM_SCAN result held as rows):
//          y of (b, t) in row b T + t, slot s (the state after token T - 1 - s) of sequence b in the d_state rows from
//          T B + (s B + b) d_state. A slot past the tokens is not written, as on the CPU.
// The program is cached per geometry, token, sequence and snapshot count, form, operand layouts and fidelity; the
// addresses and store_row are runtime arguments, so a trace replays it over the store at its fixed address.
namespace ttggml {
using namespace ttnn;

namespace ssm_scan_fused_device {

// The operands in reader order; x, B and C may name one tensor.
enum operand_index : uint32_t { operand_x, operand_dt, operand_a, operand_b, operand_c, operand_ids, operand_count };

struct operation_attributes_t {
    uint32_t d_state;
    uint32_t head_dim;
    uint32_t n_head;
    uint32_t n_group;
    uint32_t tokens;
    uint32_t seqs;
    uint32_t snapshots;
    ggml_metalium_ssm_scan_state_form form;
    std::array<uint32_t, operand_count> first;          // each operand's first element in its tensor's flat order
    std::array<uint32_t, operand_count> token_stride;   // elements from one token to the next (none for A and the ids)
    std::array<uint32_t, operand_count> seq_stride;     // elements from one sequence to the next (none for A and the ids)
    uint32_t store_row;                                 // the store form's destination row (a runtime argument)
    tt::tt_metal::MathFidelity fidelity;                // the y reduce's matmuls
    tt::tt_metal::MemoryConfig output_mem_config;
    // The gate form (one token in a store): y = (y + D[h] x) SiLU(z), z and D read where they live from these elements.
    bool gate = false;
    uint32_t z_first = 0;
    uint32_t d_first = 0;
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& dt;
    const Tensor& A;
    const Tensor& B;
    const Tensor& C;
    const Tensor& ids;
    const Tensor& state;   // the store's row fold (written in place) or a plain state (read only)
    const Tensor& z;       // the gate form's z and D (x again where there is no gate; never read)
    const Tensor& D;
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct SsmScanFusedProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        tt::tt_metal::CoreRangeSet all_cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const operation_attributes_t&,
        const tensor_args_t&,
        tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&,
        const operation_attributes_t&,
        const tensor_args_t&,
        tensor_return_value_t&);
};

} // namespace program

struct SsmScanFusedDeviceOperation {
    using operation_attributes_t = ssm_scan_fused_device::operation_attributes_t;
    using tensor_args_t = ssm_scan_fused_device::tensor_args_t;
    using spec_return_value_t = ssm_scan_fused_device::spec_return_value_t;
    using tensor_return_value_t = ssm_scan_fused_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::SsmScanFusedProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    // Not the addresses or store_row: runtime arguments (override_runtime_arguments).
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace ssm_scan_fused_device

ttnn::Tensor ssm_scan_fused(
    const ssm_scan_fused_device::operation_attributes_t& attributes,
    const ssm_scan_fused_device::tensor_args_t& tensors);

} // namespace ttggml
