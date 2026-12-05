// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <optional>
#include <cstdint>
#include <variant>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

#include "compute-policy.hpp"

// The one-token GATED_DELTA_NET step of one sequence and its q / k head normalization as one program (decided by
// ggml_metalium_plan_gdn_step_fused). Per value head h, key head h mod H_k (ggml's broadcast):
// qn = q / max(sqrt(|q|^2 + root_q), eps_q), kn likewise; S = S exp(g), delta = (v - S kn) beta, S += delta kn^T,
// o = (S qn) / sqrt(head_width), with the state FLOAT32 on the SFPU. The state is the one-row store's row fold
// [1, rows, head_width^2 x value_heads / 32, 32], updated in place in row store_row; the output o is
// [1, 1, value_heads, head_width] FLOAT32, head h in row h. Operands are read where they live (a device tensor plus
// the first element in flat order; q, k and v may be views of one tensor). The addresses and store_row are runtime
// arguments, so a trace replays the program over a store at a fixed address.
namespace ttggml {
using namespace ttnn;

namespace gdn_step_fused_device {

// The operands in reader order; q, k and v may name one tensor.
enum operand_index : uint32_t { operand_q, operand_k, operand_v, operand_g, operand_beta, operand_count };

struct operation_attributes_t {
    uint32_t head_width;
    uint32_t value_heads;
    uint32_t key_heads;
    std::array<uint32_t, operand_count> first;   // each operand's first element in its tensor's flat order
    float q_eps;                                 // the q and k normalizations' clamp epsilons (max(norm, eps))
    float k_eps;
    float q_root_eps;                            // and the epsilons inside their roots (sqrt(|x|^2 + eps))
    float k_root_eps;
    uint32_t store_row;                          // a runtime argument
    tt::tt_metal::MemoryConfig output_mem_config;
    bool kda = false;                            // g per key column [head_width, value_heads]: S = S diag(exp(g)) (GDN_KDA)
};

struct tensor_args_t {
    const Tensor& q;
    const Tensor& k;
    const Tensor& v;
    const Tensor& g;
    const Tensor& beta;
    const Tensor& state;   // the store's row fold, written in place
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct GdnStepFusedProgramFactory {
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

struct GdnStepFusedDeviceOperation {
    using operation_attributes_t = gdn_step_fused_device::operation_attributes_t;
    using tensor_args_t = gdn_step_fused_device::tensor_args_t;
    using spec_return_value_t = gdn_step_fused_device::spec_return_value_t;
    using tensor_return_value_t = gdn_step_fused_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::GdnStepFusedProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    // Not the addresses or store_row: runtime arguments (override_runtime_arguments).
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace gdn_step_fused_device

// The layer form: the one-token GDN layer between its projections as one program (ggml_metalium_plan_gdn_layer_fused).
// Per channel c of the C = 2 S H_k + S H_v channels x: conv over the conv store's window with x as the last tap,
// mix_c = silu(sum_t window_t,c kernel_t,c); the window is shifted by x in place in row conv_row of the conv store's row
// fold [1, rows, 3 C / 32, 32] FLOAT32; q, k and v are head views of mix. Per value head h: g = softplus(alpha_h +
// dt_bias_h) A_h, beta = sigmoid(b_h), the fused step above, then y = o / sqrt(mean(o^2) + eps) * w * gate(z_h) with
// gate SiLU or sigmoid (output_gate); result [1, 1, value_heads, head_width] FLOAT32. Operands are read where they
// live (TILE, BFLOAT16 or FLOAT32): x, z and w in runs of 32 from a multiple of 32 in one tile row, the kernel
// [C, taps] whole. The cores of a value head exchange their sums of o^2; each key head's q / k window is written back
// by the core of unit 0 of value head kh once every core reading it has.
namespace gdn_layer_fused_device {

enum operand_index : uint32_t {
    operand_x, operand_kernel, operand_alpha, operand_b, operand_dt_bias, operand_a, operand_z, operand_w, operand_count
};

enum class output_gate : uint32_t { silu, sigmoid };

struct operation_attributes_t {
    uint32_t head_width;
    uint32_t value_heads;
    uint32_t key_heads;
    std::array<uint32_t, operand_count> first;   // each operand's first element in its tensor's flat order
    float q_eps;                                 // the q and k normalizations' epsilons (as the step's) and the
    float k_eps;                                 // RMS_NORM epsilon
    float q_root_eps;
    float k_root_eps;
    float norm_eps;
    output_gate gate;
    uint32_t conv_row;                           // runtime arguments
    uint32_t state_row;
    tt::tt_metal::MemoryConfig output_mem_config;
    // The token loop (tokens > 1, compute-policy.hpp GGML_METALIUM_GDN_LAYER_LOOP_TOKENS): token t reads x, z, alpha and b
    // a token's stride past token 0's first element; its state goes to row state_rows[t] of state_out where that is not
    // `none`, and the window after token window_tokens[i] to row window_rows[i] of window_out. Rows are runtime arguments.
    uint32_t tokens = 1;
    uint32_t x_stride = 0;
    uint32_t z_stride = 0;
    uint32_t gate_stride = 0;
    uint32_t windows = 0;
    std::array<uint32_t, GGML_METALIUM_GDN_LAYER_LOOP_TOKENS> state_rows{};
    std::array<uint32_t, GGML_METALIUM_GDN_LAYER_LOOP_TOKENS> window_tokens{};
    std::array<uint32_t, GGML_METALIUM_GDN_LAYER_LOOP_TOKENS> window_rows{};
    // One token with rows_out: the new window goes to row conv_out_row of window_out and the new state to row
    // state_out_row of state_out (runtime arguments); conv_store and state are read only.
    bool rows_out = false;
    uint32_t conv_out_row = 0;
    uint32_t state_out_row = 0;
    // One token with dest_chain: the compute keeps each unit's chain in DEST between packs (GDN_DEST_CHAIN).
    bool dest_chain = false;
    // One token with reader_rows: the reader builds its tap and kernel tiles by face rows (GDN_READER_ROWS).
    bool reader_rows = false;
    // One token with fast_feed: the reader reads the heads first, the units and the state behind the head tiles, and the
    // new windows after the feed (GDN_FAST_FEED); the same values.
    bool fast_feed = false;
    // One token with lean_sfpu: the compute runs its row / column tiles' elementwise SFPU ops over the elements that
    // carry values (GDN_LEAN_SFPU); the same values.
    bool lean_sfpu = false;
    // One token with conv_taps (with fast_feed and reader_rows): the q / k kernel taps come from the conv taps copy
    // (tensor_args_t::conv_taps), read straight into the head tiles (GDN_CONV_TAPS); the same values.
    bool conv_taps = false;
    // One token with unit_fused (the DEST chain, lean SFPU): one-token fused GDN layer: the unit chain as fused SFPU passes over rep tiles in half-sync sections
    bool unit_fused = false;
    // One token with lean_norm (the DEST chain, lean SFPU): one-token fused GDN layer: q / k L2 norms over the rows that carry them
    bool lean_norm = false;
    // One token with qk_relay (the DEST chain, lean SFPU): one-token fused GDN layer: q / k tap tiles built once a key head and relayed to its other cores
    bool qk_relay = false;
    // One token with lean_tail (the DEST chain, lean SFPU): one-token fused GDN layer: output gate inputs ahead of the sums exchange, lean scale
    bool lean_tail = false;
};

constexpr uint32_t none = 0xffffffff;   // ggml_metalium_gdn_layer_loop_none

struct tensor_args_t {
    const Tensor& x;
    const Tensor& kernel;
    const Tensor& alpha;
    const Tensor& b;
    const Tensor& dt_bias;
    const Tensor& a;
    const Tensor& z;
    const Tensor& w;
    const Tensor& conv_store;   // row folds, written in place
    const Tensor& state;
    const Tensor& window_out;   // the row folds the loop or rows_out writes; else the stores above
    const Tensor& state_out;
    // The q / k conv taps copy [1, 1, H_k 2 S / 32, 128] FLOAT32 ROW_MAJOR: page key_head 2 S / 32 + i holds q / k block i
    // (q blocks first) as tile rows 0 .. 3 of face 0, then of face 1 (tap t, channel 16 h + c at 64 h + 16 t + c).
    std::optional<Tensor> conv_taps = std::nullopt;
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct GdnLayerFusedProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        tt::tt_metal::KernelHandle compute;
        tt::tt_metal::CoreRangeSet all_cores;
        uint32_t reader_rows;   // where the loop's runtime rows start in the reader's and the writer's arguments
        uint32_t writer_rows;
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

struct GdnLayerFusedDeviceOperation {
    using operation_attributes_t = gdn_layer_fused_device::operation_attributes_t;
    using tensor_args_t = gdn_layer_fused_device::tensor_args_t;
    using spec_return_value_t = gdn_layer_fused_device::spec_return_value_t;
    using tensor_return_value_t = gdn_layer_fused_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::GdnLayerFusedProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    // Not the addresses or rows: runtime arguments (override_runtime_arguments).
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace gdn_layer_fused_device

ttnn::Tensor gdn_step_fused(
    const gdn_step_fused_device::operation_attributes_t& attributes,
    const gdn_step_fused_device::tensor_args_t& tensors);

ttnn::Tensor gdn_layer_fused(
    const gdn_layer_fused_device::operation_attributes_t& attributes,
    const gdn_layer_fused_device::tensor_args_t& tensors);

// The kernel config buffer the layer program takes on one core of `mesh`, as tt-metal lays it out at enqueue: each
// kernel's largest runtime arguments, the semaphores, the local circular buffer configs and the kernel binaries, each
// L1 aligned.
uint64_t gdn_layer_fused_config_bytes(
    tt::tt_metal::distributed::MeshDevice& mesh, uint32_t head_width, uint32_t value_heads, uint32_t key_heads,
    gdn_layer_fused_device::output_gate gate);

} // namespace ttggml
