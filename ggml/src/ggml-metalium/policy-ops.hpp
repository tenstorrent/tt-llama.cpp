// SPDX-License-Identifier: MIT

#pragma once

#include "policy-recurrent.hpp"

inline bool ggml_metalium_admits_concat(const ggml_metalium_admission & admission, bool ssm_conv_on_device, const ggml_tensor * tensor)
{
    if (ggml_metalium_admits_tiled_concat(false, tensor)) {
        return true;
    }
    if (!ggml_metalium_admits_tiled_concat(true, tensor)) {
        return false;
    }
    return ssm_conv_on_device || ggml_metalium_arch_admits(admission, ggml_metalium_arch_path::concat_untilize_fallback);
}

// F8_E4M3 is held at the BFLOAT8_B store, which does not hold e4m3 values exactly. The device reads it only as the
// weight of a matmul (MUL_MAT and MUL_MAT_ID src[0]) and through a view; no op that writes data produces it.
inline bool ggml_metalium_admits_f8_use(const ggml_tensor * op)
{
    if (ggml_op_is_empty(op->op)) {
        return true;
    }
    if (op->type == GGML_TYPE_F8_E4M3) {
        return false;
    }
    for (int index = 0; index < GGML_MAX_SRC; ++index) {
        if (op->src[index] != nullptr && op->src[index]->type == GGML_TYPE_F8_E4M3 &&
            (index != 0 || (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID))) {
            return false;
        }
    }
    return true;
}

// A block-float tensor is a weight: the device reads it as the weight of a matmul (MUL_MAT and MUL_MAT_ID src[0]) or as
// the table of a row gather (GET_ROWS src[0]); in any other role it runs where the block_float_operand path admits it.
inline bool ggml_metalium_admits_block_float_use(
    ggml_op consumer_op,
    int source_index,
    ggml_type source_type,
    const ggml_metalium_admission & admission)
{
    if (!ggml_metalium_block_float_type(source_type) ||
        (source_index == 0 &&
         (consumer_op == GGML_OP_MUL_MAT || consumer_op == GGML_OP_MUL_MAT_ID || consumer_op == GGML_OP_GET_ROWS))) {
        return true;
    }
    return ggml_metalium_arch_admits(admission, ggml_metalium_arch_path::block_float_operand);
}

// F16 and BF16 are not in the Blackhole type table. A 16-bit float leaf (op NONE, not a view) is admitted as a matmul
// weight, a row gather table (stored BFLOAT16) and the leaf the scheduler asks about when placing the weight.
inline bool ggml_metalium_blackhole_admits_float_weight_leaf(const ggml_tensor * tensor)
{
    return tensor != nullptr &&
        (tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_BF16) &&
        tensor->op == GGML_OP_NONE && tensor->view_src == nullptr;
}

inline bool ggml_metalium_blackhole_admits_float_weight(
    ggml_op consumer_op,
    int source_index,
    const ggml_tensor * source)
{
    return source_index == 0 &&
        (consumer_op == GGML_OP_MUL_MAT || consumer_op == GGML_OP_MUL_MAT_ID || consumer_op == GGML_OP_GET_ROWS) &&
        ggml_metalium_blackhole_admits_float_weight_leaf(source);
}

inline bool ggml_metalium_admits_float_weight_leaf(const ggml_metalium_admission & admission, const ggml_tensor * tensor)
{
    return ggml_metalium_blackhole_admits_float_weight_leaf(tensor) &&
        ggml_metalium_arch_admits(admission, ggml_metalium_arch_path::float_weight_leaf);
}

inline const ggml_tensor * ggml_metalium_matmul_weight_leaf(const ggml_tensor * weight)
{
    if (weight == nullptr || weight->op != GGML_OP_NONE) {
        return nullptr;
    }
    const ggml_tensor * leaf = weight->view_src;
    if (leaf == nullptr) {
        return weight;
    }
    const bool bound = weight->view_offs == 0 && weight->extra != nullptr && weight->extra == leaf->extra;
    return bound && leaf->op == GGML_OP_NONE ? leaf : nullptr;
}

// Which matmul weights run under the FP32 accumulation contract: every block-float weight store, and every weight leaf
// of the BFLOAT16 storage class (F32, F16, BF16) where float_weight_fp32_accumulation admits it. Non-leaf float tensors
// and the attention products over the KV cache keep the ordinary path.
inline bool ggml_metalium_matmul_weight_fp32_accumulated(
    const ggml_metalium_admission & admission,
    bool is_block_float_store,
    const ggml_tensor * weight)
{
    return is_block_float_store ||
        (ggml_metalium_matmul_weight_leaf(weight) != nullptr &&
         ggml_metalium_storage_class_of(weight->type) == ggml_metalium_storage_class::bfloat16 &&
         ggml_metalium_arch_admits(admission, ggml_metalium_arch_path::float_weight_fp32_accumulation));
}

// MUL_MAT_ID (result[:, i, t] = as[:, :, ids[i, t]]^T b[:, i % n_b, t], the routed expert projections of a MoE layer)
// runs through ttnn::sparse_matmul in indexed mode: input B is the whole expert stack, `indices` the selected expert
// ids as one ROW_MAJOR UINT16 stick, one compact slot is written per id. Input A is broadcast over the selected experts
// (b [K, 1, T]: gate/up) or compact with one slot per expert (b [K, k, T]: down, is_input_a_sparse). The op reads B as
// [E, K, N] with no transpose flag, so the ggml [K, N, E] upload is transposed on the node's first eager pass. At T > 1
// every activation row goes through every expert and the slots are picked by a 0/1 matmul
// (ggml_metalium_mul_mat_id_tokens_geometry).
//
// Contract: F32 result, F32, F16 or BF16 b, I32 ids [k, T], an expert weight leaf or a view of a 16-bit float leaf, k
// <= E <= 65536 (UINT16 ids); each expert is held at whole zero-padded tiles of K and N. A tt-metal without the
// `indices` operand refuses whatever the switch says. A one-tile-wide expert (N <= 32) runs its K folded into N where
// mul_mat_id_k_fold admits it (an FP32 slab of partial blocks summed by a 0/1 matmul), else is held two tiles wide.
constexpr int64_t GGML_METALIUM_EXPERT_COUNT_MAX = 65536;

inline uint32_t ggml_metalium_sparse_matmul_k_fold(int64_t k, int64_t n);

struct ggml_metalium_expert_stack_geometry {
    int64_t k;      // K held: ggml's, zero-padded to whole tiles
    int64_t n;      // N held: ggml's, zero-padded to whole tiles, two tiles at least unless folded
    uint32_t fold;  // the K fold, 1 for none: the stack holds [K / fold, N fold]
    bool plain(int64_t ne0, int64_t ne1) const { return k == ne0 && n == ne1; }
};
inline ggml_metalium_expert_stack_geometry ggml_metalium_expert_stack_geometry_for(int64_t k, int64_t n, bool fold_on_device);

inline bool ggml_metalium_admits_expert_weight_type(ggml_type type)
{
    const ggml_metalium_storage_class storage = ggml_metalium_storage_class_of(type);
    return storage == ggml_metalium_storage_class::bfloat16 || storage == ggml_metalium_storage_class::block_float;
}

inline bool ggml_metalium_blackhole_admits_expert_weight_leaf(bool mul_mat_id_on_device, const ggml_tensor * tensor)
{
    return mul_mat_id_on_device && tensor != nullptr && tensor->type == GGML_TYPE_MXFP4 &&
        tensor->op == GGML_OP_NONE && tensor->view_src == nullptr;
}

inline bool ggml_metalium_admits_expert_weight_leaf(const ggml_metalium_admission & admission, bool mul_mat_id_on_device, const ggml_tensor * tensor)
{
    if (!ggml_metalium_blackhole_admits_expert_weight_leaf(mul_mat_id_on_device, tensor)) {
        return false;
    }
    admission.mark_taken(ggml_metalium_arch_path::mul_mat_id_sparse);
    return true;
}

using ggml_metalium_mul_mat_id_switch = ggml_metalium_arch_switch;

constexpr const char * GGML_METALIUM_MUL_MAT_ID_BUILD_REFUSAL =
    "MUL_MAT_ID keeps the CPU: this build's tt-metal has no indexed ttnn::sparse_matmul "
    "(this tt-metal's sparse_matmul has no `indices` operand)";

inline const char * ggml_metalium_mul_mat_id_refusal(
    ggml_metalium_mul_mat_id_switch switch_setting,
    const ggml_metalium_admission & admission,
    bool build_has_indexed_sparse_matmul)
{
    if (switch_setting == ggml_metalium_mul_mat_id_switch::off) {
        return "MUL_MAT_ID is switched off (GGML_METALIUM_MUL_MAT_ID=0)";
    }
    if (!build_has_indexed_sparse_matmul) {
        return GGML_METALIUM_MUL_MAT_ID_BUILD_REFUSAL;
    }
    return ggml_metalium_arch_switch_on(switch_setting, ggml_metalium_arch_path::mul_mat_id_sparse, admission)
        ? nullptr : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::mul_mat_id_sparse);
}

inline const char * ggml_metalium_mul_mat_id_fold_refusal(
    ggml_metalium_mul_mat_id_switch switch_setting,
    const ggml_metalium_admission & admission)
{
    if (switch_setting == ggml_metalium_mul_mat_id_switch::off) {
        return "MUL_MAT_ID is switched off (GGML_METALIUM_MUL_MAT_ID=0)";
    }
    return ggml_metalium_arch_switch_on(switch_setting, ggml_metalium_arch_path::mul_mat_id_k_fold, admission)
        ? nullptr : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::mul_mat_id_k_fold);
}

inline bool ggml_metalium_admits_expert_stack(const ggml_tensor * as)
{
    const bool leaf = ggml_metalium_matmul_weight_leaf(as) != nullptr;
    const bool view = as->op == GGML_OP_VIEW && as->view_src != nullptr && as->view_src->op == GGML_OP_NONE &&
        as->view_src->view_src == nullptr && as->view_src->type == as->type &&
        ggml_metalium_storage_class_of(as->type) == ggml_metalium_storage_class::bfloat16;
    return (leaf || view) && ggml_metalium_admits_expert_weight_type(as->type) && as->ne[2] >= 1 &&
        as->ne[2] <= GGML_METALIUM_EXPERT_COUNT_MAX && as->ne[3] == 1;
}

// GGML_METALIUM_MUL_MAT_ID_GROUPS, a tri-state switch over the expert-groups form of a multi-token MUL_MAT_ID: unset
// takes the mul_mat_id_expert_groups verdict, 0 keeps the batched and rows forms. Why the form is not offered; does not
// mark.
inline const char * ggml_metalium_mul_mat_id_groups_refusal(ggml_metalium_arch_switch switch_setting,
                                                            const ggml_metalium_admission & admission)
{
    if (switch_setting == ggml_metalium_arch_switch::off) {
        return "the expert-groups form is switched off (GGML_METALIUM_MUL_MAT_ID_GROUPS=0)";
    }
    return ggml_metalium_arch_switch_on(switch_setting, ggml_metalium_arch_path::mul_mat_id_expert_groups, admission)
        ? nullptr : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::mul_mat_id_expert_groups);
}

// GGML_METALIUM_MUL_MAT_ID_GROUPS_INVERSE, a tri-state switch: unset takes the mul_mat_id_groups_inverse verdict, 1
// reads each row's pair from the map the plan writes once a pass, 0 scans the pair rows per call. Why the map is not
// used; does not mark.
inline const char * ggml_metalium_mul_mat_id_groups_inverse_refusal(ggml_metalium_arch_switch switch_setting,
                                                                    const ggml_metalium_admission & admission)
{
    if (switch_setting == ggml_metalium_arch_switch::off) {
        return "the group rows' map of pairs is switched off (GGML_METALIUM_MUL_MAT_ID_GROUPS_INVERSE=0)";
    }
    return ggml_metalium_arch_switch_on(switch_setting, ggml_metalium_arch_path::mul_mat_id_groups_inverse, admission)
        ? nullptr : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::mul_mat_id_groups_inverse);
}

inline const char * ggml_metalium_mul_mat_id_shape_refusal(const ggml_tensor * tensor)
{
    const ggml_tensor * as = tensor->src[0];
    const ggml_tensor * b = tensor->src[1];
    const ggml_tensor * ids = tensor->src[2];
    if (tensor->type != GGML_TYPE_F32) {
        return "its result is not F32";
    }
    if (b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_F16 && b->type != GGML_TYPE_BF16) {
        return "b is not F32, F16 or BF16";
    }
    if (ids->type != GGML_TYPE_I32) {
        return "its ids are not I32";
    }
    if (!ggml_metalium_admits_expert_weight_type(as->type)) {
        return "the expert weight type has no device storage";
    }
    if (as->ne[2] > GGML_METALIUM_EXPERT_COUNT_MAX) {
        return "it has more than 65536 experts (the indexed sparse_matmul takes UINT16 ids)";
    }
    if (!ggml_metalium_admits_expert_stack(as)) {
        return as->op == GGML_OP_VIEW ? "its expert stack is a view of a block-float leaf or of a computed tensor"
                                      : "its expert stack is a computed tensor, not a weight leaf";
    }
    const int64_t k = ids->ne[0], tokens = ids->ne[1];
    if (b->ne[1] != 1 && b->ne[1] != k) {
        return "b holds a number of rows a token other than 1 or one per id";
    }
    const bool shapes = k >= 1 && k <= as->ne[2] && tokens >= 1 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
        b->ne[0] == as->ne[0] && b->ne[2] == tokens && b->ne[3] == 1 &&
        tensor->ne[0] == as->ne[1] && tensor->ne[1] == k && tensor->ne[2] == tokens && tensor->ne[3] == 1;
    return shapes ? nullptr : "its shapes are not those ggml_mul_mat_id makes";
}

inline bool ggml_metalium_admits_mul_mat_id(bool on_device, bool fold_on_device, const ggml_metalium_admission & admission,
                                            const ggml_tensor * tensor)
{
    if (!on_device || tensor == nullptr || tensor->op != GGML_OP_MUL_MAT_ID || tensor->src[0] == nullptr ||
        tensor->src[1] == nullptr || tensor->src[2] == nullptr || ggml_metalium_mul_mat_id_shape_refusal(tensor) != nullptr) {
        return false;
    }
    const ggml_tensor * as = tensor->src[0];
    if (ggml_metalium_expert_stack_geometry_for(as->ne[0], as->ne[1], fold_on_device).fold > 1) {
        admission.mark_taken(ggml_metalium_arch_path::mul_mat_id_k_fold);
    }
    admission.mark_taken(ggml_metalium_arch_path::mul_mat_id_sparse);
    return true;
}

// Whether a weight leaf uploads as the expert stack MUL_MAT_ID reads ([.., E, K, N]) instead of in ggml's order: a
// block-float stack of more than one matrix that MUL_MAT_ID admits and holds at ggml's extent, rounded once on the host
// along groups of 16. A padded stack is built on the device from the upload.
inline bool ggml_metalium_uploads_expert_stack(const ggml_tensor * t, bool weights_buffer, bool on_device, bool fold_on_device)
{
    return weights_buffer && on_device && ggml_metalium_block_float_type(t->type) && t->ne[2] > 1 &&
        ggml_metalium_admits_expert_stack(t) && t->view_src == nullptr &&
        ggml_metalium_expert_stack_geometry_for(t->ne[0], t->ne[1], fold_on_device).plain(t->ne[0], t->ne[1]);
}

inline bool ggml_metalium_is_expert_stack(const ggml_tensor * tensor)
{
    const ggml_tensor * storage = tensor->view_src != nullptr ? tensor->view_src : tensor;
    return ggml_metalium_block_float_type(storage->type) && storage->ne[2] > 1 && ggml_metalium_admits_expert_stack(storage);
}

inline bool ggml_metalium_holds_expert_stacks(ggml_tensor * const * tensors, int n_tensors)
{
    for (int i = 0; i < n_tensors; ++i) {
        if (tensors[i]->view_src == nullptr && ggml_metalium_is_expert_stack(tensors[i])) {
            return true;
        }
    }
    return false;
}

// The device holds a leaf through its upload, a store kept in place of it (expert stack, DRAM-sharded or split-K store)
// or its GGUF records. A part write to such a leaf never overlays a zero copy, which would drop every byte outside the
// part.
inline bool ggml_metalium_device_holds_leaf(bool uploaded, bool alternate_store, bool gguf_store) {
    return uploaded || alternate_store || gguf_store;
}

inline bool ggml_metalium_norm_weight_admits_site(
    bool is_rms,
    bool marked_swiglu_f32,
    bool have_ttprm)
{
    return !marked_swiglu_f32 && (is_rms || !have_ttprm);
}

// ttnn's norm program sums every circular buffer against 95% of the core's L1 before it picks the single-pass kernel; a
// wider row runs its blocked kernel (buffers capped at 28 or 56 tiles). Five buffers hold the row (x, x - mean, (x -
// mean)^2, gamma, beta) in round_up(Wt, block) tiles; the rest are 4 * block + 12 intermediate tiles, 2 * block output
// tiles and four BF16 tiles. The FP32 destination set for every RMS norm halves the block (4) and doubles the
// intermediate tile (4096 B); gamma and beta take the row's dtype (BF16 unless a fused residual add hands the norm its
// FP32 sum).
inline bool ggml_metalium_norm_row_fits_single_pass(
    int64_t width,
    uint64_t l1_size_per_core,
    bool fp32_dest,
    bool f32_row)
{
    const int64_t block = fp32_dest ? 4 : 8;
    const int64_t im_tile = fp32_dest ? 4096 : 2048;
    const int64_t row_tile = f32_row ? 4096 : 2048;
    const int64_t row_tiles = ((width + 31) / 32 + block - 1) / block * block;
    const uint64_t bytes = row_tiles * (row_tile + 2 * im_tile + 2 * 2048) +
        2 * block * row_tile + (4 * block + 12) * im_tile + 4 * 2048;
    return bytes < l1_size_per_core * 95 / 100;
}

inline bool ggml_metalium_requires_automatic_activation_release(
    ggml_op op,
    int64_t width,
    uint64_t l1_size_per_core)
{
    return op == GGML_OP_RMS_NORM && width > 0 &&
        !ggml_metalium_norm_row_fits_single_pass(width, l1_size_per_core, true, true);
}

// It also runs for a step whose results do not fit the device's DRAM when each stays allocated to the step's end: the
// bytes the step keeps plus what must stay free beside them (`beside`) against the DRAM free when the step's first
// split computes. Decided once per step.
inline bool ggml_metalium_keep_all_exceeds_dram(uint64_t kept_bytes, uint64_t beside, uint64_t free_dram)
{
    return kept_bytes > free_dram || beside > free_dram - kept_bytes;
}

// GGML_METALIUM_NORM_SHARDED (read once): ttnn's interleaved norm runs a decode row (one tile row) on one core; the
// rms_norm_sharded path gives it to ttnn's width-sharded layernorm. Not bitwise: over C cores it applies 1 / K as
// bf16(C / K) * bf16(1 / C). Unset follows the dense decode set's verdicts on the whole grid, an on spelling runs it
// whatever they say, an integer N >= 2 caps the cores, an off spelling turns it off.
struct ggml_metalium_norm_sharded_setting {
    ggml_metalium_arch_switch mode = ggml_metalium_arch_switch::arch_default;
    uint32_t max_cores = std::numeric_limits<uint32_t>::max();   // the core cap where it runs
};

// GGML_METALIUM_NORM_SHARDED's values: an on or off spelling, or a core count of 2 or more (on, capped).
inline std::optional<ggml_metalium_norm_sharded_setting> ggml_metalium_parse_norm_sharded(std::string_view value)
{
    constexpr uint32_t grid = std::numeric_limits<uint32_t>::max();
    if (const std::optional<bool> on = ggml_metalium_parse_flag(value)) {
        return *on ? ggml_metalium_norm_sharded_setting{ggml_metalium_arch_switch::on, grid}
                   : ggml_metalium_norm_sharded_setting{ggml_metalium_arch_switch::off, 0};
    }
    if (const std::optional<int64_t> cores = ggml_metalium_parse_int(value, 2, grid)) {
        return ggml_metalium_norm_sharded_setting{ggml_metalium_arch_switch::on, static_cast<uint32_t>(*cores)};
    }
    return std::nullopt;
}

inline bool ggml_metalium_rms_norm_sharded_admitted(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_dense_decode_switch_admits(switch_setting, ggml_metalium_arch_path::rms_norm_sharded, admission,
        "the width-sharded RMS norm is switched off (GGML_METALIUM_NORM_SHARDED=0)", reason);
}

struct ggml_metalium_norm_shard_plan {
    uint32_t cores;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t block_w;
    uint32_t subblock_w;
};

// The plan for a norm over m_tiles tile rows (the whole padded height, held by every core) of k_tiles tiles; nullopt
// keeps the interleaved program. Rules from the sharded program:
// - one tile row (the sharded program computes wrong rows for more than one on a non-rectangular grid) of whole tiles
//   (no column mask for a partial last tile);
// - block_w divides k_tiles, with at least one destination subblock (4 tiles at the FP32 destination, 8 at BF16);
// - at least two cores and no more than block_w (one core gathers a partial tile from every core), within the grid and
//   the switch's cap;
// - one gather stage: a box of several rows takes the two-stage reduce, so the box narrows until its last row is
//   partial;
// - the shards and circular buffers fit the L1 budget above the live L1 buffers. The most cores win.
inline std::optional<ggml_metalium_norm_shard_plan> ggml_metalium_norm_shard_plan_for(
    uint32_t m_tiles,
    uint32_t k_tiles,
    bool partial_last_tile,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t max_cores,
    uint32_t in_tile_bytes,
    uint32_t out_tile_bytes,
    uint32_t gamma_tile_bytes,
    uint32_t beta_tile_bytes,
    bool fp32_dest,
    uint32_t l1_budget_bytes)
{
    if (m_tiles != 1 || partial_last_tile || k_tiles < 2 || grid_x == 0 || grid_y == 0) {
        return std::nullopt;
    }
    const uint32_t subblock_max = fp32_dest ? 4 : 8;
    const uint64_t im_tile = fp32_dest ? 4096 : 2048;
    const uint64_t bf16_tile = 2048;
    const uint64_t core_cap = std::min<uint64_t>(static_cast<uint64_t>(grid_x) * grid_y, max_cores);
    for (uint32_t block_w = subblock_max; block_w <= k_tiles / 2; ++block_w) {
        if (k_tiles % block_w != 0) {
            continue;
        }
        const uint32_t cores = k_tiles / block_w;
        if (cores > core_cap || cores > block_w) {
            continue;
        }
        uint32_t width = std::min(cores, grid_x);
        while (width > 1 && cores > width && cores % width == 0) {
            --width;
        }
        const uint32_t rows = (cores + width - 1) / width;
        if (rows > grid_y) {
            continue;
        }
        const uint64_t shard_tiles = static_cast<uint64_t>(block_w) * m_tiles;
        const uint64_t bytes = shard_tiles * (in_tile_bytes + out_tile_bytes + 2 * im_tile) +
            (3 * static_cast<uint64_t>(m_tiles) + cores + (m_tiles + cores - 1) / cores + 1) * im_tile + 2 * bf16_tile +
            static_cast<uint64_t>(block_w) * (gamma_tile_bytes + beta_tile_bytes);
        if (bytes >= l1_budget_bytes) {
            continue;
        }
        uint32_t subblock_w = subblock_max;
        while (block_w % subblock_w != 0) {
            --subblock_w;
        }
        return ggml_metalium_norm_shard_plan{cores, width, rows, block_w, subblock_w};
    }
    return std::nullopt;
}

// The nodes the activation-release schedule and the split reorder count as readers of their sources: every node the
// node loop computes. Lazy aliases (VIEW, RESHAPE, TRANSPOSE, PERMUTE) and zero-element nodes compute nothing. An
// in-place result aliases its destination (view_src) but reads its sources, so a view_src reader test would miss it.
inline bool ggml_metalium_node_computes(const ggml_tensor * node)
{
    return node != nullptr && node->op != GGML_OP_NONE && node->op != GGML_OP_VIEW && node->op != GGML_OP_RESHAPE &&
        node->op != GGML_OP_TRANSPOSE && node->op != GGML_OP_PERMUTE && ggml_nelements(node) != 0;
}

// A node whose result holds no element (a layer past inp_out_ids at a step with no output rows) computes nothing; the
// device admits it ahead of the per-op rules, since refused it would run on the CPU over operands read back.
inline bool ggml_metalium_admits_empty_result(const ggml_tensor * op)
{
    return op != nullptr && ggml_is_empty(op);
}

inline const ggml_tensor * ggml_metalium_read_storage(const ggml_tensor * tensor)
{
    while (tensor != nullptr && (tensor->view_src != nullptr || tensor->op == GGML_OP_VIEW ||
           tensor->op == GGML_OP_RESHAPE || tensor->op == GGML_OP_TRANSPOSE || tensor->op == GGML_OP_PERMUTE)) {
        tensor = tensor->view_src != nullptr ? tensor->view_src : tensor->src[0];
    }
    return tensor;
}

inline std::unordered_map<const ggml_tensor *, const ggml_tensor *> ggml_metalium_release_last_readers(
    const ggml_cgraph * graph,
    const std::function<bool(const ggml_tensor *)> & inert,
    const std::function<const std::vector<const ggml_tensor *> *(const ggml_tensor *)> & root_reads = {})
{
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> last;
    std::function<void(const ggml_tensor *, const ggml_tensor *)> collect =
        [&](const ggml_tensor * tensor, const ggml_tensor * reader) {
            tensor = ggml_metalium_read_storage(tensor);
            if (tensor == nullptr) {
                return;
            }
            if (inert(tensor)) {
                // (ggml_cast's CPY lists itself as its src[1])
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (tensor->src[j] != tensor) {
                        collect(tensor->src[j], reader);
                    }
                }
                return;
            }
            last[tensor] = reader;
        };
    ggml_cgraph * nodes = const_cast<ggml_cgraph *>(graph);   // the graph API takes a mutable graph; nothing is written
    for (int i = 0; i < ggml_graph_n_nodes(nodes); i++) {
        const ggml_tensor * node = ggml_graph_node(nodes, i);
        if (!ggml_metalium_node_computes(node) || inert(node)) {
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            collect(node->src[j], node);
        }
        if (const std::vector<const ggml_tensor *> * reads = root_reads ? root_reads(node) : nullptr) {
            for (const ggml_tensor * read : *reads) {
                collect(read, node);
            }
        }
    }
    return last;
}

// The results of a split that a node outside it reads, directly or through an alias in the split, by the tensor that
// owns the bytes: a node with more readers in the whole graph (`uses`, by node index; negative when unknown) than
// source slots in the split. A zero-row output gather still counts as a reader.
inline std::unordered_set<const ggml_tensor *> ggml_metalium_split_results_read_outside(
    const ggml_cgraph * split,
    const std::function<int64_t(int)> & uses)
{
    ggml_cgraph * nodes = const_cast<ggml_cgraph *>(split);   // the graph API takes a mutable graph; nothing is written
    std::unordered_map<const ggml_tensor *, int64_t> inside;
    for (int i = 0; i < ggml_graph_n_nodes(nodes); i++) {
        const ggml_tensor * node = ggml_graph_node(nodes, i);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j] != nullptr) {
                inside[node->src[j]]++;
            }
        }
    }
    std::unordered_set<const ggml_tensor *> outside;
    for (int i = 0; i < ggml_graph_n_nodes(nodes); i++) {
        const ggml_tensor * node = ggml_graph_node(nodes, i);
        const auto local = inside.find(node);
        if (uses(i) > (local == inside.end() ? 0 : local->second)) {
            outside.insert(ggml_metalium_read_storage(node));
        }
    }
    return outside;
}

inline bool ggml_metalium_admits_norm_width(
    ggml_op op,
    int64_t width,
    bool have_ttprm)
{
    if (width <= 0) {
        return false;
    }
    switch (op) {
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return true;
        case GGML_OP_NORM:
            return !have_ttprm || width <= 4096;
        default:
            return false;
    }
}

// Admission of the standalone norm op, the single entry point of supports_op. GGML_OP_NORM refuses width 1: x - mean =
// 0, but the device path's width-1 shortcut stores sign(x) (the RMS and L2 identity). A GGML_METALIUM_HAVE_TTPRM build
// runs ttprm::layer_norm where layer_norm_ttprm admits it.
inline bool ggml_metalium_admits_norm_op(
    ggml_op op,
    int64_t width,
    const ggml_metalium_admission & admission,
    bool have_ttprm)
{
    if (op == GGML_OP_NORM &&
        (width == 1 ||
         (have_ttprm && !ggml_metalium_arch_admits(admission, ggml_metalium_arch_path::layer_norm_ttprm)))) {
        return false;
    }
    return ggml_metalium_admits_norm_width(op, width, have_ttprm);
}

// SWIGLU_OAI: min(g, limit) * sigmoid(alpha * min(g, limit)) * (clamp(u, -limit, limit) + 1). The device evaluates the
// gate factor as silu(alpha * x) / alpha inside one multiply, so alpha and 1/alpha must both be finite. limit must be
// finite and >= 0: the CPU reference clamps to [-limit, limit], which has no meaning with lo > hi.
inline bool ggml_metalium_admits_swiglu_oai_params(float alpha, float limit)
{
    return alpha != 0.0f && std::isfinite(alpha) && std::isfinite(1.0f / alpha) &&
        std::isfinite(limit) && limit >= 0.0f;
}

// Sink fold exponent clamp: exp(64) * 2^24 < 2^128 keeps the row sum finite in the F32 exponent range.
constexpr float ggml_metalium_soft_max_sink_logit_bound = 64.0f;

// The mask is added with a broadcast ttnn::add: same rows as the scores, and a head or batch extent of 1 or equal. ggml
// also permits more mask rows than scores and any divisor of the head/batch extent; those stay on the CPU.
// Sinks: one F32 vector of scores->ne[2] logits, folded after the device softmax on every architecture.
inline bool ggml_metalium_admits_soft_max(const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_SOFT_MAX) {
        return false;
    }
    const ggml_tensor * scores = tensor->src[0];
    const ggml_tensor * mask = tensor->src[1];
    const ggml_tensor * sinks = tensor->src[2];
    if (sinks != nullptr &&
        !(sinks->type == GGML_TYPE_F32 && ggml_is_vector(sinks) && sinks->ne[0] == scores->ne[2])) {
        return false;
    }
    return mask == nullptr ||
        (mask->ne[0] == scores->ne[0] && mask->ne[1] == scores->ne[1] &&
         (mask->ne[2] == 1 || mask->ne[2] == scores->ne[2]) &&
         (mask->ne[3] == 1 || mask->ne[3] == scores->ne[3]));
}

inline const char * ggml_metalium_soft_max_fp32_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::soft_max_fp32, admission,
        "SOFT_MAX in FP32 is switched off (GGML_METALIUM_SOFT_MAX_FP32=0)", &reason) ? nullptr : reason;
}

constexpr int64_t ggml_metalium_node_dram_share = 8;

inline uint64_t ggml_metalium_soft_max_fp32_working_set_bytes(const ggml_tensor * scores)
{
    const uint64_t tiles = (uint64_t) ((scores->ne[0] + 31) / 32) * (uint64_t) ((scores->ne[1] + 31) / 32) *
        (uint64_t) scores->ne[2] * (uint64_t) scores->ne[3];
    return 3 * tiles * 32 * 32 * sizeof(float);
}

// A SOFT_MAX whose rows are read as probability distributions: no mask and rows of at least 4096 (a vocabulary row of
// the backend samplers). ttnn::softmax leaves such a row's sum off 1, which moves their cumulative-sum thresholds, so
// the FP32 path is used.
constexpr int64_t ggml_metalium_soft_max_distribution_min_width = 4096;
inline bool ggml_metalium_soft_max_distribution_rows(const ggml_tensor * node)
{
    return node->src[1] == nullptr && node->src[0]->ne[0] >= ggml_metalium_soft_max_distribution_min_width;
}

inline bool ggml_metalium_soft_max_fp32_fits(const ggml_tensor * tensor, uint64_t dram_bytes)
{
    return ggml_metalium_soft_max_fp32_working_set_bytes(tensor->src[0]) <= dram_bytes / (uint64_t) ggml_metalium_node_dram_share;
}

constexpr int64_t ggml_metalium_gather_single_pass_rows = 60 * 32;

inline bool ggml_metalium_admits_gather_rows(int64_t source_rows, int64_t index_count)
{
    return source_rows >= 1 && index_count >= 1 &&
        source_rows <= ggml_metalium_gather_single_pass_rows &&
        index_count <= ggml_metalium_gather_single_pass_rows;
}

inline const char * ggml_metalium_row_gather_window_refusal(const ggml_tensor * table)
{
    const ggml_tensor * leaf = table->view_src;
    if (leaf == nullptr || leaf->op != GGML_OP_NONE || leaf->view_src != nullptr || leaf->ne[2] != 1 || leaf->ne[3] != 1) {
        return "a table view not over a stored 2-D leaf";
    }
    if (table->type != leaf->type || ggml_blck_size(leaf->type) != 1 || table->nb[0] != leaf->nb[0] || table->nb[1] != leaf->nb[1]) {
        return "a table view that is not a window of its leaf's rows";
    }
    const size_t element = ggml_type_size(leaf->type);
    const int64_t first_row = (int64_t) (table->view_offs / leaf->nb[1]);
    const int64_t first_column = (int64_t) (table->view_offs % leaf->nb[1] / element);
    if (table->view_offs % leaf->nb[1] % element != 0 || first_row + table->ne[1] > leaf->ne[1]) {
        return "a table view past its leaf's rows";
    }
    if (first_column % 32 != 0 || first_column + table->ne[0] > leaf->ne[0] ||
        (table->ne[0] % 32 != 0 && first_column + table->ne[0] != leaf->ne[0])) {
        return "a column window off the leaf's tile columns";
    }
    return nullptr;
}

// GET_ROWS over a weight table runs as the row gather (embedding_get_rows): the tile row holding each id is streamed
// and cast on the compute engine and the id's intra-tile row is written to the result, so the table keeps the layout
// the matmuls read. The table is a 2-D leaf (op NONE) or a window of one, of a block-float, F16 or BF16 type, or F32
// outside the single-pass bound of ttnn::tosa::gather; the index is one contiguous I32 vector. A block-float table is
// gathered from its device `store`, which must be the type's exact dequantization (ggml_metalium_store_exact). nullptr
// when the row gather takes the node.
inline const char * ggml_metalium_row_gather_refusal(const ggml_tensor * node, ggml_metalium_store store)
{
    if (node == nullptr || node->op != GGML_OP_GET_ROWS || node->src[0] == nullptr || node->src[1] == nullptr) {
        return "not a row gather";
    }
    const ggml_tensor * table = node->src[0];
    const ggml_tensor * index = node->src[1];
    if (index->ne[0] == 0) {
        return "nothing to gather";
    }
    // the table before the index: a batched gather's index is one row per table slice, and the table is the reason
    if (table->ne[2] != 1 || table->ne[3] != 1) {
        return "a batched table is gathered only in the router's one-column form";
    }
    if (table->view_src != nullptr) {
        if (const char * window = ggml_metalium_row_gather_window_refusal(table)) {
            return window;
        }
        table = table->view_src;
    }
    if (table->op != GGML_OP_NONE) {
        return "an activation is gathered by ttnn::tosa::gather inside its single-pass bound";
    }
    if (!ggml_is_contiguous(index) || index->ne[1] != 1 || index->ne[2] != 1 || index->ne[3] != 1) {
        return "the index is not one contiguous vector";
    }
    if (const char * storage = ggml_metalium_storage_refusal(table->type)) {
        return storage;
    }
    if (ggml_metalium_block_float_type(table->type) && !ggml_metalium_store_exact(table->type, store)) {
        return store == ggml_metalium_store::bfloat8_b
            ? "the table's BFLOAT8_B store is not the type's exact dequantization (7 mantissa bits under one exponent per 16 values), so the CPU gathers the exact rows"
            : "the table's BFLOAT4_B store is not the type's exact dequantization (3 mantissa bits under one exponent per 16 values), so the CPU gathers the exact rows";
    }
    if (table->type == GGML_TYPE_I32) {
        return "an integer table has no device gather";
    }
    if (table->type == GGML_TYPE_F32 && ggml_metalium_admits_gather_rows(table->ne[1], index->ne[0])) {
        return "an F32 table inside the gather program's single-pass bound takes ttnn::tosa::gather";
    }
    return nullptr;
}

// L1 the row gather takes on one core: four table tiles as stored (`table_tile_bytes`), four BFLOAT16 result tiles, the
// index vector twice (reader and writer copy, 4 bytes per id in whole 32-byte pages) and a 1024-byte zero source (the
// longest padding burst). Admitted while this fits the L1 budget.
inline uint64_t ggml_metalium_row_gather_l1_bytes(uint64_t table_tile_bytes, int64_t index_count)
{
    const uint64_t index_bytes = (static_cast<uint64_t>(index_count) * 4 + 31) / 32 * 32;
    return 4 * table_tile_bytes + 4 * GGML_METALIUM_TILE_BYTES_BFLOAT16 + 2 * index_bytes + 1024;
}

inline bool ggml_metalium_admits_pad(const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_PAD || tensor->src[0] == nullptr ||
        (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16 && tensor->type != GGML_TYPE_BF16) ||
        tensor->src[0]->type != tensor->type || ggml_nelements(tensor->src[0]) == 0) {
        return false;
    }
    std::array<int32_t, 9> params;
    std::memcpy(params.data(), tensor->op_params, sizeof(params));
    const bool circular = params[8] != 0;
    for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
        if (params[2 * dim] != 0 || params[2 * dim + 1] < 0) {
            return false;
        }
    }
    return !circular;
}

inline bool ggml_metalium_swiglu_form(ggml_glu_op op)
{
    return op == GGML_GLU_OP_SWIGLU || op == GGML_GLU_OP_SWIGLU_CLAMP || op == GGML_GLU_OP_SWIGLU_OAI;
}

inline bool ggml_metalium_enable_swiglu_f32(
    const ggml_metalium_admission & admission,
    bool is_swiglu,
    bool is_f32)
{
    return is_swiglu && is_f32 && ggml_metalium_arch_admits(admission, ggml_metalium_arch_path::swiglu_f32);
}

// A marked SWIGLU consumer (the affine ADD / MUL / ADD_ID and the GLU itself) computes in FLOAT32 and takes each
// operand as FLOAT32. MUL_MAT, the affine ops, a SILU-gated GLU and CONCAT store FLOAT32 under the mark; every other
// operand arrives in the BF16 mapping and the consumer widens it exactly. A producer in the set arriving narrower is a
// lowering defect the consumer reports once.
inline bool ggml_metalium_swiglu_f32_producer_stores_f32(const ggml_tensor * operand)
{
    const ggml_tensor * producer = ggml_metalium_swiglu_f32_operand_storage(operand);
    if (producer == nullptr || producer->type != GGML_TYPE_F32) {
        return false;
    }
    return producer->op == GGML_OP_MUL_MAT || producer->op == GGML_OP_CONCAT ||
        ggml_metalium_swiglu_f32_affine_op(producer->op) ||
        (producer->op == GGML_OP_GLU && ggml_metalium_swiglu_form(ggml_get_glu_op(producer)));
}

inline bool ggml_metalium_admits_argmax(ggml_type src0_type, ggml_type dst_type)
{
    return src0_type == GGML_TYPE_F32 && dst_type == GGML_TYPE_I32;
}

inline bool ggml_metalium_admits_int_cast(ggml_type src0_type, ggml_type dst_type)
{
    return (src0_type == GGML_TYPE_F32 && dst_type == GGML_TYPE_I32) ||
        (src0_type == GGML_TYPE_I32 && dst_type == GGML_TYPE_F32);
}

// ARGSORT: ttnn::sort pads the row to a power of two >= 64 with -inf (DESC) or +inf (ASC) and slices back. The slice
// back (a UINT index result through ROW_MAJOR) has a cost cliff that bounds the padded row set. The selection plan
// below restates the sort program's own bounds.
constexpr int64_t GGML_METALIUM_ARGSORT_MAX_WIDTH = 64 * 32;
constexpr int64_t GGML_METALIUM_ARGSORT_MAX_TILES = 64 * 32;

inline int64_t ggml_metalium_add_id_chunk_picks(int64_t k)
{
    const int64_t aligned = k / std::gcd<int64_t>(k, 32) * 32;
    return ggml_metalium_gather_single_pass_rows / aligned * aligned;
}

inline uint64_t ggml_metalium_add_id_working_set_bytes(const ggml_tensor * tensor, uint64_t element_bytes)
{
    const uint64_t width = (uint64_t) tensor->ne[0], k = (uint64_t) tensor->ne[1], tokens = (uint64_t) tensor->ne[2];
    const uint64_t padded_k = (k + 31) / 32 * 32;
    const uint64_t padded_picks = (k * tokens + 31) / 32 * 32;
    return element_bytes * width * (padded_picks + 2 * tokens * padded_k);
}

constexpr double ggml_metalium_add_id_default_max_dram_fraction = 1.0 / 64;

// GGML_METALIUM_ADD_ID_MAX_DRAM_FRACTION's values: a number in (0, 1].
inline std::optional<double> ggml_metalium_parse_fraction(const char * value)
{
    char * end = nullptr;
    const double fraction = std::strtod(value, &end);
    if (end == value || *end != '\0' || !(fraction > 0.0) || fraction > 1.0) {
        return std::nullopt;
    }
    return fraction;
}

inline bool ggml_metalium_admits_add_id(const ggml_tensor * tensor, uint64_t element_bytes, uint64_t dram_budget_bytes)
{
    if (tensor == nullptr || tensor->op != GGML_OP_ADD_ID) {
        return false;
    }
    const ggml_tensor * rows = tensor->src[0];
    const ggml_tensor * bias = tensor->src[1];
    const ggml_tensor * ids = tensor->src[2];
    return rows != nullptr && bias != nullptr && ids != nullptr &&
        tensor->type == GGML_TYPE_F32 && rows->type == GGML_TYPE_F32 && bias->type == GGML_TYPE_F32 &&
        ids->type == GGML_TYPE_I32 && rows->ne[0] == bias->ne[0] && bias->ne[2] == 1 && bias->ne[3] == 1 &&
        rows->ne[1] == ids->ne[0] && rows->ne[2] == ids->ne[1] && rows->ne[3] == 1 &&
        ids->ne[2] == 1 && ids->ne[3] == 1 &&
        ggml_metalium_admits_gather_rows(bias->ne[1], ggml_metalium_add_id_chunk_picks(rows->ne[1])) &&
        ggml_metalium_add_id_working_set_bytes(tensor, element_bytes) <= dram_budget_bytes;
}

inline const char * ggml_metalium_add_id_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::add_id, admission,
        "ADD_ID is switched off (GGML_METALIUM_ADD_ID=0)", &reason) ? nullptr : reason;
}
