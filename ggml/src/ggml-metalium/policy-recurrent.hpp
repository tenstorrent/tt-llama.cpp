// SPDX-License-Identifier: MIT

#pragma once

#include "policy-storage.hpp"

// RWKV_WKV7 (r, w, k, v, a, b [S, H, n_tokens], state [S*S*H, n_seqs], all F32) runs on the carried kernels (wkv7.cpp):
// wkv7_decodeL_compute walks a sequence's tokens one at a time, wkv7_chunked_compute takes 32-token chunks. Dispatch on
// the tokens per sequence L and the sequence count G:
inline bool ggml_metalium_wkv7_decode_kernel(int64_t tokens_per_sequence, int64_t sequences)
{
    const int64_t L = tokens_per_sequence, G = sequences;
    return L == 1 || (G == 1 && L <= 16) || (G <= 8 && L <= 7) || L <= 4;
}

// The chunked kernel's decay domain: it takes decays in log space with w clamped to [0.1, 2], so it computes the op
// only where every w lies there. Must match WMIN in kernels/wkv7_chunked_compute.cpp.
constexpr float GGML_METALIUM_WKV7_CHUNKED_DECAY_MIN = 0.1f;

using ggml_metalium_wkv7_switch = ggml_metalium_arch_switch;

// Why the kernels do not take an RWKV_WKV7 node, or nullptr where they do (state_on_host_store: the state is a
// recurrent-store gather in another device's buffer; the op runs where the store lives). Rules:
// - F32 operands and result; head_size 64; n_tokens a positive multiple of n_seqs; an even n_seqs x head_count where
//   the chunked kernel runs (head instances in pairs);
// - where the chunked kernel runs, a w the graph bounds to its decay domain: exp(s * sigmoid(x)) with ln 0.1 <= s <= 0,
//   recognised by op structure through the ops that only move values.
inline const char * ggml_metalium_wkv7_refusal(const ggml_tensor * tensor, bool state_on_host_store)
{
    if (tensor == nullptr || tensor->op != GGML_OP_RWKV_WKV7) {
        return "not an RWKV_WKV7 node";
    }
    bool operands_f32 = tensor->type == GGML_TYPE_F32;
    for (int i = 0; operands_f32 && i < 7; ++i) {
        operands_f32 = tensor->src[i] != nullptr && tensor->src[i]->type == GGML_TYPE_F32;
    }
    if (!operands_f32) {
        return "an operand or the result is not F32, the one type ggml defines the op on";
    }
    const int64_t S = tensor->src[2]->ne[0], H = tensor->src[2]->ne[1], n_tokens = tensor->src[2]->ne[2];
    const int64_t G = tensor->src[6]->ne[1];
    if (S != 64) {
        return "head_size is not 64, the only size the kernels have run at";
    }
    if (H <= 0) {
        return "head_count is not positive";
    }
    if (G < 1 || n_tokens < 1 || n_tokens % G != 0) {
        return "n_tokens is not a positive multiple of n_seqs";
    }
    const bool chunked = !ggml_metalium_wkv7_decode_kernel(n_tokens / G, G);
    if (chunked && (G * H) % 2 != 0) {
        return "n_seqs x head_count is odd where the chunked kernel runs; it takes head instances in pairs";
    }
    if (chunked) {
        auto unary = [](const ggml_tensor * t, ggml_unary_op op) {
            return t != nullptr && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
        };
        const ggml_tensor * w = tensor->src[1];
        while (w->src[0] != nullptr && (w->op == GGML_OP_RESHAPE || w->op == GGML_OP_VIEW || w->op == GGML_OP_PERMUTE ||
                                        w->op == GGML_OP_TRANSPOSE || w->op == GGML_OP_CONT)) {
            w = w->src[0];
        }
        const ggml_tensor * scaled = unary(w, GGML_UNARY_OP_EXP) ? w->src[0] : nullptr;
        const bool sigmoid_scaled =
            scaled != nullptr && scaled->op == GGML_OP_SCALE && unary(scaled->src[0], GGML_UNARY_OP_SIGMOID);
        std::array<float, 2> params{};   // ggml_scale_bias: s * x + b
        if (sigmoid_scaled) {
            std::memcpy(params.data(), scaled->op_params, sizeof(params));
        }
        const auto [s, b] = params;
        if (!sigmoid_scaled || b != 0.0f || !(s <= 0.0f && s >= std::log(GGML_METALIUM_WKV7_CHUNKED_DECAY_MIN))) {
            return "the graph does not bound w to the chunked kernel's decay domain (the RWKV-7 decay "
                   "exp(s * sigmoid(x)), ln 0.1 <= s <= 0); the kernel clamps w to [0.1, 2] and would compute another "
                   "recurrence";
        }
    }
    if (state_on_host_store) {
        return "the state is a recurrent store this device does not hold (host-placed), and the op would upload it "
               "and download the next one every layer and token";
    }
    return nullptr;
}

// The K/V writer (ttnn::experimental::paged_update_cache) writes one user per core: a user is one tile row of heads (up
// to 32) at one position of one batch entry (a stream). More heads go through a view [streams x groups, heads / groups,
// tokens, head_dim], groups the smallest divisor of head_count leaving at most 32 heads per user.
struct ggml_metalium_kv_writer_geometry {
    uint32_t head_dim_padded;
    uint32_t head_groups;
    uint32_t heads_per_user;
    uint32_t users;
};

inline uint32_t ggml_metalium_kv_writer_head_groups(uint32_t head_count)
{
    uint32_t groups = head_count > 32 ? (head_count + 31) / 32 : 1;
    while (head_count % groups != 0) {
        ++groups;
    }
    return groups;
}

inline ggml_metalium_kv_writer_geometry ggml_metalium_kv_writer_geometry_for(
    uint32_t head_dim,
    uint32_t head_count,
    uint32_t stream_count)
{
    const uint32_t groups = ggml_metalium_kv_writer_head_groups(head_count);
    return {(head_dim + 31) / 32 * 32, groups, head_count / groups, stream_count * groups};
}

// L1 per core: the user's update shard (one tile row, BF16; the input CB aliases it) plus circular buffers in 2 KB
// tiles at Wt = head_dim_padded / 32: 6 x Wt, users x Wt for the outputs and the INT32 index page (4 KB). Admitted
// while this fits L1 and the users fit the compute grid.
inline uint64_t ggml_metalium_kv_update_l1_bytes(const ggml_metalium_kv_writer_geometry & geometry)
{
    const uint64_t width_tiles = geometry.head_dim_padded / 32;
    return (7 + static_cast<uint64_t>(geometry.users)) * width_tiles * 2048 + 4096;
}

inline uint64_t ggml_metalium_kv_root_bank_bytes(const ggml_metalium_kv_root_geometry & root, uint64_t banks)
{
    const uint64_t tiles = static_cast<uint64_t>(root.stream_count) * root.head_count * ((static_cast<uint64_t>(root.capacity) + 31) / 32) *
        ((static_cast<uint64_t>(root.head_dim) + 31) / 32);
    const uint64_t bank_count = std::max<uint64_t>(banks, 1);
    return (tiles + bank_count - 1) / bank_count * 2048;
}

// The [1, users] position page a K root holds for its decode readers, met by the page of the one-row-per-stream writer
// bound to the root: a root without a page adopts the writer's, a different writer page is copied into the root's and
// the input then writes it. A reader in a later split than its writer bakes the root's page into its trace. One page
// serves one decode writer per root per allocation, so binding a second writer releases the root's page.
enum class ggml_metalium_kv_position_page {
    keep,
    adopt,
    copy_into_root,
    release,
};

inline ggml_metalium_kv_position_page ggml_metalium_kv_position_page_for(
    bool other_writer_bound,
    bool root_holds_page,
    bool writer_has_page,
    bool same_page)
{
    if (other_writer_bound) {
        return ggml_metalium_kv_position_page::release;
    }
    if (!writer_has_page || same_page) {
        return ggml_metalium_kv_position_page::keep;
    }
    return root_holds_page ? ggml_metalium_kv_position_page::copy_into_root : ggml_metalium_kv_position_page::adopt;
}

// The writer's general forms (several streams, more than one tile row of heads per stream, a head_dim off the tile
// multiple) are the kv_general path (GGML_METALIUM_KV_GENERAL). Why such a write stays off the device under
// `switch_setting`, or nullptr where it runs (marked taken) or no general form applies.
inline const char * ggml_metalium_kv_general_refusal(
    ggml_metalium_arch_switch switch_setting,
    const ggml_metalium_admission * admission,
    uint32_t stream_count,
    const ggml_metalium_kv_writer_geometry & geometry,
    uint32_t head_dim)
{
    const char * off_reason = stream_count != 1
        ? "a cache of several streams is written on the kv_general path, switched off (GGML_METALIUM_KV_GENERAL=0)"
        : geometry.head_groups != 1
            ? "more than one tile row (32) of heads per stream is written on the kv_general path, switched off (GGML_METALIUM_KV_GENERAL=0)"
            : head_dim % 32 != 0
                ? "a head_dim that is not a multiple of 32 is written on the kv_general path, switched off (GGML_METALIUM_KV_GENERAL=0)"
                : nullptr;
    if (off_reason == nullptr) {
        return nullptr;
    }
    static const ggml_metalium_admission no_device = ggml_metalium_admission_all("none", ggml_metalium_admission_verdict::uncalibrated);
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::kv_general,
        admission != nullptr ? *admission : no_device, off_reason, &reason) ? nullptr : reason;
}

// ttnn::arange takes integer bounds; ggml's are floats. A whole-number start, stop and positive step run on the device,
// a fractional one stays on the CPU. Start, stop and stop - start stay within 2^24 so the CPU and device F32 values
// agree.
constexpr float GGML_METALIUM_ARANGE_BOUND_MAX = 16777216.0f;

inline bool ggml_metalium_arange_bounds_integral(const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_ARANGE || tensor->type != GGML_TYPE_F32) {
        return false;
    }
    std::array<float, 3> params;
    std::memcpy(params.data(), tensor->op_params, sizeof(params));
    const auto [start, stop, step] = params;
    return step > 0.0f && start == std::floor(start) && stop == std::floor(stop) && step == std::floor(step)
        && std::fabs(start) <= GGML_METALIUM_ARANGE_BOUND_MAX && std::fabs(stop) <= GGML_METALIUM_ARANGE_BOUND_MAX
        && stop - start <= GGML_METALIUM_ARANGE_BOUND_MAX;
}

// SSM_CONV (short causal depthwise conv over a window that carries the d_conv - 1 state columns) runs from stock ops:
// at one token a broadcast multiply and an exact fp32 reduce over the taps; at more tokens each tap's window columns
// taken by a matmul against a 0/1 selector, quadratic in the window, so a longer window runs in calls of at most
// GGML_METALIUM_SSM_CONV_TOKENS_MAX tokens. F32 only; kernel [d_conv, channels], window [n_t + d_conv - 1, channels,
// sequences].
constexpr int64_t GGML_METALIUM_SSM_CONV_TOKENS_MAX = 512;

inline int64_t ggml_metalium_ssm_conv_call_tokens(int64_t n_t, int64_t first)
{
    return std::min(n_t - first, GGML_METALIUM_SSM_CONV_TOKENS_MAX);
}

inline bool ggml_metalium_admits_ssm_conv(bool ssm_conv_on_device, const ggml_tensor * tensor)
{
    if (!ssm_conv_on_device || tensor == nullptr || tensor->op != GGML_OP_SSM_CONV ||
        tensor->src[0] == nullptr || tensor->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * window = tensor->src[0];
    const ggml_tensor * kernel = tensor->src[1];
    return tensor->type == GGML_TYPE_F32 && window->type == GGML_TYPE_F32 && kernel->type == GGML_TYPE_F32 &&
        ggml_is_matrix(kernel) && ggml_is_3d(window) && kernel->ne[0] >= 1 &&
        tensor->ne[1] >= 1 &&
        window->ne[1] == kernel->ne[1] && window->ne[0] == tensor->ne[1] + kernel->ne[0] - 1 &&
        tensor->ne[0] == kernel->ne[1] && tensor->ne[2] == window->ne[2];
}

using ggml_metalium_ssm_conv_switch = ggml_metalium_arch_switch;

inline const char * ggml_metalium_ssm_conv_refusal(ggml_metalium_ssm_conv_switch switch_setting)
{
    return ggml_metalium_capability_on(switch_setting) ? nullptr : "the SSM_CONV chain is switched off (GGML_METALIUM_SSM_CONV=0)";
}

inline bool ggml_metalium_ssm_conv_on_device(ggml_metalium_ssm_conv_switch switch_setting)
{
    return ggml_metalium_capability_on(switch_setting);
}

// The fused SSM_SCAN step's gate form (ssm_scan_fused.hpp): Mamba-2's y + D x and its SiLU(z) gate (mamba-base.cpp,
// build_mamba2_layer: ggml_swiglu_split(z, y + x D)) in the same program, the gated y its output.
// GGML_METALIUM_SSM_SCAN_GATE is a tri-state switch under the fused scan: 1 wherever the step runs in a store, 0 the
// composed ADD / MUL / SWIGLU, unset the ssm_scan_gate verdict.
inline const char * ggml_metalium_ssm_scan_gate_refusal(ggml_metalium_arch_switch gate_switch, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(gate_switch, ggml_metalium_arch_path::ssm_scan_gate, admission,
        "the fused SSM_SCAN step's gate is switched off (GGML_METALIUM_SSM_SCAN_GATE=0)", &reason) ? nullptr : reason;
}

// The one-token conv window of a recurrent layer as one program (ssm_conv_step.hpp): SiLU(SSM_CONV(CONCAT(history,
// TRANSPOSE(x), 0), kernel) [+ bias]) with the window's write-back CPY into a one-row store held as its FLOAT32 row fold.
// GGML_METALIUM_SSM_CONV_STEP is a tri-state switch under GGML_METALIUM_SSM_CONV: 1 the program wherever the window
// matches, 0 the composed chain, unset the ssm_conv_step verdict.
constexpr uint32_t GGML_METALIUM_SSM_CONV_STEP_TAPS_MAX = 4;
constexpr uint32_t GGML_METALIUM_SSM_CONV_STEP_UNITS_MAX = 8;   // the units one core takes (kernels/ssm_conv_step_reader.cpp)

inline const char * ggml_metalium_ssm_conv_step_refusal(ggml_metalium_arch_switch step_switch,
                                                        ggml_metalium_ssm_conv_switch conv_switch,
                                                        const ggml_metalium_admission & admission)
{
    if (!ggml_metalium_ssm_conv_on_device(conv_switch)) {
        return "the SSM_CONV chain is switched off (GGML_METALIUM_SSM_CONV=0), and the conv step is a form of it";
    }
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(step_switch, ggml_metalium_arch_path::ssm_conv_step, admission,
        "the one-token conv step is switched off (GGML_METALIUM_SSM_CONV_STEP=0)", &reason) ? nullptr : reason;
}

// The conv step's work split: units of 32 channels, one tile row each, at most GGML_METALIUM_SSM_CONV_STEP_UNITS_MAX on a core.
struct ggml_metalium_ssm_conv_step_plan {
    const char * refusal = nullptr;
    uint32_t units = 0;
    uint32_t units_max = 0;
    uint32_t cores = 0;
};

inline ggml_metalium_ssm_conv_step_plan ggml_metalium_plan_ssm_conv_step(int64_t channels, int64_t taps, uint64_t segment_offset,
                                                                         uint32_t cores)
{
    ggml_metalium_ssm_conv_step_plan plan;
    if (taps < 2 || taps > GGML_METALIUM_SSM_CONV_STEP_TAPS_MAX) {
        plan.refusal = "a conv of other than 2 to 4 taps";
    } else if (channels < 32 || channels % 32 != 0) {
        plan.refusal = "channels that are not a positive multiple of 32 (a unit of 32 channels)";
    } else if (segment_offset % 32 != 0) {
        plan.refusal = "a window segment that does not start a row of the store's row fold";
    } else if (cores == 0) {
        plan.refusal = "no cores";
    }
    if (plan.refusal != nullptr) {
        return plan;
    }
    plan.units = static_cast<uint32_t>(channels / 32);
    const uint32_t per_core = (plan.units + cores - 1) / cores;
    plan.units_max = per_core;
    plan.cores = (plan.units + per_core - 1) / per_core;
    if (plan.units_max > GGML_METALIUM_SSM_CONV_STEP_UNITS_MAX) {
        plan.refusal = "more units of 32 channels on one core than the reader gathers in one batch";
    }
    return plan;
}

// SSM_SCAN (Mamba selective scan over state s [d_state, head_dim, n_head, rows], x, dt, A, B, C and I32 row ids; result
// y then K state snapshots) runs from stock ops in FLOAT32: dt' = softplus(dt); S = S exp(dt' A) + (dt' x) B^T; y = S
// C; one-token step, chunked SSD form at more tokens. The chunked form factors a scalar decay, so per-channel decay
// (Mamba-1) and K > 1 snapshots past one token need the fused program; more tokens than the calibrated bound or a state
// in another device's buffer are refused.
constexpr int64_t GGML_METALIUM_SSM_SCAN_TOKENS_MAX = 512;

using ggml_metalium_ssm_scan_switch = ggml_metalium_arch_switch;

inline bool ggml_metalium_ssm_scan_on_device(ggml_metalium_ssm_scan_switch switch_setting)
{
    return ggml_metalium_capability_on(switch_setting);
}

// The chunk of the multi-token form: the tokens padded to the smallest tile multiple that holds them, at most 128 (the
// carriers' d_state; a chunk near d_state balances intra-chunk and state matmuls). A graph property, so traces replay.
constexpr int64_t GGML_METALIUM_SSM_SCAN_CHUNK_TOKENS_MAX = 128;

inline int64_t ggml_metalium_ssm_scan_chunk_tokens(int64_t tokens)
{
    const int64_t padded = (tokens + 31) / 32 * 32;
    return padded < GGML_METALIUM_SSM_SCAN_CHUNK_TOKENS_MAX ? padded : GGML_METALIUM_SSM_SCAN_CHUNK_TOKENS_MAX;
}

enum class ggml_metalium_ssm_scan_decay {
    none,
    per_head,
    per_channel,
};

inline ggml_metalium_ssm_scan_decay ggml_metalium_ssm_scan_decay_of(const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_SSM_SCAN || tensor->src[0] == nullptr || tensor->src[3] == nullptr) {
        return ggml_metalium_ssm_scan_decay::none;
    }
    return tensor->src[3]->ne[0] == 1 ? ggml_metalium_ssm_scan_decay::per_head
        : tensor->src[3]->ne[0] == tensor->src[0]->ne[0] ? ggml_metalium_ssm_scan_decay::per_channel
        : ggml_metalium_ssm_scan_decay::none;
}

inline int64_t ggml_metalium_ssm_scan_result_width(const ggml_tensor * tensor)
{
    return tensor->src[1]->ne[0] * tensor->src[1]->ne[1];
}

inline int64_t ggml_metalium_ssm_scan_result_rows(const ggml_tensor * tensor)
{
    const int64_t width = ggml_metalium_ssm_scan_result_width(tensor);
    return width == 0 ? 0 : ggml_nelements(tensor) / width;
}

inline bool ggml_metalium_admits_ssm_scan(
    ggml_metalium_ssm_scan_switch switch_setting,
    bool state_on_host_store,
    bool fused_takes,
    const ggml_tensor * tensor,
    const char ** reason)
{
    if (tensor == nullptr || tensor->op != GGML_OP_SSM_SCAN) {
        return false;
    }
    if (!ggml_metalium_ssm_scan_on_device(switch_setting)) {
        *reason = "the SSM_SCAN lowering is switched off (GGML_METALIUM_SSM_SCAN=0)";
        return false;
    }
    const ggml_tensor * s = tensor->src[0];
    const ggml_tensor * x = tensor->src[1];
    const ggml_tensor * dt = tensor->src[2];
    const ggml_tensor * A = tensor->src[3];
    const ggml_tensor * B = tensor->src[4];
    const ggml_tensor * C = tensor->src[5];
    const ggml_tensor * ids = tensor->src[6];
    for (const ggml_tensor * operand : { tensor, s, x, dt, A, B, C }) {
        if (operand == nullptr || operand->type != GGML_TYPE_F32) {
            *reason = "an operand or the result is not F32, the one type ggml defines the op on";
            return false;
        }
    }
    if (ids == nullptr || ids->type != GGML_TYPE_I32) {
        *reason = "the state row ids are not I32";
        return false;
    }
    int32_t snapshots = 0;
    std::memcpy(&snapshots, tensor->op_params, sizeof(snapshots));
    const int64_t d_state = s->ne[0], head_dim = x->ne[0], n_head = x->ne[1], T = x->ne[2], n_seqs = x->ne[3];
    const int64_t n_group = B->ne[1];
    const ggml_metalium_ssm_scan_decay decay = ggml_metalium_ssm_scan_decay_of(tensor);
    const bool shapes_hold = snapshots >= 1 && d_state >= 1 && head_dim >= 1 && n_head >= 1 && T >= 1 && n_seqs >= 1 &&
        n_group >= 1 && n_head % n_group == 0 &&
        s->ne[1] == head_dim && s->ne[2] == n_head && s->ne[3] >= 1 &&
        dt->ne[0] == n_head && dt->ne[1] == T && dt->ne[2] == n_seqs && dt->ne[3] == 1 &&
        decay != ggml_metalium_ssm_scan_decay::none && A->ne[1] == n_head && A->ne[2] == 1 && A->ne[3] == 1 &&
        B->ne[0] == d_state && B->ne[2] == T && B->ne[3] == n_seqs &&
        C->ne[0] == d_state && C->ne[1] == n_group && C->ne[2] == T && C->ne[3] == n_seqs &&
        ids->ne[0] == n_seqs && ids->ne[1] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
        ggml_nelements(tensor) == ggml_nelements(x) + snapshots * d_state * head_dim * n_head * n_seqs;
    if (!shapes_hold) {
        *reason = "the operand shapes are outside the ggml_ssm_scan contract";
        return false;
    }
    if (T > GGML_METALIUM_SSM_SCAN_TOKENS_MAX) {
        *reason = "the node has more tokens than the calibrated bound GGML_METALIUM_SSM_SCAN_TOKENS_MAX (512)";
        return false;
    }
    if (snapshots > 1 && !fused_takes) {
        *reason = "K > 1 rollback snapshots: the one-token step writes one state slot and the snapshot tail of the "
                  "chunked form is not lowered";
        return false;
    }
    if (decay == ggml_metalium_ssm_scan_decay::per_channel && T > 1 && !fused_takes) {
        *reason = "a decay per state channel (the Mamba-1 form) over more than one token has no chunked form; only "
                  "the one-token step is lowered";
        return false;
    }
    if (state_on_host_store) {
        *reason = "the state is a recurrent store this device does not hold (host-placed), and the op would read the "
                  "scheduler's copy of it every token";
        return false;
    }
    return true;
}

// The two views the graph takes of an SSM_SCAN result: y (x's shape, flat) at offset 0 and the state snapshots after
// it. The y rows stay FLOAT32 where the device widens a mixed float pair (Blackhole); on Wormhole a mixed ADD reads the
// FLOAT32 operand as TF32 on the FPU, so the y view leaves in the F32 mapping. True for a view inside the y rows.
inline bool ggml_metalium_ssm_scan_view_takes_output_rows(const ggml_tensor * result, const ggml_tensor * view)
{
    if (result == nullptr || view == nullptr || result->op != GGML_OP_SSM_SCAN || view->view_src != result ||
            result->src[1] == nullptr) {
        return false;
    }
    const uint64_t output_bytes = (uint64_t) ggml_nelements(result->src[1]) * ggml_type_size(result->type);
    return output_bytes > 0 && view->view_offs + ggml_nbytes(view) <= output_bytes;
}

// The fused SSM_SCAN lowering (ssm_scan_fused.hpp): the Mamba-2 scan of one node as one program, over the state in
// place in the one-row recurrent store or a plain state tensor. GGML_METALIUM_SSM_SCAN_FUSED is a tri-state switch
// under GGML_METALIUM_SSM_SCAN: 1 fused wherever the scan runs, 0 composed; calibrate aborts.
using ggml_metalium_ssm_scan_fused_switch = ggml_metalium_arch_switch;

inline const char * ggml_metalium_ssm_scan_fused_refusal(
    ggml_metalium_ssm_scan_fused_switch fused_switch,
    ggml_metalium_ssm_scan_switch scan_switch,
    const ggml_metalium_admission & admission)
{
    if (!ggml_metalium_ssm_scan_on_device(scan_switch)) {
        return "the SSM_SCAN lowering is switched off (GGML_METALIUM_SSM_SCAN=0), and the fused lowering is a form of it";
    }
    switch (fused_switch) {
        case ggml_metalium_arch_switch::on:
            return nullptr;
        case ggml_metalium_arch_switch::off:
            return "the fused SSM_SCAN lowering is switched off (GGML_METALIUM_SSM_SCAN_FUSED=0)";
        case ggml_metalium_arch_switch::arch_default:
            return admission.admits(ggml_metalium_arch_path::ssm_scan_fused)
                ? nullptr : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::ssm_scan_fused);
    }
    return "unknown switch value";
}

using ggml_metalium_ssm_scan_fused_loop_switch = ggml_metalium_arch_switch;

inline const char * ggml_metalium_ssm_scan_fused_loop_refusal(
    ggml_metalium_ssm_scan_fused_loop_switch loop_switch,
    const ggml_metalium_admission & admission)
{
    switch (loop_switch) {
        case ggml_metalium_arch_switch::on:
            return nullptr;
        case ggml_metalium_arch_switch::off:
            return "the fused token loop is switched off (GGML_METALIUM_SSM_SCAN_FUSED_LOOP=0)";
        case ggml_metalium_arch_switch::arch_default:
            return admission.admits(ggml_metalium_arch_path::ssm_scan_fused_loop)
                ? nullptr : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::ssm_scan_fused_loop);
    }
    return "unknown switch value";
}

enum class ggml_metalium_ssm_scan_state_form : uint8_t {
    store,
    plain,
};

enum class ggml_metalium_ssm_scan_fused_schedule : uint8_t {
    step,
    loop,
};

inline ggml_metalium_arch_path ggml_metalium_ssm_scan_fused_path(ggml_metalium_ssm_scan_fused_schedule schedule)
{
    return schedule == ggml_metalium_ssm_scan_fused_schedule::step ? ggml_metalium_arch_path::ssm_scan_fused
                                                                    : ggml_metalium_arch_path::ssm_scan_fused_loop;
}

constexpr uint64_t ggml_metalium_ssm_scan_fused_tile_bytes = 32 * 32 * 4;   // a FLOAT32 tile

// The most units one core takes: units split over min(units, cores) cores, the first ones a unit more
// (split_work_to_cores).
inline uint32_t ggml_metalium_ssm_scan_fused_units_max(uint32_t units, uint32_t cores)
{
    const uint32_t used = units < cores ? units : cores;
    return used == 0 ? 0 : (units + used - 1) / used;
}

inline uint32_t ggml_metalium_ssm_scan_fused_value_tiles(uint32_t units_max, uint32_t d_state)
{
    return static_cast<uint32_t>((static_cast<uint64_t>(units_max) * (65 + 2 * static_cast<uint64_t>(d_state)) + 1023) / 1024);
}

inline uint32_t ggml_metalium_ssm_scan_fused_index_tiles(uint32_t n_seqs, uint32_t units_max)
{
    return static_cast<uint32_t>((static_cast<uint64_t>(n_seqs) + units_max + 1023) / 1024);
}

struct ggml_metalium_ssm_scan_fused_plan {
    const char * refusal = nullptr;
    ggml_metalium_ssm_scan_fused_schedule schedule = ggml_metalium_ssm_scan_fused_schedule::step;
    uint32_t units = 0;
    uint32_t units_max = 0;
    uint32_t tiles_per_unit = 0;
    uint64_t l1_bytes = 0;
};

inline uint64_t ggml_metalium_ssm_scan_fused_l1_bytes(
    uint32_t tiles_per_unit,
    ggml_metalium_ssm_scan_state_form form,
    uint32_t tokens,
    uint32_t n_seqs,
    uint32_t units_max)
{
    const bool store = form == ggml_metalium_ssm_scan_state_form::store;
    const uint64_t tiles = static_cast<uint64_t>(tiles_per_unit), group_tiles = store ? 1 : tiles;
    const uint64_t carry_tiles = tokens > 1 ? static_cast<uint64_t>(units_max) * tiles : 0;
    const uint64_t y_tiles = store ? units_max : 1;
    return (16 + 6 * tiles + 2 * group_tiles + carry_tiles + ggml_metalium_ssm_scan_fused_value_tiles(units_max, 32 * tiles_per_unit) +
            y_tiles + ggml_metalium_ssm_scan_fused_index_tiles(n_seqs, units_max)) * ggml_metalium_ssm_scan_fused_tile_bytes;
}

// The plan of an SSM_SCAN node that ggml_metalium_admits_ssm_scan takes, with its state in `form`, against one core's
// L1 and the compute grid. The fused program runs the Mamba-2 scan token by token (at one snapshot fewer tokens than
// the chunk's tile); per-channel decay (Mamba-1), the chunked form and the multi-row store keep their lowering. d_state
// is whole 32-value tiles whose count divides 32 and head_dim whole tiles, so a unit lies in one head; the reader
// fetches operands in 64 B DRAM blocks.
inline ggml_metalium_ssm_scan_fused_plan ggml_metalium_plan_ssm_scan_fused(
    const ggml_tensor * tensor,
    ggml_metalium_ssm_scan_state_form form,
    uint64_t l1_budget_bytes,
    uint32_t cores)
{
    ggml_metalium_ssm_scan_fused_plan plan;
    const int64_t d_state = tensor->src[0]->ne[0], head_dim = tensor->src[1]->ne[0], n_head = tensor->src[1]->ne[1];
    const int64_t tokens = tensor->src[1]->ne[2], n_seqs = tensor->src[1]->ne[3];
    int32_t snapshots = 0;
    std::memcpy(&snapshots, tensor->op_params, sizeof(snapshots));
    if (ggml_metalium_ssm_scan_decay_of(tensor) != ggml_metalium_ssm_scan_decay::per_head) {
        plan.refusal = "the per-channel decay (the Mamba-1 form) is not in the fused program yet";
    } else if (d_state < 32 || d_state % 32 != 0 || 32 % (d_state / 32) != 0) {
        plan.refusal = "d_state is not a multiple of 32 whose 32-value count divides 32 (a state tile of whole channels)";
    } else if (head_dim % 32 != 0) {
        plan.refusal = "head_dim is not a multiple of 32 (a unit of 32 channels in one head)";
    } else if (snapshots == 1 && tokens >= ggml_metalium_ssm_scan_chunk_tokens(1)) {
        plan.refusal = "32 or more tokens at one snapshot take the chunked form, which is not in the fused program yet";
    } else if (form == ggml_metalium_ssm_scan_state_form::store && (n_seqs != 1 || snapshots != 1)) {
        plan.refusal = "several sequences or snapshots over a recurrent store need the multi-row store, which is not in "
                       "the fused program yet";
    }
    if (plan.refusal != nullptr) {
        return plan;
    }
    plan.units = static_cast<uint32_t>(head_dim * n_head / 32);
    plan.units_max = ggml_metalium_ssm_scan_fused_units_max(plan.units, cores > 0 ? cores : 1);
    plan.tiles_per_unit = static_cast<uint32_t>(d_state / 32);
    plan.l1_bytes = ggml_metalium_ssm_scan_fused_l1_bytes(plan.tiles_per_unit, form, static_cast<uint32_t>(tokens),
                                                          static_cast<uint32_t>(n_seqs), plan.units_max);
    if (plan.l1_bytes > l1_budget_bytes) {
        plan.refusal = "the program's circular buffers exceed the L1 budget of one core";
        return plan;
    }
    plan.schedule = tokens == 1 && n_seqs == 1 && snapshots == 1 ? ggml_metalium_ssm_scan_fused_schedule::step
                                                                  : ggml_metalium_ssm_scan_fused_schedule::loop;
    return plan;
}

inline ggml_metalium_ssm_scan_fused_plan ggml_metalium_ssm_scan_fused_takes(
    ggml_metalium_ssm_scan_fused_switch fused_switch,
    ggml_metalium_ssm_scan_fused_loop_switch loop_switch,
    ggml_metalium_ssm_scan_switch scan_switch,
    const ggml_metalium_admission & admission,
    const ggml_tensor * tensor,
    ggml_metalium_ssm_scan_state_form form,
    uint64_t l1_budget_bytes,
    uint32_t cores)
{
    ggml_metalium_ssm_scan_fused_plan plan;
    plan.refusal = ggml_metalium_ssm_scan_fused_refusal(fused_switch, scan_switch, admission);
    if (plan.refusal != nullptr) {
        return plan;
    }
    plan = ggml_metalium_plan_ssm_scan_fused(tensor, form, l1_budget_bytes, cores);
    if (plan.refusal == nullptr && plan.schedule == ggml_metalium_ssm_scan_fused_schedule::loop) {
        plan.refusal = ggml_metalium_ssm_scan_fused_loop_refusal(loop_switch, admission);
    }
    return plan;
}

inline bool ggml_metalium_admits_ssm_scan_fused(
    ggml_metalium_ssm_scan_fused_switch fused_switch,
    ggml_metalium_ssm_scan_fused_loop_switch loop_switch,
    ggml_metalium_ssm_scan_switch scan_switch,
    const ggml_metalium_admission & admission,
    const ggml_tensor * tensor,
    ggml_metalium_ssm_scan_state_form form,
    uint64_t l1_budget_bytes,
    uint32_t cores,
    const char ** reason)
{
    const ggml_metalium_ssm_scan_fused_plan plan =
        ggml_metalium_ssm_scan_fused_takes(fused_switch, loop_switch, scan_switch, admission, tensor, form, l1_budget_bytes, cores);
    if (plan.refusal != nullptr) {
        *reason = plan.refusal;
        return false;
    }
    admission.mark_taken(ggml_metalium_ssm_scan_fused_path(plan.schedule));
    return true;
}

// ttnn::concat's tiled kernel needs whole tiles along the concat axis. A GGML axis 0 or 1 concat with a
// non-tile-multiple extent takes an untilize, row-major concat (plus a transpose pair on axis 0) and retilize fallback:
// the concat_untilize_fallback path, admitted with SSM_CONV where the conv consumes the concat on the device.
inline bool ggml_metalium_admits_tiled_concat(bool untilize_fallback_admitted, const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_CONCAT ||
        tensor->src[0] == nullptr || tensor->src[1] == nullptr) {
        return false;
    }
    if (untilize_fallback_admitted) {
        return true;
    }
    int32_t axis = 0;
    std::memcpy(&axis, tensor->op_params, sizeof(axis));
    if (axis < 0 || axis >= GGML_MAX_DIMS) {
        return false;
    }
    constexpr int64_t tile_side = 32;
    return axis >= 2 ||
        (tensor->src[0]->ne[axis] % tile_side == 0 && tensor->src[1]->ne[axis] % tile_side == 0);
}

// The GDN core: GATED_DELTA_NET (gated delta rule over q, k [S, H_k, T, B], v [S, H_v, T, B], log-space decay g [1 | S,
// H_v, T, B] (per value head, or per key column: the KDA gate), post-sigmoid beta [1, H_v, T, B] and state [S, S, H_v,
// B]; one F32 result [S * H_v, T * B + K * S * B]: output rows, then K state snapshots) and the q/k head L2_NORM that
// feeds it, under one switch (GGML_METALIUM_GDN). Two schedules (ggml_metalium_gdn_chunked), a graph property:
// * recurrent: the step from stock ops over the FLOAT32 state, token by token; any head width, either gate, any
//   snapshot count; one token is the decode step.
// * chunked: ttnn::transformer::chunk_gated_delta_rule for a multi-token node with the per-head gate, the head
//   zero-padded to GGML_METALIUM_GDN_CHUNK_HEAD_WIDTH, one core per (sequence, value head). At K snapshots it takes the
//   tokens up to the oldest and the recurrent step the last K - 1.
//
// A call is bounded by GGML_METALIUM_GDN_TOKENS_MAX: the chunked schedule splits a longer node into calls, the
// recurrent one refuses it. A multi-token node with the per-key gate over a store's gather runs on the CPU, so the
// recurrent schedule takes it over a plain state only.
//
// The chunk is 32 tokens, one tile (at 64 the per-chunk WY matrix is a 2x2 tile block whose inverse loses precision);
// tokens are padded to the chunk, so a trace replays the same.
constexpr int64_t GGML_METALIUM_GDN_CHUNK_TOKENS = 32;

// The longest call the device has run. A longer node takes the chunked schedule as calls of this many tokens; a longer
// recurrent node is refused and runs on the CPU with the store resident.
constexpr int64_t GGML_METALIUM_GDN_TOKENS_MAX = 512;

// The head width the chunk kernel runs correctly at: at S 64 the second half of every chunk and the state come out
// wrong, at S 32 the device hangs (the phased factory sizes the prep kernel's mask CB at 2 tiles, its reader reserves
// 3), so the chunked schedule runs the kernel at 128 only: a narrower head is zero-padded to it, a wider one runs
// recurrent.
constexpr int64_t GGML_METALIUM_GDN_CHUNK_HEAD_WIDTH = 128;

// The tokens of a GATED_DELTA_NET node the chunk kernel takes (multi-token, per-head gate, head within the kernel's
// width, value heads of one sequence inside the grid): all T at one snapshot; at K snapshots the T - K + 1 tokens up to
// the oldest, the last K - 1 take the recurrent step. 0: the recurrent schedule.
inline int64_t ggml_metalium_gdn_chunk_tokens(const ggml_tensor * tensor, int64_t head_cores)
{
    const ggml_tensor * v = tensor->src[2];
    int32_t snapshots = 0;
    std::memcpy(&snapshots, tensor->op_params, sizeof(snapshots));
    if (v->ne[2] <= 1 || tensor->src[3]->ne[0] != 1 || snapshots < 1 ||
        v->ne[0] > GGML_METALIUM_GDN_CHUNK_HEAD_WIDTH || v->ne[1] > head_cores) {
        return 0;
    }
    const int64_t prefix = v->ne[2] - snapshots + 1;
    return prefix > 1 ? prefix : 0;
}

inline bool ggml_metalium_gdn_chunked(const ggml_tensor * tensor, int64_t head_cores)
{
    return ggml_metalium_gdn_chunk_tokens(tensor, head_cores) > 0;
}

inline int64_t ggml_metalium_gdn_chunk_sequences(int64_t value_heads, int64_t sequences, int64_t head_cores)
{
    return std::min(sequences, head_cores / value_heads);
}

inline int64_t ggml_metalium_gdn_chunk_size()
{
    return GGML_METALIUM_GDN_CHUNK_TOKENS;
}

// The tokens of one chunk kernel call: the chunked schedule runs a node as calls of GGML_METALIUM_GDN_TOKENS_MAX tokens.
inline int64_t ggml_metalium_gdn_kernel_window(int64_t tokens)
{
    return std::min(GGML_METALIUM_GDN_TOKENS_MAX, tokens);
}

inline int64_t ggml_metalium_gdn_kernel_calls(int64_t tokens)
{
    if (tokens <= 1) {
        return 0;
    }
    const int64_t window = ggml_metalium_gdn_kernel_window(tokens);
    return (tokens + window - 1) / window;
}

using ggml_metalium_gdn_switch = ggml_metalium_arch_switch;

inline const char * ggml_metalium_gdn_refusal(ggml_metalium_gdn_switch switch_setting)
{
    return ggml_metalium_capability_on(switch_setting) ? nullptr : "the GDN core is switched off (GGML_METALIUM_GDN=0)";
}

// A node the contract takes is refused, naming why through `reason` when given: by the switch, past the token bound
// where it would take the recurrent schedule on `head_cores` cores (0: no grid known), over a host-placed store, or
// with several tokens and the per-key gate over a store's gather. Shape refusals carry none.
inline bool ggml_metalium_admits_gated_delta_net(
    ggml_metalium_gdn_switch gdn_switch,
    bool state_on_host_store,
    bool state_is_store_gather,
    const ggml_tensor * tensor,
    const char ** reason = nullptr,
    int64_t head_cores = 0)
{
    if (reason != nullptr) {
        *reason = nullptr;
    }
    if (tensor == nullptr || tensor->op != GGML_OP_GATED_DELTA_NET) {
        return false;
    }
    const ggml_tensor * q = tensor->src[0];
    const ggml_tensor * k = tensor->src[1];
    const ggml_tensor * v = tensor->src[2];
    const ggml_tensor * g = tensor->src[3];
    const ggml_tensor * beta = tensor->src[4];
    const ggml_tensor * state = tensor->src[5];
    for (const ggml_tensor * operand : { tensor, q, k, v, g, beta, state }) {
        if (operand == nullptr || operand->type != GGML_TYPE_F32) {
            return false;
        }
    }
    int32_t snapshots = 0;
    std::memcpy(&snapshots, tensor->op_params, sizeof(snapshots));
    const int64_t S = v->ne[0], H_v = v->ne[1], T = v->ne[2], B = v->ne[3], H_k = q->ne[1];
    const bool shapes = snapshots >= 1 && S >= 1 && T >= 1 && H_k >= 1 && H_v % H_k == 0 &&
        q->ne[0] == S && q->ne[2] == T && q->ne[3] == B &&
        k->ne[0] == S && k->ne[1] == H_k && k->ne[2] == T && k->ne[3] == B &&
        (g->ne[0] == 1 || g->ne[0] == S) && g->ne[1] == H_v && g->ne[2] == T && g->ne[3] == B &&
        beta->ne[0] == 1 && beta->ne[1] == H_v && beta->ne[2] == T && beta->ne[3] == B &&
        state->ne[0] == S && state->ne[1] == S && state->ne[2] == H_v && state->ne[3] == B &&
        tensor->ne[0] == S * H_v && tensor->ne[1] == T * B + snapshots * S * B && tensor->ne[2] == 1 &&
        tensor->ne[3] == 1;
    if (!shapes) {
        return false;
    }
    if (const char * refusal = ggml_metalium_gdn_refusal(gdn_switch)) {
        if (reason != nullptr) {
            *reason = refusal;
        }
        return false;
    }
    if (T > GGML_METALIUM_GDN_TOKENS_MAX && (head_cores == 0 || !ggml_metalium_gdn_chunked(tensor, head_cores))) {
        if (reason != nullptr) {
            *reason = "past the calibrated token bound of the recurrent schedule (GGML_METALIUM_GDN_TOKENS_MAX, 512 tokens)";
        }
        return false;
    }
    if (state_on_host_store) {
        if (reason != nullptr) {
            *reason = "a recurrent store the device does not hold (host-placed): the state would go up and its snapshots "
                      "back per layer and graph, where the CPU recurrence writes the store in place";
        }
        return false;
    }
    if (state_is_store_gather && T > 1 && g->ne[0] != 1) {
        if (reason != nullptr) {
            *reason = "several tokens with the per-key (KDA) gate, which no chunked device schedule takes: the CPU "
                      "recurrence runs the node over the resident store rather than the token-by-token step";
        }
        return false;
    }
    return true;
}

inline bool ggml_metalium_admits_gated_delta_net(
    ggml_metalium_gdn_switch gdn_switch,
    bool state_on_host_store,
    const ggml_tensor * tensor,
    const char ** reason = nullptr)
{
    return ggml_metalium_admits_gated_delta_net(gdn_switch, state_on_host_store, false, tensor, reason);
}

// The two views build_delta_net_fused takes of a GATED_DELTA_NET result: the output rows [0, T * B) at offset 0 and the
// state snapshots after them. The output rows leave in the F32 mapping (BF16) so FLOAT32 does not widen the residual
// stream into a BF16 KV cache; the state view keeps FLOAT32.
inline bool ggml_metalium_gdn_view_takes_output_rows(const ggml_tensor * result, const ggml_tensor * view)
{
    if (result == nullptr || view == nullptr || result->op != GGML_OP_GATED_DELTA_NET || view->view_src != result ||
            result->src[2] == nullptr) {
        return false;
    }
    const int64_t output_rows = result->src[2]->ne[2] * result->src[2]->ne[3];
    return view->view_offs + ggml_nbytes(view) <= (uint64_t) output_rows * result->nb[1];
}

struct ggml_metalium_held_rows {
    int64_t width = 0;
    int64_t rows = 0;
    int64_t rotation = 0;
};

inline ggml_metalium_held_rows ggml_metalium_gdn_held_layout(const ggml_tensor * result)
{
    const ggml_tensor * v = result->src[2];
    const int64_t S = v->ne[0];
    return {S, ggml_nelements(result) / S, v->ne[1] * v->ne[2] * v->ne[3]};
}

inline std::optional<int64_t> ggml_metalium_held_first_row(const ggml_metalium_held_rows & held, int64_t first, int64_t count)
{
    if (held.rows <= 0 || first < 0 || count <= 0 || first + count > held.rows) {
        return std::nullopt;
    }
    const int64_t row = (first + held.rows - held.rotation) % held.rows;
    return row + count <= held.rows ? std::optional<int64_t>(row) : std::nullopt;
}

inline bool ggml_metalium_admits_l2_norm(ggml_metalium_gdn_switch gdn_switch, const ggml_metalium_admission & admission)
{
    if (ggml_metalium_gdn_refusal(gdn_switch) == nullptr) {
        return true;
    }
    return ggml_metalium_arch_admits(admission, ggml_metalium_arch_path::l2_norm_without_gdn);
}

// The fused GDN step (gdn_step_fused.hpp): the one-token GATED_DELTA_NET node of one sequence and its q / k L2_NORM as
// one program over the state in place in the one-row recurrent store. GGML_METALIUM_GDN_FUSED is a tri-state switch
// nested under GGML_METALIUM_GDN: 1 the fused step wherever the core runs, 0 the composed step; calibrate aborts.
using ggml_metalium_gdn_fused_switch = ggml_metalium_arch_switch;

inline const char * ggml_metalium_gdn_fused_refusal(
    ggml_metalium_gdn_fused_switch fused_switch,
    ggml_metalium_gdn_switch gdn_switch,
    const ggml_metalium_admission & admission)
{
    if (ggml_metalium_gdn_refusal(gdn_switch) != nullptr) {
        return "the GDN core is switched off (GGML_METALIUM_GDN=0), and the fused step is a form of it";
    }
    switch (fused_switch) {
        case ggml_metalium_arch_switch::on:
            return nullptr;
        case ggml_metalium_arch_switch::off:
            return "the fused GDN step is switched off (GGML_METALIUM_GDN_FUSED=0)";
        case ggml_metalium_arch_switch::arch_default:
            return admission.admits(ggml_metalium_arch_path::gdn_fused_step)
                ? nullptr : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::gdn_fused_step);
    }
    return "unknown switch value";
}

constexpr int64_t GGML_METALIUM_GDN_FUSED_HEAD_WIDTH = 128;

struct ggml_metalium_gdn_step_fused_plan {
    const char * refusal = nullptr;
    uint32_t units = 0;
    uint32_t units_max = 0;
    uint32_t heads_max = 0;
    uint64_t l1_bytes = 0;
    uint64_t program_bytes = 0;   // the layer: the kernel config buffer its program takes
    bool kda = false;             // the step: g per key column (k_blocks g / decay rows a head)
};

inline uint32_t ggml_metalium_gdn_step_fused_heads_max(uint32_t units, uint32_t k_blocks)
{
    return units == 0 ? 0 : std::min(units, (units + k_blocks - 2) / k_blocks + 1);
}

inline uint32_t ggml_metalium_gdn_step_fused_value_tiles(uint32_t heads_max, uint32_t units_max, uint32_t head_width, bool kda = false)
{
    // per head q and k rows, g (one value, or head_width with the KDA gate) and beta; per unit 32 v values
    return static_cast<uint32_t>((static_cast<uint64_t>(heads_max) * (2 * static_cast<uint64_t>(head_width) + (kda ? head_width : 1) + 1) +
                                  32 * static_cast<uint64_t>(units_max) + 1023) / 1024);
}

inline uint32_t ggml_metalium_gdn_step_fused_page_tiles(uint32_t units, uint32_t k_blocks)
{
    return units * k_blocks + 1;
}

inline uint32_t ggml_metalium_gdn_step_fused_row_tiles(uint32_t heads_max, uint32_t units_max, uint32_t k_blocks)
{
    const uint64_t runs = 2 * static_cast<uint64_t>(heads_max) * k_blocks + units_max;
    return static_cast<uint32_t>((2 * runs * 64 + 64 + 4095) / 4096);
}

inline uint64_t ggml_metalium_gdn_step_fused_l1_bytes(uint32_t k_blocks, uint32_t heads_max, uint32_t units_max, bool kda = false)
{
    // the KDA gate: g and the decay k_blocks row tiles each instead of a column tile
    return (8 * static_cast<uint64_t>(k_blocks) + 14 + (kda ? 2 * (static_cast<uint64_t>(k_blocks) - 1) : 0) +
            ggml_metalium_gdn_step_fused_value_tiles(heads_max, units_max, 32 * k_blocks, kda) +
            ggml_metalium_gdn_step_fused_page_tiles(units_max, k_blocks) +
            ggml_metalium_gdn_step_fused_row_tiles(heads_max, units_max, k_blocks) +
            ggml_metalium_gdn_step_fused_page_tiles(1, k_blocks)) *
           ggml_metalium_ssm_scan_fused_tile_bytes;
}

// The plan of a GATED_DELTA_NET node the GDN core takes, against one core's L1 and the compute grid. The fused step
// runs one token of one sequence at one snapshot with the scalar gate (or, `kda`, the per-key-column gate) at the
// validated head width; other nodes keep the composed lowering. `snapshots_written`: the caller writes the snapshots
// itself, so several snapshots are no refusal.
inline ggml_metalium_gdn_step_fused_plan ggml_metalium_plan_gdn_step_fused(
    const ggml_tensor * tensor,
    uint64_t l1_budget_bytes,
    uint32_t cores,
    int64_t tokens_max = 1,
    bool snapshots_written = false,
    bool kda = false)
{
    ggml_metalium_gdn_step_fused_plan plan;
    const ggml_tensor * v = tensor->src[2];
    const int64_t S = v->ne[0], H_v = v->ne[1], T = v->ne[2], B = v->ne[3];
    int32_t snapshots = 0;
    std::memcpy(&snapshots, tensor->op_params, sizeof(snapshots));
    if (T > tokens_max && tokens_max == 1) {
        plan.refusal = "more than one token takes the chunked or the recurrent schedule, which the fused step does not cover";
    } else if (T > tokens_max) {
        plan.refusal = "more tokens than the fused layer runs one at a time (GGML_METALIUM_GDN_FUSED_LAYER_TOKENS) take the "
                       "chunked or the recurrent schedule";
    } else if (B != 1 || snapshots < 1 || (snapshots != 1 && !snapshots_written)) {
        plan.refusal = "several sequences or snapshots need the multi-row store, which is not in the fused step yet";
    } else if (tensor->src[3]->ne[0] != 1 && !(kda && tokens_max == 1 && tensor->src[3]->ne[0] == S)) {
        plan.refusal = kda ? "the per-key-column gate (KDA) runs in the one-token step alone"
                           : "the per-key-column gate (KDA) is not in the fused step";
    } else if (S != GGML_METALIUM_GDN_FUSED_HEAD_WIDTH) {
        plan.refusal = "a head width other than 128, the width the fused step has run";
    }
    if (plan.refusal != nullptr) {
        return plan;
    }
    const uint32_t k_blocks = static_cast<uint32_t>(S / 32);
    plan.kda = tensor->src[3]->ne[0] != 1;
    plan.units = static_cast<uint32_t>(H_v) * k_blocks;
    plan.units_max = ggml_metalium_ssm_scan_fused_units_max(plan.units, cores > 0 ? cores : 1);
    plan.heads_max = ggml_metalium_gdn_step_fused_heads_max(plan.units_max, k_blocks);
    plan.l1_bytes = ggml_metalium_gdn_step_fused_l1_bytes(k_blocks, plan.heads_max, plan.units_max, plan.kda);
    if (plan.l1_bytes > l1_budget_bytes) {
        plan.refusal = "the program's circular buffers exceed the L1 budget of one core";
    }
    return plan;
}

inline ggml_metalium_gdn_step_fused_plan ggml_metalium_gdn_step_fused_takes(
    ggml_metalium_gdn_fused_switch fused_switch,
    ggml_metalium_gdn_switch gdn_switch,
    const ggml_metalium_admission & admission,
    const ggml_tensor * tensor,
    uint64_t l1_budget_bytes,
    uint32_t cores)
{
    ggml_metalium_gdn_step_fused_plan plan;
    plan.refusal = ggml_metalium_gdn_fused_refusal(fused_switch, gdn_switch, admission);
    return plan.refusal != nullptr ? plan : ggml_metalium_plan_gdn_step_fused(tensor, l1_budget_bytes, cores);
}

inline bool ggml_metalium_admits_gdn_step_fused(
    ggml_metalium_gdn_fused_switch fused_switch,
    ggml_metalium_gdn_switch gdn_switch,
    const ggml_metalium_admission & admission,
    const ggml_tensor * tensor,
    uint64_t l1_budget_bytes,
    uint32_t cores,
    const char ** reason)
{
    const ggml_metalium_gdn_step_fused_plan plan =
        ggml_metalium_gdn_step_fused_takes(fused_switch, gdn_switch, admission, tensor, l1_budget_bytes, cores);
    if (plan.refusal != nullptr) {
        *reason = plan.refusal;
        return false;
    }
    admission.mark_taken(ggml_metalium_arch_path::gdn_fused_step);
    return true;
}

// The fused GDN layer (gdn_step_fused.hpp): the fused step plus the work around it between the layer's projections, as
// one program over both stores in place: conv window, gates, q / k L2_NORM, the step and the output gate rmsnorm(o) * w
// * silu(z). GGML_METALIUM_GDN_FUSED_LAYER is a tri-state switch under GGML_METALIUM_GDN_FUSED: 1 the layer wherever
// the fused step runs, 0 the fused step alone; calibrate aborts.
using ggml_metalium_gdn_fused_layer_switch = ggml_metalium_arch_switch;

inline const char * ggml_metalium_gdn_fused_layer_refusal(
    ggml_metalium_gdn_fused_layer_switch layer_switch,
    ggml_metalium_gdn_fused_switch fused_switch,
    ggml_metalium_gdn_switch gdn_switch,
    const ggml_metalium_admission & admission)
{
    if (ggml_metalium_gdn_fused_refusal(fused_switch, gdn_switch, admission) != nullptr) {
        return "the fused GDN step does not run on this device (GGML_METALIUM_GDN_FUSED), and the fused layer is a form of it";
    }
    switch (layer_switch) {
        case ggml_metalium_arch_switch::on:
            return nullptr;
        case ggml_metalium_arch_switch::off:
            return "the fused GDN layer is switched off (GGML_METALIUM_GDN_FUSED_LAYER=0)";
        case ggml_metalium_arch_switch::arch_default:
            return admission.admits(ggml_metalium_arch_path::gdn_fused_layer)
                ? nullptr : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::gdn_fused_layer);
    }
    return "unknown switch value";
}

constexpr int64_t GGML_METALIUM_GDN_FUSED_LAYER_TAPS = 4;

// The most tokens of one sequence the fused layer takes, running its one-token program over each in turn (a speculative
// verify batch, a short ubatch). GGML_METALIUM_GDN_FUSED_LAYER_TOKENS sets it (1 keeps one token); a value outside 1 to
// 32 aborts.
constexpr int64_t ggml_metalium_gdn_fused_layer_tokens_default = 8;
constexpr int64_t ggml_metalium_gdn_fused_layer_tokens_limit = 32;

// The reader's scratch of the fused layer, in bytes: per value head the gate scalars (one 64 B block each) and the 2 S
// / 32 q / k channel blocks of its key head with their new windows; per unit its v channel block, 32 z and 32 norm
// weights and its v block's new window. A channel block is 32 channels: x, conv kernel taps (faces 0 and 2 of its tile)
// and window (3 fold rows of the conv store); a new window is 96 FLOAT32.
constexpr uint64_t ggml_metalium_gdn_layer_fused_channel_block_bytes = 2 * 64 + 2 * 1024 + 6 * 64;
constexpr uint64_t ggml_metalium_gdn_layer_fused_window_bytes = 96 * 4;

inline uint64_t ggml_metalium_gdn_layer_fused_head_bytes(uint32_t k_blocks)
{
    return 4 * 64 + 2 * static_cast<uint64_t>(k_blocks) *
           (ggml_metalium_gdn_layer_fused_channel_block_bytes + ggml_metalium_gdn_layer_fused_window_bytes);
}

inline uint64_t ggml_metalium_gdn_layer_fused_unit_bytes()
{
    return ggml_metalium_gdn_layer_fused_channel_block_bytes + 4 * 64 + ggml_metalium_gdn_layer_fused_window_bytes;
}

inline uint32_t ggml_metalium_gdn_layer_fused_scratch_tiles(uint32_t k_blocks, uint32_t heads_max, uint32_t units_max)
{
    const uint64_t bytes = heads_max * ggml_metalium_gdn_layer_fused_head_bytes(k_blocks) +
                           units_max * ggml_metalium_gdn_layer_fused_unit_bytes();
    return static_cast<uint32_t>((bytes + ggml_metalium_ssm_scan_fused_tile_bytes - 1) / ggml_metalium_ssm_scan_fused_tile_bytes);
}

inline uint64_t ggml_metalium_gdn_layer_fused_l1_bytes(uint32_t k_blocks, uint32_t heads_max, uint32_t units_max)
{
    return (12 * static_cast<uint64_t>(k_blocks) + 28 + units_max +
            ggml_metalium_gdn_layer_fused_scratch_tiles(k_blocks, heads_max, units_max) +
            ggml_metalium_gdn_step_fused_page_tiles(units_max, k_blocks) + ggml_metalium_gdn_step_fused_page_tiles(1, k_blocks)) *
           ggml_metalium_ssm_scan_fused_tile_bytes;
}

constexpr uint32_t GGML_METALIUM_GDN_LAYER_LOOP_TOKENS = 8;

inline bool ggml_metalium_gdn_snapshot_rows_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_snapshot_rows, admission,
        "the fused GDN layer's snapshot rows are switched off (GGML_METALIUM_GDN_SNAPSHOT_ROWS=0)", reason);
}

inline bool ggml_metalium_gdn_dest_chain_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_dest_chain, admission,
        "the fused GDN layer's DEST chain is switched off (GGML_METALIUM_GDN_DEST_CHAIN=0)", reason);
}

inline bool ggml_metalium_gdn_reader_rows_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_reader_rows, admission,
        "the fused GDN layer's reader rows are switched off (GGML_METALIUM_GDN_READER_ROWS=0)", reason);
}

inline bool ggml_metalium_gdn_fast_feed_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_fast_feed, admission,
        "the fused GDN layer's fast feed is switched off (GGML_METALIUM_GDN_FAST_FEED=0)", reason);
}

inline bool ggml_metalium_gdn_lean_tail_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_lean_tail, admission,
        "the fused GDN layer's lean tail is switched off (GGML_METALIUM_GDN_LEAN_TAIL=0)", reason);
}

inline bool ggml_metalium_gdn_qk_relay_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_qk_relay, admission,
        "the fused GDN layer's qk relay is switched off (GGML_METALIUM_GDN_QK_RELAY=0)", reason);
}

inline bool ggml_metalium_gdn_lean_norm_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_lean_norm, admission,
        "the fused GDN layer's lean norm is switched off (GGML_METALIUM_GDN_LEAN_NORM=0)", reason);
}

inline bool ggml_metalium_gdn_unit_fused_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_unit_fused, admission,
        "the fused GDN layer's unit fused is switched off (GGML_METALIUM_GDN_UNIT_FUSED=0)", reason);
}

inline bool ggml_metalium_gdn_kda_step_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_kda_step, admission,
        "the fused GDN step's per-key-column gate is switched off (GGML_METALIUM_GDN_KDA_STEP=0)", reason);
}

// The kernel config ring of a Tensix core (tt-metal's ring of kernel binaries, runtime arguments, circular buffer configs
// and semaphores of the programs in flight) is the L1 between its base and the unreserved base; a program whose config does
// not fit beside the in-flight ones makes the dispatcher wait for them to drain before writing it. The fused GDN layer's
// program takes about the whole default ring on Blackhole (69 KiB), so each launch waited ~6.5 µs after the program before
// it. GGML_METALIUM_KERNEL_CONFIG_RING (path kernel_config_ring): open the device with a worker L1 size that leaves twice
// the default ring; allocatable L1 per core is that much smaller. Blackhole only: its default ring is 69 KiB.
constexpr uint64_t GGML_METALIUM_BLACKHOLE_KERNEL_CONFIG_RING = 2 * 69 * 1024;

inline bool ggml_metalium_kernel_config_ring_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::kernel_config_ring, admission,
        "the wider kernel config ring is switched off (GGML_METALIUM_KERNEL_CONFIG_RING=0)", reason);
}

// The worker L1 size the device opens with: tt-metal's default (0), or with the wider ring max_unreserved minus the ring
// (the unreserved base then sits the ring above the ring's base). Refused off Blackhole and where the ring does not fit.
inline uint64_t ggml_metalium_worker_l1_size(bool ring_on, bool blackhole, uint64_t max_worker_l1_unreserved)
{
    if (!ring_on || !blackhole || max_worker_l1_unreserved <= 2 * GGML_METALIUM_BLACKHOLE_KERNEL_CONFIG_RING) {
        return 0;
    }
    return max_worker_l1_unreserved - GGML_METALIUM_BLACKHOLE_KERNEL_CONFIG_RING;
}

inline const char * ggml_metalium_gdn_ab_merge_refusal(ggml_metalium_arch_switch switch_setting,
                                                       const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_ab_merge, admission,
        "the fused GDN layer's merged alpha / b projections are switched off (GGML_METALIUM_GDN_AB_MERGE=0)", &reason) ? nullptr : reason;
}

// alpha, b: MUL_MATs of one one-row activation (K whole tiles) over 2-D weight leaves of one type, H_v outputs each.
inline const char * ggml_metalium_gdn_ab_merge_shape_refusal(const ggml_tensor * alpha, const ggml_tensor * b, int64_t h_v)
{
    const ggml_tensor * x = alpha->src[1];
    if (x == nullptr || b->src[1] != x || x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || x->ne[0] % 32 != 0) {
        return "alpha and b are not projections of one one-row activation";
    }
    for (const ggml_tensor * w : {alpha->src[0], b->src[0]}) {
        if (w == nullptr || w->op != GGML_OP_NONE || w->view_src != nullptr || w->ne[0] != x->ne[0] || w->ne[1] != h_v ||
            w->ne[2] != 1 || w->ne[3] != 1) {
            return "a projection weight is not a 2-D [K, H_v] leaf";
        }
    }
    if (alpha->src[0]->type != b->src[0]->type) {
        return "the alpha and b weights differ in type";
    }
    return nullptr;
}

inline bool ggml_metalium_gdn_slot_copies_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_slot_copies, admission,
        "the fused GDN layer's slot copies are switched off (GGML_METALIUM_GDN_SLOT_COPIES=0)", reason);
}

inline uint64_t ggml_metalium_gdn_layer_loop_channel_block_bytes(uint32_t tokens)
{
    return 2 * 64 * static_cast<uint64_t>(tokens) + 2 * 1024 + 6 * 64;
}

inline uint64_t ggml_metalium_gdn_layer_loop_head_bytes(uint32_t k_blocks, uint32_t tokens, uint32_t windows)
{
    return (2 * static_cast<uint64_t>(tokens) + 2) * 64 +
           2 * static_cast<uint64_t>(k_blocks) *
               (ggml_metalium_gdn_layer_loop_channel_block_bytes(tokens) + windows * ggml_metalium_gdn_layer_fused_window_bytes);
}

inline uint64_t ggml_metalium_gdn_layer_loop_unit_bytes(uint32_t tokens, uint32_t windows)
{
    return ggml_metalium_gdn_layer_loop_channel_block_bytes(tokens) + (2 * static_cast<uint64_t>(tokens) + 2) * 64 +
           windows * ggml_metalium_gdn_layer_fused_window_bytes;
}

inline uint32_t ggml_metalium_gdn_layer_loop_reader_tiles(uint32_t k_blocks, uint32_t heads_max, uint32_t units_max, uint32_t tokens,
                                                          uint32_t windows)
{
    const uint64_t bytes = heads_max * ggml_metalium_gdn_layer_loop_head_bytes(k_blocks, tokens, windows) +
                           units_max * ggml_metalium_gdn_layer_loop_unit_bytes(tokens, windows);
    return static_cast<uint32_t>((bytes + ggml_metalium_ssm_scan_fused_tile_bytes - 1) / ggml_metalium_ssm_scan_fused_tile_bytes) +
           ggml_metalium_gdn_step_fused_page_tiles(units_max, k_blocks);
}

inline uint32_t ggml_metalium_gdn_layer_loop_mailbox_tiles(uint32_t k_blocks, uint32_t heads_max, uint32_t tokens)
{
    const uint64_t bytes = 64 * static_cast<uint64_t>(tokens) * heads_max * k_blocks;
    return static_cast<uint32_t>((bytes + ggml_metalium_ssm_scan_fused_tile_bytes - 1) / ggml_metalium_ssm_scan_fused_tile_bytes);
}

inline uint64_t ggml_metalium_gdn_layer_loop_l1_bytes(uint32_t k_blocks, uint32_t heads_max, uint32_t units_max, uint32_t tokens,
                                                      uint32_t windows)
{
    return (12 * static_cast<uint64_t>(k_blocks) + 26 + units_max + static_cast<uint64_t>(units_max) * k_blocks + 1 +
            ggml_metalium_gdn_step_fused_page_tiles(1, k_blocks) + ggml_metalium_gdn_layer_loop_mailbox_tiles(k_blocks, heads_max, tokens) +
            ggml_metalium_gdn_layer_loop_reader_tiles(k_blocks, heads_max, units_max, tokens, windows)) *
           ggml_metalium_ssm_scan_fused_tile_bytes;
}

inline const char * ggml_metalium_gdn_layer_loop_refusal(bool loop_switch, const ggml_metalium_gdn_step_fused_plan & plan,
                                                         uint32_t k_blocks, uint32_t tokens, uint32_t windows,
                                                         uint64_t l1_budget_bytes)
{
    if (!loop_switch) {
        return "the token loop is switched off (GGML_METALIUM_GDN_FUSED_LAYER_LOOP=0)";
    }
    if (tokens < 2 || tokens > GGML_METALIUM_GDN_LAYER_LOOP_TOKENS || windows < 1 || windows > tokens) {
        return "a token count outside the loop's 2 to 8";
    }
    if (ggml_metalium_gdn_layer_loop_l1_bytes(k_blocks, plan.heads_max, plan.units_max, tokens, windows) > l1_budget_bytes) {
        return "the loop's circular buffers exceed the L1 budget of one core";
    }
    return nullptr;
}

// The plan of a GDN layer around a GATED_DELTA_NET node over a conv of `taps` taps: the fused step's plan first, then
// the layer's refusals (another conv width, value heads not a multiple of the key heads), its L1 footprint and its
// program against one core's kernel config buffer (`program_bytes`, unchecked where none is given).
inline ggml_metalium_gdn_step_fused_plan ggml_metalium_plan_gdn_layer_fused(
    const ggml_tensor * tensor,
    int64_t taps,
    uint64_t l1_budget_bytes,
    uint32_t cores,
    uint64_t kernel_config_bytes = UINT64_MAX,
    uint64_t program_bytes = 0,
    int64_t tokens_max = ggml_metalium_gdn_fused_layer_tokens_default)
{
    ggml_metalium_gdn_step_fused_plan plan = ggml_metalium_plan_gdn_step_fused(tensor, UINT64_MAX, cores, tokens_max, true);
    if (plan.refusal != nullptr) {
        return plan;
    }
    if (taps != GGML_METALIUM_GDN_FUSED_LAYER_TAPS) {
        plan.refusal = "a conv of other than 4 taps, the width the fused layer has run";
        return plan;
    }
    if (tensor->src[2]->ne[1] % tensor->src[0]->ne[1] != 0) {
        plan.refusal = "value heads that are not a multiple of the key heads";
        return plan;
    }
    plan.l1_bytes = ggml_metalium_gdn_layer_fused_l1_bytes(static_cast<uint32_t>(tensor->src[2]->ne[0] / 32), plan.heads_max,
                                                           plan.units_max);
    plan.program_bytes = program_bytes;
    if (plan.l1_bytes > l1_budget_bytes) {
        plan.refusal = "the program's circular buffers exceed the L1 budget of one core";
    } else if (program_bytes > kernel_config_bytes) {
        plan.refusal = "the program's kernel binaries and arguments exceed the kernel config buffer of one core";
    }
    return plan;
}

inline ggml_metalium_gdn_step_fused_plan ggml_metalium_gdn_layer_fused_takes(
    ggml_metalium_gdn_fused_layer_switch layer_switch,
    ggml_metalium_gdn_fused_switch fused_switch,
    ggml_metalium_gdn_switch gdn_switch,
    const ggml_metalium_admission & admission,
    const ggml_tensor * tensor,
    int64_t taps,
    uint64_t l1_budget_bytes,
    uint32_t cores)
{
    ggml_metalium_gdn_step_fused_plan plan;
    plan.refusal = ggml_metalium_gdn_fused_layer_refusal(layer_switch, fused_switch, gdn_switch, admission);
    return plan.refusal != nullptr ? plan : ggml_metalium_plan_gdn_layer_fused(tensor, taps, l1_budget_bytes, cores);
}

inline bool ggml_metalium_admits_gdn_layer_fused(
    ggml_metalium_gdn_fused_layer_switch layer_switch,
    ggml_metalium_gdn_fused_switch fused_switch,
    ggml_metalium_gdn_switch gdn_switch,
    const ggml_metalium_admission & admission,
    const ggml_tensor * tensor,
    int64_t taps,
    uint64_t l1_budget_bytes,
    uint32_t cores,
    const char ** reason)
{
    const ggml_metalium_gdn_step_fused_plan plan = ggml_metalium_gdn_layer_fused_takes(
        layer_switch, fused_switch, gdn_switch, admission, tensor, taps, l1_budget_bytes, cores);
    if (plan.refusal != nullptr) {
        *reason = plan.refusal;
        return false;
    }
    admission.mark_taken(ggml_metalium_arch_path::gdn_fused_layer);
    return true;
}
