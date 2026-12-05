// SPDX-License-Identifier: MIT

#pragma once

#include "admission.hpp"
#include "config.hpp"
#include "decode_mask.hpp"
#include "ggml-backend.h"
#include "ggml.h"
#include "../ggml-impl.h"   // ggml_cgraph's members, read by the graph-footprint templates below
#include "kv-cache-plan.hpp"
#include "matmul-plan.hpp"
#include "readback-copy.hpp"
#include "row-block-view.hpp"
#include "swiglu-f32-propagation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// HiFi3 is tt-metal's pairing for the FP32 destination on Wormhole; LoFi and HiFi2 serve the block-float weight stores.
enum class ggml_metalium_matmul_fidelity : uint8_t {
    hifi4,
    hifi3,
    hifi2,
    lofi,
};

// A fidelity switch's value (GGML_METALIUM_BF4_MATMUL_FIDELITY, GGML_METALIUM_BF8_MATMUL_FIDELITY,
// GGML_METALIUM_SSM_SCAN_FUSED_FIDELITY): LoFi, HiFi2, HiFi3 or HiFi4.
constexpr const char * ggml_metalium_fidelity_values = "LoFi, HiFi2, HiFi3 or HiFi4";

inline std::optional<ggml_metalium_matmul_fidelity> ggml_metalium_parse_fidelity(std::string_view value)
{
    if (value == "LoFi") {
        return ggml_metalium_matmul_fidelity::lofi;
    }
    if (value == "HiFi2") {
        return ggml_metalium_matmul_fidelity::hifi2;
    }
    if (value == "HiFi3") {
        return ggml_metalium_matmul_fidelity::hifi3;
    }
    if (value == "HiFi4") {
        return ggml_metalium_matmul_fidelity::hifi4;
    }
    return std::nullopt;
}

inline const char * ggml_metalium_matmul_fidelity_name(ggml_metalium_matmul_fidelity fidelity)
{
    switch (fidelity) {
        case ggml_metalium_matmul_fidelity::hifi4: return "HiFi4";
        case ggml_metalium_matmul_fidelity::hifi3: return "HiFi3";
        case ggml_metalium_matmul_fidelity::hifi2: return "HiFi2";
        case ggml_metalium_matmul_fidelity::lofi:  return "LoFi";
    }
    return "?";
}

struct ggml_metalium_matmul_compute_policy {
    bool fp32_dest_acc_en;
    bool packer_l1_acc;
    ggml_metalium_matmul_fidelity fidelity;
};

// fp32_destination keeps FP32 partials across K blocks so the BFLOAT8_B error does not grow with K.
enum class ggml_metalium_bf8_matmul_accumulation {
    fp32_destination,
    bf16_destination,
};

enum class ggml_metalium_swiglu_matmul_boundary {
    ordinary,
    producer_f32,
    consumer_bf16,
};

// --- Mesh shape -------------------------------------------------------------------------------------------
// GGML_METALIUM_MESH_SHAPE is "<rows>x<cols>", the order of tt-metal's MeshShape(rows, cols); 1xN is a line of N chips.
struct ggml_metalium_mesh_shape {
    uint32_t rows;
    uint32_t cols;
};

inline std::optional<ggml_metalium_mesh_shape> ggml_metalium_parse_mesh_shape(std::string_view value)
{
    auto dim = [](std::string_view text, uint32_t & out) {
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), out);
        return error == std::errc() && end == text.data() + text.size() && out > 0;
    };
    const size_t x = value.find_first_of("xX");
    ggml_metalium_mesh_shape shape = {};
    if (x == std::string_view::npos || !dim(value.substr(0, x), shape.rows) || !dim(value.substr(x + 1), shape.cols)) {
        return std::nullopt;
    }
    return shape;
}

// Why `system` cannot open `shape`; nullptr when it can. tt-metal lays a line (a dim of 1) on a path through the system
// mesh, but opens a 2D shape that fits only rotated 90 degrees on the transposed chips.
inline const char * ggml_metalium_mesh_shape_refusal(ggml_metalium_mesh_shape shape, ggml_metalium_mesh_shape system)
{
    if (static_cast<uint64_t>(shape.rows) * shape.cols > static_cast<uint64_t>(system.rows) * system.cols) {
        return "it needs more chips than the system mesh has";
    }
    if (shape.rows == 1 || shape.cols == 1 || (shape.rows <= system.rows && shape.cols <= system.cols)) {
        return nullptr;
    }
    if (shape.cols <= system.rows && shape.rows <= system.cols) {
        return "it fits the system mesh only rotated 90 degrees";
    }
    return "it does not fit in the system mesh";
}

// --- Mesh axes and collectives ----------------------------------------------------------------------------
// Axis 0 runs down a column, axis 1 along a row: tt-metal's cluster_axis. A 1xN line is axis 1.

inline bool ggml_metalium_line_closes(
        ggml_metalium_mesh_shape system,
        const std::vector<int> & system_chips,
        const std::vector<int> & line_chips)
{
    if (line_chips.size() <= 2 || system_chips.size() != static_cast<size_t>(system.rows) * system.cols) {
        return false;
    }
    const auto first = std::find(system_chips.begin(), system_chips.end(), line_chips.front());
    const auto last = std::find(system_chips.begin(), system_chips.end(), line_chips.back());
    if (first == system_chips.end() || last == system_chips.end()) {
        return false;
    }
    const size_t a = static_cast<size_t>(first - system_chips.begin());
    const size_t b = static_cast<size_t>(last - system_chips.begin());
    const auto distance = [](size_t x, size_t y) { return x > y ? x - y : y - x; };
    return distance(a / system.cols, b / system.cols) + distance(a % system.cols, b % system.cols) == 1;
}

// A tensor's placement on one mesh axis: replicated on every chip, one slice of `dim` per chip, or one addend of a sum.
// A split's slices may repeat: `replicas` consecutive chips hold each one (KV heads fewer than the chips).
enum class ggml_metalium_axis_split_kind : uint8_t {
    replicated,
    split,
    partial,
};

struct ggml_metalium_axis_split {
    ggml_metalium_axis_split_kind kind = ggml_metalium_axis_split_kind::replicated;
    int32_t dim = -1;        // ttnn order (0..3), when split
    uint32_t replicas = 1;   // chips holding each slice, when split
    int64_t share = 0;       // padded split: extent per chip (0: even share); the last chips' tiles are zero padding
    bool operator==(const ggml_metalium_axis_split & other) const {
        return kind == other.kind && dim == other.dim && replicas == other.replicas && share == other.share;
    }
};

using ggml_metalium_split_state = std::array<ggml_metalium_axis_split, 2>;

enum class ggml_metalium_ccl_op : uint8_t {
    all_gather,
    reduce_scatter,
    all_reduce,
};

// GGML_METALIUM_TP_PARTIAL_SUM: BF16 (unset) sums BFLOAT16 addends with ttnn's collective; FP32_EXACT sums FLOAT32
// addends exactly (all_gather, then SFPU adds); FP32_FPU uses ttnn's collective, whose FPU keeps 10 mantissa bits. The
// FLOAT32 modes move twice the bytes: opt-in.
enum class ggml_metalium_partial_sum : uint8_t {
    bf16,
    fp32_exact,
    fp32_fpu,
};

inline const char * ggml_metalium_partial_sum_name(ggml_metalium_partial_sum mode)
{
    switch (mode) {
        case ggml_metalium_partial_sum::bf16:       return "BF16";
        case ggml_metalium_partial_sum::fp32_exact: return "FP32_EXACT";
        case ggml_metalium_partial_sum::fp32_fpu:   return "FP32_FPU";
    }
    return "unknown";
}

struct ggml_metalium_ccl_call {
    ggml_metalium_ccl_op op;
    uint32_t axis;
    int32_t dim;   // gathered or scattered, ttnn order (0..3); an all_reduce ignores it
    // how a reduce_scatter or all_reduce of FLOAT32 addends adds them (exact unless fp32_fpu); an all_gather ignores it
    ggml_metalium_partial_sum partial_sum = ggml_metalium_partial_sum::bf16;
};

inline const char * ggml_metalium_ccl_op_name(ggml_metalium_ccl_op op)
{
    switch (op) {
        case ggml_metalium_ccl_op::all_gather:     return "all_gather";
        case ggml_metalium_ccl_op::reduce_scatter: return "reduce_scatter";
        case ggml_metalium_ccl_op::all_reduce:     return "all_reduce";
    }
    return "unknown";
}

inline const char * ggml_metalium_ccl_refusal(
        const ggml_metalium_ccl_call & call,
        const ggml_metalium_split_state & input,
        ggml_metalium_mesh_shape mesh)
{
    if (call.axis > 1) {
        return "the axis is neither 0 (down a column) nor 1 (along a row)";
    }
    if ((call.axis == 0 ? mesh.rows : mesh.cols) < 2) {
        return "the axis has one chip";
    }
    const ggml_metalium_axis_split & on_axis = input[call.axis];
    if (call.op == ggml_metalium_ccl_op::all_reduce) {
        return on_axis.kind == ggml_metalium_axis_split_kind::partial ? nullptr : "the input is not a partial sum along the axis";
    }
    if (call.dim < 0 || call.dim > 3) {
        return "the dim is not one of the 4 of a ttnn tensor";
    }
    if (call.op == ggml_metalium_ccl_op::all_gather &&
        (on_axis.kind != ggml_metalium_axis_split_kind::split || on_axis.dim != call.dim)) {
        return "the input is not split on the gathered dim along the axis";
    }
    if (call.op == ggml_metalium_ccl_op::all_gather && on_axis.replicas != 1) {
        return "the input's slices repeat along the axis";
    }
    if (call.op == ggml_metalium_ccl_op::reduce_scatter && on_axis.kind != ggml_metalium_axis_split_kind::partial) {
        return "the input is not a partial sum along the axis";
    }
    const ggml_metalium_axis_split & other = input[1 - call.axis];
    if (other.kind == ggml_metalium_axis_split_kind::split && other.dim == call.dim) {
        return "the other axis splits the same dim";
    }
    return nullptr;
}

inline ggml_metalium_split_state ggml_metalium_ccl_result(const ggml_metalium_ccl_call & call, ggml_metalium_split_state state)
{
    state[call.axis] = call.op == ggml_metalium_ccl_op::reduce_scatter
        ? ggml_metalium_axis_split{ggml_metalium_axis_split_kind::split, call.dim}
        : ggml_metalium_axis_split{};
    return state;
}

// --- Path admission ---------------------------------------------------------------------------------------
// Paths whose verdict differs per architecture are ggml_metalium_arch_paths (admission.hpp), read through
// ggml_metalium_arch_admits.

// --- The switch families ----------------------------------------------------------------------------------
// Every GGML_METALIUM_<X> path switch (ggml_metalium_env_switch, config.hpp) is read once and resolved per device against
// its admission: on runs the path whatever it says, off never does; unset takes the device's verdict (the dense decode
// set's four for its members).

struct ggml_metalium_arch_default {
    bool on;
    const char * evidence;
};

inline ggml_metalium_arch_default ggml_metalium_arch_default_for(const ggml_metalium_admission & admission, ggml_metalium_arch_path path)
{
    return {ggml_metalium_arch_admits(admission, path), ggml_metalium_arch_evidence(admission, path)};
}

// Marks the path taken where it runs; a refusal names why.
inline bool ggml_metalium_arch_switch_admits(
        ggml_metalium_arch_switch switch_setting,
        ggml_metalium_arch_path path,
        const ggml_metalium_admission & admission,
        const char * off_reason,
        const char ** reason)
{
    switch (switch_setting) {
        case ggml_metalium_arch_switch::on:
            admission.mark_taken(path);
            return true;
        case ggml_metalium_arch_switch::off:
            *reason = off_reason;
            return false;
        case ggml_metalium_arch_switch::arch_default: {
            const ggml_metalium_arch_default verdict = ggml_metalium_arch_default_for(admission, path);
            if (!verdict.on) {
                *reason = verdict.evidence;
            }
            return verdict.on;
        }
    }
    *reason = "unknown switch value";
    return false;
}

inline bool ggml_metalium_arch_switch_on(
        ggml_metalium_arch_switch switch_setting,
        ggml_metalium_arch_path path,
        const ggml_metalium_admission & admission)
{
    return switch_setting == ggml_metalium_arch_switch::on ||
        (switch_setting == ggml_metalium_arch_switch::arch_default && admission.admits(path));
}

// Why `path` is not taken under `switch_setting`: `off_reason` where it is switched off, the verdict's evidence where it is
// unset and not admitted; nullptr where it is taken. Reads without marking.
inline const char * ggml_metalium_arch_switch_refusal(ggml_metalium_arch_switch switch_setting, ggml_metalium_arch_path path,
                                                      const ggml_metalium_admission & admission, const char * off_reason)
{
    if (switch_setting == ggml_metalium_arch_switch::off) {
        return off_reason;
    }
    return ggml_metalium_arch_switch_on(switch_setting, path, admission) ? nullptr : ggml_metalium_arch_evidence(admission, path);
}

// The dense decode set: the width-sharded RMS norm, the BFLOAT4_B and BFLOAT8_B stores' fidelities and the DRAM-sharded
// store. A member's unset default runs only where the device admits all four; a set switch decides its own member only.
// The DRAM-sharded store is skipped where decode_matmul_l1_blocks is refused.
constexpr std::array<ggml_metalium_arch_path, 4> GGML_METALIUM_DENSE_DECODE_PATHS{
    ggml_metalium_arch_path::rms_norm_sharded, ggml_metalium_arch_path::bf4_matmul_lofi,
    ggml_metalium_arch_path::bf8_matmul_hifi2, ggml_metalium_arch_path::decode_matmul_dram_sharded};

// The path that keeps `member`'s unset default off, or nullopt where all four run.
inline std::optional<ggml_metalium_arch_path> ggml_metalium_dense_decode_blocker(
        const ggml_metalium_admission & admission,
        ggml_metalium_arch_path member)
{
    if (!admission.admits(member)) {
        return member;
    }
    for (ggml_metalium_arch_path partner : GGML_METALIUM_DENSE_DECODE_PATHS) {
        const bool inert_store = partner == ggml_metalium_arch_path::decode_matmul_dram_sharded &&
            !admission.admits(ggml_metalium_arch_path::decode_matmul_l1_blocks);
        if (partner != member && !inert_store && !admission.admits(partner)) {
            return partner;
        }
    }
    return std::nullopt;
}

inline bool ggml_metalium_dense_decode_switch_on(
        ggml_metalium_arch_switch switch_setting,
        ggml_metalium_arch_path member,
        const ggml_metalium_admission & admission)
{
    return switch_setting == ggml_metalium_arch_switch::on ||
        (switch_setting == ggml_metalium_arch_switch::arch_default &&
         !ggml_metalium_dense_decode_blocker(admission, member).has_value());
}

inline bool ggml_metalium_dense_decode_switch_admits(
        ggml_metalium_arch_switch switch_setting,
        ggml_metalium_arch_path member,
        const ggml_metalium_admission & admission,
        const char * off_reason,
        const char ** reason)
{
    if (switch_setting != ggml_metalium_arch_switch::arch_default) {
        return ggml_metalium_arch_switch_admits(switch_setting, member, admission, off_reason, reason);
    }
    const std::optional<ggml_metalium_arch_path> blocker = ggml_metalium_dense_decode_blocker(admission, member);
    if (blocker.has_value()) {
        *reason = ggml_metalium_arch_evidence(admission, *blocker);
        return false;
    }
    admission.mark_taken(member);
    return true;
}

// A capability is a device lowering whose alternative is the CPU (SSM_SCAN, the GDN core, RWKV WKV7, the SSM_CONV
// chain): its switch only forces it off (0|false|no|off); unset, 1 and calibrate run it.
inline bool ggml_metalium_capability_on(ggml_metalium_arch_switch switch_setting)
{
    return switch_setting != ggml_metalium_arch_switch::off;
}
