// SPDX-License-Identifier: MIT

#pragma once

// A weight's tensor-parallel placement at upload, from its GGUF tensor-role name: a copy of llama's `-sm tensor` rules
// (llama_meta_device_get_split_state in src/llama-model.cpp); keep the two in sync. Per-architecture cases and the
// segments llama reads from hparams are not copied: those weights stay whole or split in one segment, and the planner
// refuses a graph that reads them otherwise.
// Differences: an expert stack splits inside every expert (whole experts per chip on the expert axis is the EP option),
// its down bias stays whole and is added once after the reduction, and shared experts split like the dense FFN.
// A split is an even share of whole 32-wide tiles per chip on one mesh axis, or a padded one where the chips do not
// divide the tiles (ttnn's mesh mapper takes equal shards), or none.
// Attention splits by whole heads: query heads evenly or not at all (padding would add a second layout to every per-head
// tensor and the cache); KV heads evenly, or one head per group of chips when the chips outnumber them. Without a head
// size the share is the even tile share, which the planner checks against the graph's reshape.
// A recurrent layer (ssm_a or ssm_conv1d) keeps its mixer whole (ssm_out split by rows, a partial sum), except a gated
// delta-net mixer whose key heads the chips divide: it splits by key head with llama's Qwen3.5 segments (value head h
// reads key head h % H_k), cutting q, k, each value block, the conv kernel, z and ssm_out's rows evenly. The gate
// projections and their per-head vectors stay whole.

#include "compute-policy.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <vector>

// Which roles split: the MLP slice only the FFN gate, up and down (dense, shared, and experts split inside each
// expert); every role of the table otherwise.
enum class ggml_metalium_tp_scope : uint8_t {
    mlp,
    all,
};

// How an expert stack splits: whole experts per chip on the expert axis, or every expert as llama splits it.
enum class ggml_metalium_tp_experts : uint8_t {
    ep,
    tp,
};

// How a gated delta-net mixer splits: by key head with its value blocks, or whole on every chip.
enum class ggml_metalium_tp_recurrent : uint8_t {
    heads,
    whole,
};

struct ggml_metalium_tp_policy {
    ggml_metalium_tp_scope scope         = ggml_metalium_tp_scope::mlp;
    ggml_metalium_tp_experts experts     = ggml_metalium_tp_experts::tp;
    ggml_metalium_tp_recurrent recurrent = ggml_metalium_tp_recurrent::heads;
    // a delta-net mixer split by key head: its per-value-head vectors (dt_bias, A) split in the value blocks at upload
    // instead of whole (the tp_gate_vectors path)
    bool gate_vectors = false;
    // a dense FFN projection's chip share padded with zero columns (rows for the down) to a tile count whose DRAM-sharded
    // store has whole bank shards 2 or more readers split (ggml_metalium_tp_bank_padded_tiles; the tp_bank_pad path):
    // the device's DRAM banks and its readers a bank, 0 when off
    uint32_t pad_banks = 0;
    uint32_t pad_readers = 0;
};

// GGML_METALIUM_TP unset on a mesh of `chips`: every role on more than one chip, none (nullopt) on one.
inline std::optional<ggml_metalium_tp_scope> ggml_metalium_tp_default_scope(uint64_t chips)
{
    return chips > 1 ? std::optional<ggml_metalium_tp_scope>(ggml_metalium_tp_scope::all) : std::nullopt;
}

// A role's split as llama names it: none, ggml axis 0 (an out-projection's input rows, a vector), axis 1 (an
// in-projection's output columns), or one addend per chip (a bias added after a row split).
enum class ggml_metalium_tp_axis : uint8_t {
    mirrored,
    axis_0,
    axis_1,
    partial,
};

// The pieces the split axis is cut in, each split evenly: the whole extent, two halves (a fused gate and up), or q, k
// and v (a fused QKV, its q as wide as its input).
enum class ggml_metalium_tp_segments : uint8_t {
    whole,
    halves,
    qkv,
};

// The heads a role's split axis counts: none, the query heads, the KV heads, or the query then the KV heads (a fused QKV).
enum class ggml_metalium_tp_head_kind : uint8_t {
    none,
    query,
    kv,
    qkv,
};

// A gated delta-net role's pieces when its mixer splits by key head: none (whole), the q, k and value blocks along the
// split axis (the qkv projection, the conv kernel: one per channel), or the value blocks (z, ssm_out's rows).
enum class ggml_metalium_tp_gdn_kind : uint8_t {
    none,
    qkv,
    conv,
    value,
    head,    // one value a value head (dt_bias, A): the value blocks of H_k values, under gate_vectors only
};

struct ggml_metalium_tp_role {
    std::string_view name;   // after "blk.<il>.", or a model-level tensor's whole name
    bool layer;
    ggml_metalium_tp_axis axis;
    ggml_metalium_tp_segments segments = ggml_metalium_tp_segments::whole;
    bool expert = false;     // an [..., n_expert] stack (its bias [n, n_expert])
    bool mlp    = false;     // a dense FFN projection of the MLP slice
    ggml_metalium_tp_head_kind heads = ggml_metalium_tp_head_kind::none;
    bool recurrent = false;  // a recurrent mixer's in-projection or per-head parameter: whole in a recurrent layer
    ggml_metalium_tp_gdn_kind gdn = ggml_metalium_tp_gdn_kind::none;   // its pieces in a mixer split by key head
};

// src/llama-model.cpp, llama_meta_device_get_split_state (the generic branch); every other weight is mirrored there:
// norms, the router ffn_gate_inp, attn_output.bias, ffn_down.bias. The shared experts and the tied LM head are ours.
inline constexpr std::array<ggml_metalium_tp_role, 38> ggml_metalium_tp_roles = { {
    { "attn_q.weight",           true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::query },
    { "attn_k.weight",           true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::kv },
    { "attn_v.weight",           true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::kv },
    { "attn_q.bias",             true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::query },
    { "attn_k.bias",             true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::kv },
    { "attn_v.bias",             true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::kv },
    { "attn_qkv.weight",         true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::qkv, false, false,
      ggml_metalium_tp_head_kind::qkv, true, ggml_metalium_tp_gdn_kind::qkv },
    { "attn_q_norm.weight",      true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::query },   // per head; a vector stays whole
    { "attn_k_norm.weight",      true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::kv },
    { "attn_sinks.weight",       true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::query },
    { "attn_output.weight",      true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::query },
    { "attn_gate.weight",        true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::query, true,
      ggml_metalium_tp_gdn_kind::value },
    { "ssm_dt.bias",             true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::none, true,
      ggml_metalium_tp_gdn_kind::head },
    { "ssm_a",                   true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::none, true,
      ggml_metalium_tp_gdn_kind::head },
    { "ssm_alpha.weight",        true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::none, true },
    { "ssm_beta.weight",         true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::none, true },
    { "ssm_ba.weight",           true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::none, true },
    { "ssm_conv1d.weight",       true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::none, true,
      ggml_metalium_tp_gdn_kind::conv },
    { "ssm_out.weight",          true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, false, false, ggml_metalium_tp_head_kind::none, false,
      ggml_metalium_tp_gdn_kind::value },
    { "ffn_gate.weight",         true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, true },
    { "ffn_up.weight",           true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, true },
    { "ffn_down.weight",         true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, false, true },
    { "ffn_gate.bias",           true,  ggml_metalium_tp_axis::axis_0 },
    { "ffn_up.bias",             true,  ggml_metalium_tp_axis::axis_0 },
    { "ffn_gate_up.weight",      true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::halves },
    { "ffn_gate_shexp.weight",   true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, true },
    { "ffn_up_shexp.weight",     true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, false, true },
    { "ffn_down_shexp.weight",   true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, false, true },
    { "ffn_gate_exps.weight",    true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, true },
    { "ffn_up_exps.weight",      true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::whole, true },
    { "ffn_down_exps.weight",    true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, true },
    { "ffn_gate_up_exps.weight", true,  ggml_metalium_tp_axis::axis_1, ggml_metalium_tp_segments::halves, true },
    { "ffn_gate_exps.bias",      true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, true },
    { "ffn_up_exps.bias",        true,  ggml_metalium_tp_axis::axis_0, ggml_metalium_tp_segments::whole, true },
    { "ffn_down_exps.bias",      true,  ggml_metalium_tp_axis::partial, ggml_metalium_tp_segments::whole, true },
    { "output.weight",           false, ggml_metalium_tp_axis::axis_1 },
    // an LM head tied to the embeddings (Gemma): llama loads it as a duplicate of token_embd.weight in the output layer;
    // the input embedding it duplicates sits on the CPU
    { "token_embd.weight",       false, ggml_metalium_tp_axis::axis_1 },
    { "output.bias",             false, ggml_metalium_tp_axis::axis_0 },
} };

// A weight's placement at upload: its split state, and for a split one the pieces of the split ggml axis, in order,
// each split alike over the axis's chips (a chip holds its slice of every piece, joined in piece order).
struct ggml_metalium_tp_upload {
    ggml_metalium_split_state state{};
    std::vector<int64_t> segments;
    // the weight's programs write BFLOAT16 whatever dtype a result asks for (a GGUF store): no partial of a MUL_MAT_ID
    // over it is carried past its matmul (not part of the placement, so not compared)
    bool bf16_products = false;
    bool operator==(const ggml_metalium_tp_upload & other) const {
        return state == other.state && segments == other.segments;
    }
};

// A split root's placement as the plan of a graph that writes it gave it: a KV root by head, or a recurrent store (each
// row its chip's slice of every piece). Every later plan of a graph that reads the root takes it.
struct ggml_metalium_tp_root {
    ggml_metalium_split_state state{};
    std::vector<int64_t> pieces;   // the split axis's pieces; empty: one
    bool store = false;
    bool operator==(const ggml_metalium_tp_root & other) const {
        return state == other.state && pieces == other.pieces && store == other.store;
    }
};

// The role of `name`: "blk.<il>.<role>" or a model-level name; nullptr when the table has none (mirrored).
inline const ggml_metalium_tp_role * ggml_metalium_tp_find_role(std::string_view name)
{
    bool layer = false;
    if (name.substr(0, 4) == "blk.") {
        const size_t dot = name.find('.', 4);
        if (dot == std::string_view::npos || dot == 4 ||
            name.substr(4, dot - 4).find_first_not_of("0123456789") != std::string_view::npos) {
            return nullptr;
        }
        name.remove_prefix(dot + 1);
        layer = true;
    }
    for (const ggml_metalium_tp_role & role : ggml_metalium_tp_roles) {
        if (role.layer == layer && role.name == name) {
            return &role;
        }
    }
    return nullptr;
}

// One layer's attention heads (llama's hparams n_embd_head_k, n_head, n_head_kv; 0 when not known), whether it holds
// a recurrent state, and a gated delta-net mixer's key and value heads and head width (ssm_n_group, ssm_dt_rank,
// ssm_d_state; 0 for any other mixer), as its tensors show them.
struct ggml_metalium_tp_heads {
    int64_t head_dim = 0;
    int64_t n_head   = 0;
    int64_t n_kv     = 0;
    bool recurrent   = false;
    int64_t key_heads   = 0;
    int64_t value_heads = 0;
    int64_t state_dim   = 0;
    bool operator==(const ggml_metalium_tp_heads & other) const {
        return head_dim == other.head_dim && n_head == other.n_head && n_kv == other.n_kv && recurrent == other.recurrent &&
               key_heads == other.key_heads && value_heads == other.value_heads && state_dim == other.state_dim;
    }
};

// The heads of one layer whose tensor of each role `ne_of` gives (its ne, nullptr when the layer has none): the head
// size from a q or k norm narrower than its projection (one [head_dim] vector or [head_dim, heads]), else from
// attn_sinks' one value per query head; the counts from the projections' widths (a fused QKV's q as wide as its input);
// recurrent with an ssm_a or ssm_conv1d; a gated delta-net mixer from attn_qkv [q k v], attn_gate (z, one head width a
// value head), ssm_a (one value a value head), a conv kernel over every qkv channel and the gate projections ssm_alpha
// and ssm_beta apart (Qwen3-Next's fused ssm_ba repeats each key head over adjacent value heads, another order: its
// mixer stays whole). nullopt when neither is known (no tensor names the head size, or a width is not whole heads, and
// no recurrent state).
inline std::optional<ggml_metalium_tp_heads> ggml_metalium_tp_layer_heads(
        const std::function<const int64_t *(std::string_view role)> & ne_of)
{
    int64_t wq = 0, wk = 0;
    if (const int64_t * q = ne_of("attn_q.weight"), * k = ne_of("attn_k.weight"); q != nullptr && k != nullptr) {
        wq = q[1];
        wk = k[1];
    } else if (const int64_t * qkv = ne_of("attn_qkv.weight"); qkv != nullptr) {
        wq = qkv[0];
        wk = (qkv[1] - qkv[0]) / 2;
    }
    int64_t head_dim = 0;
    for (const auto & [role, width] : { std::pair<std::string_view, int64_t>{ "attn_q_norm.weight", wq }, { "attn_k_norm.weight", wk } }) {
        const int64_t * norm = ne_of(role);
        if (head_dim == 0 && norm != nullptr && norm[0] < width) {
            head_dim = norm[0];
        }
    }
    if (const int64_t * sinks = ne_of("attn_sinks.weight"); head_dim == 0 && sinks != nullptr && sinks[0] > 0 && wq % sinks[0] == 0) {
        head_dim = wq / sinks[0];
    }
    const bool recurrent = ne_of("ssm_a") != nullptr || ne_of("ssm_conv1d.weight") != nullptr;
    ggml_metalium_tp_heads gdn{ 0, 0, 0, true };
    const int64_t * qkv = ne_of("attn_qkv.weight"), * z = ne_of("attn_gate.weight"), * a = ne_of("ssm_a"),
                  * conv = ne_of("ssm_conv1d.weight");
    if (qkv != nullptr && z != nullptr && a != nullptr && conv != nullptr && ne_of("ssm_alpha.weight") != nullptr &&
        ne_of("ssm_beta.weight") != nullptr && ne_of("ssm_ba.weight") == nullptr && a[0] > 0 && z[1] % a[0] == 0 &&
        conv[1] == qkv[1]) {
        const int64_t d = z[1] / a[0], keys = qkv[1] - z[1];
        if (d > 0 && keys > 0 && keys % (2 * d) == 0 && a[0] % (keys / (2 * d)) == 0) {
            gdn.key_heads   = keys / (2 * d);
            gdn.value_heads = a[0];
            gdn.state_dim   = d;
        }
    }
    if (head_dim <= 0 || wq <= 0 || wk <= 0 || wq % head_dim != 0 || wk % head_dim != 0) {
        return recurrent ? std::optional(gdn) : std::nullopt;
    }
    return ggml_metalium_tp_heads{ head_dim, wq / head_dim, wk / head_dim, recurrent };
}

// The heads of the layer of weight `name` (a role that counts heads or a recurrent one, "blk.<il>.<role>"), from that
// layer's tensors among `tensors`, a range of `const ggml_tensor *` (a weight buffer's at upload, a graph's leaves at
// planning, whatever buffer they sit on); nullopt for any other weight, or when they show none.
template <typename Tensors>
inline std::optional<ggml_metalium_tp_heads> ggml_metalium_tp_weight_heads(std::string_view name, const Tensors & tensors)
{
    const ggml_metalium_tp_role * role = ggml_metalium_tp_find_role(name);
    if (role == nullptr || !role->layer ||
        (role->heads == ggml_metalium_tp_head_kind::none && !role->recurrent && role->gdn == ggml_metalium_tp_gdn_kind::none)) {
        return std::nullopt;
    }
    const std::string_view prefix = name.substr(0, name.find('.', 4) + 1);
    return ggml_metalium_tp_layer_heads([&](std::string_view r) -> const int64_t * {
        for (const ggml_tensor * t : tensors) {
            const std::string_view other = t->name;
            if (other.size() == prefix.size() + r.size() && other.starts_with(prefix) && other.ends_with(r)) {
                return t->ne;
            }
        }
        return nullptr;
    });
}

// How `heads` heads split over `chips`: the chips holding each slice (1: an even share; chips / heads: one head each,
// replicated KV heads), or 0 when neither divides.
inline uint32_t ggml_metalium_tp_head_replicas(int64_t heads, int64_t chips)
{
    return heads % chips == 0 ? 1u : chips % heads == 0 ? static_cast<uint32_t>(chips / heads) : 0u;
}

// Whether a layer's gated delta-net mixer (`heads`' key and value heads) splits by key head over `chips`: under the
// policy, each chip an even share of the key heads, and a key block's share whole tiles. Each chip then runs the
// mixer on its key heads and their value heads (llama's Qwen3.5 segments).
inline bool ggml_metalium_tp_gdn_split(const ggml_metalium_tp_heads & heads, int64_t chips, ggml_metalium_tp_policy policy)
{
    return policy.recurrent == ggml_metalium_tp_recurrent::heads && heads.recurrent && heads.key_heads > 0 &&
           heads.value_heads % heads.key_heads == 0 && heads.key_heads % chips == 0 &&
           (heads.key_heads * heads.state_dim / chips) % ggml_metalium_tile_side == 0;
}

// The placement of a leaf named `name` with `ne` on `mesh` under `policy`, `heads` its layer's heads (nullptr: not
// known). A split takes the mesh's one axis of several chips (a 2-D mesh or one chip keeps everything whole). A row or
// column split needs every piece of the split axis to be whole 32-wide tiles per chip, or padded to them (equal pieces
// of at least one tile a chip, no head axis), and for a weight matrix its other axis whole tiles; an expert axis needs
// whole experts per chip; a head axis whole heads per chip (query heads an even share, KV heads an even share or one
// each); an expert or FFN bias splits as its matrix. A recurrent layer's mixer roles stay whole, unless its gated
// delta-net mixer splits by key head (ggml_metalium_tp_gdn_split). Anything else stays whole.
inline ggml_metalium_tp_upload ggml_metalium_tp_upload_placement(
        std::string_view name, const int64_t * ne, ggml_metalium_mesh_shape mesh, ggml_metalium_tp_policy policy,
        const ggml_metalium_tp_heads * heads = nullptr)
{
    ggml_metalium_tp_upload upload;
    const ggml_metalium_tp_role * role = ggml_metalium_tp_find_role(name);
    if (role == nullptr || role->axis == ggml_metalium_tp_axis::mirrored || (mesh.rows > 1 && mesh.cols > 1) ||
        (policy.scope == ggml_metalium_tp_scope::mlp && !role->mlp &&
         !(role->expert && policy.experts == ggml_metalium_tp_experts::tp))) {
        return upload;
    }
    const uint32_t axis  = mesh.rows > 1 ? 0 : 1;
    const int64_t  chips = std::max(mesh.rows, mesh.cols);
    if (chips < 2) {
        return upload;
    }
    const bool bias = name.size() > 5 && name.substr(name.size() - 5) == ".bias";
    if (role->expert && policy.experts == ggml_metalium_tp_experts::ep) {
        const int dim = bias ? 1 : 2;   // ggml's expert axis
        if (ne[dim] % chips == 0) {
            upload.state[axis] = { ggml_metalium_axis_split_kind::split, 3 - dim };
            upload.segments = { ne[dim] };
        }
        return upload;
    }
    if (role->axis == ggml_metalium_tp_axis::partial) {
        return upload;   // added once, after the reduction of the row-split result it is added to
    }
    const bool by_key_head = heads != nullptr && role->gdn != ggml_metalium_tp_gdn_kind::none &&
                             (role->gdn != ggml_metalium_tp_gdn_kind::head || policy.gate_vectors) &&
                             ggml_metalium_tp_gdn_split(*heads, chips, policy);
    if (heads != nullptr && heads->recurrent && role->recurrent && !by_key_head) {
        return upload;
    }
    const int dim = role->axis == ggml_metalium_tp_axis::axis_0 ? 0 : 1;
    const int64_t extent = ne[dim];
    if (by_key_head) {
        // the q and k blocks (qkv, conv) and the H_v / H_k value blocks, each one key head's width per key head
        const bool per_head = role->gdn == ggml_metalium_tp_gdn_kind::head;
        const int64_t block = heads->key_heads * (per_head ? 1 : heads->state_dim);
        upload.segments.assign(static_cast<size_t>(heads->value_heads / heads->key_heads) +
                               (role->gdn == ggml_metalium_tp_gdn_kind::value || per_head ? 0 : 2), block);
        if (block * static_cast<int64_t>(upload.segments.size()) != extent) {
            return {};
        }
    }
    switch (by_key_head ? ggml_metalium_tp_segments::whole : role->segments) {
        case ggml_metalium_tp_segments::whole:
            if (!by_key_head) {
                upload.segments = { extent };
            }
            break;
        case ggml_metalium_tp_segments::halves:
            upload.segments = { extent / 2, extent / 2 };
            break;
        case ggml_metalium_tp_segments::qkv:
            upload.segments = { ne[0], (extent - ne[0]) / 2, (extent - ne[0]) / 2 };
            break;
    }
    // a head axis: the layer's attention splits only where its query heads take even shares (else every head role
    // stays whole); the KV heads' replicas, which a fused QKV cannot take
    uint32_t replicas = 1;
    if (heads != nullptr && heads->head_dim > 0 && role->heads != ggml_metalium_tp_head_kind::none && !by_key_head) {
        const uint32_t query = ggml_metalium_tp_head_replicas(heads->n_head, chips);
        const uint32_t kv    = ggml_metalium_tp_head_replicas(heads->n_kv, chips);
        if (query != 1 || kv == 0 || (role->heads == ggml_metalium_tp_head_kind::qkv && kv != 1)) {
            return {};
        }
        replicas = role->heads == ggml_metalium_tp_head_kind::kv ? kv : 1;
        if (replicas == chips) {
            return {};   // one KV head: every chip holds it whole
        }
    }
    const int64_t shards = chips / replicas;
    const bool matrix = !bias && ne[1] > 1;
    // a width whose tiles the chips do not divide (the LM head's vocab, an FFN's or an expert's width and its bias) takes
    // a padded split: each chip the same whole tiles of every piece, the last chips' cut short and zero-padded; a
    // head axis or a recurrent mixer's stays whole, and so does a piece of fewer tiles than chips
    const bool paddable = replicas == 1 && !by_key_head && role->heads == ggml_metalium_tp_head_kind::none && !role->recurrent &&
                          role->gdn == ggml_metalium_tp_gdn_kind::none &&
                          (role->layer || (role->axis == ggml_metalium_tp_axis::axis_1 && matrix));
    const int64_t tiles = shards * ggml_metalium_tile_side;
    const int64_t share = matrix || role->expert || (paddable && role->layer) ? tiles : shards;
    if (!role->layer && bias && ne[0] % tiles != 0) {
        return {};
    }
    int64_t padded = 0;
    int64_t sum = 0;
    for (int64_t piece : upload.segments) {
        sum += piece;
        if (piece <= 0) {
            return {};
        }
        padded += (piece + tiles - 1) / tiles * ggml_metalium_tile_side;
    }
    if (std::all_of(upload.segments.begin(), upload.segments.end(), [&](int64_t piece) { return piece % share == 0; })) {
        padded = 0;
    } else if (!paddable || std::any_of(upload.segments.begin(), upload.segments.end(), [&](int64_t piece) {
                   return piece < tiles || piece != upload.segments.front();
               })) {
        return {};
    }
    // a conv kernel's taps are no tiled width
    if (sum != extent || (matrix && role->gdn != ggml_metalium_tp_gdn_kind::conv && ne[1 - dim] % ggml_metalium_tile_side != 0)) {
        return {};
    }
    // bank_pad: a dense FFN projection's one-piece share padded to whole, reader-split bank shards (the gate and up by
    // columns, the down by rows alike, from the same width); never to the whole width or wider (a narrow shared expert's
    // share), which a chip's store would hold as the whole weight
    if (policy.pad_banks > 0 && role->mlp && !role->expert && replicas == 1 && upload.segments.size() == 1) {
        const int64_t chip_tiles = (padded > 0 ? padded : extent / shards) / ggml_metalium_tile_side;
        const int64_t padded_tiles = ggml_metalium_tp_bank_padded_tiles(chip_tiles, policy.pad_banks, policy.pad_readers);
        if (padded_tiles > chip_tiles && padded_tiles * ggml_metalium_tile_side < extent) {
            padded = padded_tiles * ggml_metalium_tile_side;
        }
    }
    upload.state[axis] = { ggml_metalium_axis_split_kind::split, 3 - dim, replicas, padded };
    return upload;
}
