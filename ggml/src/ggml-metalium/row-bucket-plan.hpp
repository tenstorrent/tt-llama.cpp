// SPDX-License-Identifier: MIT

#pragma once

// GGML_METALIUM_ROW_BUCKET: a prefill graph of R tokens runs as its clone at B = 32 * ceil(R / 32) rows (the shadow), so
// every R of a bucket compiles, caches and traces one graph. The token axis is found by lineage from the inputs that carry
// it by role (the K/V write ids, the attention mask, the RoPE positions, the token ids and the embedding input), never by
// a dim equal to R, and followed node by node through ops whose rows are independent; any other op, a reduction along the
// axis, or an output that carries it makes the graph ineligible. Pad rows repeat the last real row (its token, position,
// mask row and K/V cell), so a pad's K/V write rewrites that cell with the same bytes. The shadow is keyed by the graph's
// structure with R as a symbol, plus B, and is the same tensors for every R of the bucket.
// ggml and the policy headers only, so the no-device test plans the graphs it builds.

#include "placement-plan.hpp"

#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// The rows a graph of `rows` tokens runs at: whole tiles.
inline int64_t ggml_metalium_row_bucket(int64_t rows)
{
    return (rows + 31) / 32 * 32;
}

// GGML_METALIUM_KV_BUCKET: the K/V cells a shadow's attention reads for n_kv cells: whole steps of `fine` up to
// `fine_limit`, whole steps of `coarse` past it (llama's n_kv is already whole 256-cell steps). Fixed steps, not powers of
// two, so the extra cells stay a bounded share at long context. 512 below 4096: on Qwen3-8B and Qwen3-30B-A3B its warm
// pp128 / pp512 / pp2048 and tg128 at depth 0 and 512 stayed within 1 % of 256, and 1024 lost 12 % at pp2048.
// With `decode` (GGML_METALIUM_KV_BUCKET_DECODE, on unless 0) a one-token graph also runs as a shadow: at its own row
// (B = R = 1), only its K/V cells bucketed, so its trace key holds across llama's 256-cell n_kv steps within a bucket.
struct ggml_metalium_kv_steps {
    int64_t fine = 512;
    int64_t fine_limit = 4096;
    int64_t coarse = 1024;
    bool decode = false;
};

inline int64_t ggml_metalium_kv_bucket(int64_t cells, const ggml_metalium_kv_steps & steps)
{
    const int64_t step = cells <= steps.fine_limit ? steps.fine : steps.coarse;
    return (cells + step - 1) / step * step;
}

// GGML_METALIUM_ROW_BUCKET_WARMUP: a plan at a given bucket and K/V cells instead of the graph's own (the warm-up sweep
// runs a short graph at every bucket a first-turn prompt reaches). The cost rule for small expert graphs does not apply:
// the sweep's results are not kept.
struct ggml_metalium_row_bucket_at {
    int64_t bucket = 0;      // B, a whole tile at least the graph's own bucket, or 1: the graph's last row alone (a decode's shape)
    int64_t kv_bucket = 0;   // the cells the shadow's attention reads (0: the K/V steps' bucket of the graph's own cells)
};

// The (B, K/V cells) keys of a first-turn prompt of up to `rows` tokens: B every 32 rows, its cells llama's n_kv of a
// prompt in that bucket (whole 256-cell steps) in the K/V steps (none when `kv_steps` is null).
inline std::vector<ggml_metalium_row_bucket_at> ggml_metalium_row_bucket_first_turn(int64_t rows, const ggml_metalium_kv_steps * kv_steps)
{
    std::vector<ggml_metalium_row_bucket_at> at;
    for (int64_t B = 32; B <= rows; B += 32) {
        at.push_back({ B, kv_steps != nullptr ? ggml_metalium_kv_bucket((B + 255) / 256 * 256, *kv_steps) : 0 });
    }
    return at;
}

// The 1-row (decode-shaped) keys of the decode warm-up: K/V cells every 256 up to `cells`.
inline std::vector<ggml_metalium_row_bucket_at> ggml_metalium_row_bucket_decode_steps(int64_t cells)
{
    std::vector<ggml_metalium_row_bucket_at> at;
    for (int64_t c = 256; c <= cells; c += 256) {
        at.push_back({ 1, c });
    }
    return at;
}

// A leaf whose storage outlives the graph (weights, K/V roots, recurrent stores): the shadow reads it as is.
using ggml_metalium_row_bucket_persistent = std::function<bool(const ggml_tensor *)>;

// The embedding rows the first layer reads, a row per token at ne[1], by llama's names (build_inp_embd): its input
// ("inp_embd"), its selected rows ("embd"), the scaled rows a model renames ("inp_scaled", Gemma) and the per-token
// scale ("inp_scale_rows"), or the scheduler's copy of any ("<backend>#<name>#<n>").
inline bool ggml_metalium_row_bucket_named(const ggml_tensor * leaf, std::string_view role)
{
    const std::string_view name = leaf->name;
    const size_t at = name.find(role);
    return name == role || (at != std::string_view::npos && at > 0 && name[at - 1] == '#' && name.size() > at + role.size() &&
                            name[at + role.size()] == '#');
}

inline bool ggml_metalium_row_bucket_embedding_input(const ggml_tensor * leaf)
{
    for (const std::string_view role : { "inp_embd", "embd", "inp_scaled", "inp_scale_rows" }) {
        if (ggml_metalium_row_bucket_named(leaf, role)) {
            return true;
        }
    }
    return false;
}

struct ggml_metalium_row_bucket_plan {
    const char * refusal = nullptr;          // why the graph runs as it is; nullptr when it is eligible
    const ggml_tensor * refused_at = nullptr;
    int64_t rows = 0;                         // R
    int64_t bucket = 0;                       // B
    std::unordered_map<const ggml_tensor *, int> axis;   // each tensor carrying the token axis: its dim
    std::vector<ggml_tensor *> inputs;        // the non-persistent leaves, in the order the nodes first read them
    // views of a persistent root made outside the split (llama's recurrent state views end the split before; the scheduler
    // starts a split at its first computed node): the shadow makes its own view of the root, as the graph's views change per build
    std::vector<ggml_tensor *> outside_views;
    std::vector<ggml_tensor *> outputs;       // the nodes read after the pass: flagged outputs and those read outside
    // GGML_METALIUM_KV_BUCKET: per attention mask (gemma's iSWA has two) its n_kv, the cells the shadow reads instead and
    // the most any shadow of its caches can read (none: n_kv kept); each tensor carrying a cell axis (the masks, the K/V
    // views of the caches and their permutes): its dim and mask
    struct kv_group {
        const ggml_tensor * mask;
        int64_t cells;
        int64_t bucket;
        int64_t limit;
    };
    std::vector<kv_group> kv_groups;
    struct kv_dim {
        int dim;
        size_t group;
    };
    std::unordered_map<const ggml_tensor *, kv_dim> kv_axis;
    // I32 inputs on a cell axis (Inkling 2's relative-position ids a GET_ROWS reads into the mask): their pad id, a row every
    // reader holds (the table's last row, the id llama gives an empty cell)
    std::unordered_map<const ggml_tensor *, int32_t> kv_pad_ids;
    bool kv_bucketed() const {
        return std::any_of(kv_groups.begin(), kv_groups.end(), [](const kv_group & g) { return g.bucket > g.cells; });
    }
    std::vector<uint64_t> props;              // the structure with R as a symbol, then B: compared before a reuse
    std::vector<int32_t> prop_of;             // each prop's tensor: node i, or input k as -(k + 1)
    uint64_t key = 0;                         // their hash
};

// The view `view` of `src` (axis at `a` with extent R) at B rows: each stride as the axis's, a multiple of the axis's span
// or inside one row, the offset inside one row of some span. The axis must stay one whole dim of the view.
struct ggml_metalium_row_bucket_view_form {
    bool ok = false;
    int axis = -1;                                      // the view's axis dim
    std::array<int64_t, GGML_MAX_DIMS> spans{};         // per dim: k > 0 when the stride is k spans, 0 otherwise
    int64_t offset_spans = 0;                           // whole spans of the offset
    size_t offset_rest = 0;                             // the offset inside one span (less than one axis step)
};

// A VIEW's offset from its source, as ggml_view_* took it (its op params); view_offs counts from the storage, which
// differs where the source is itself a view (llama's MLA V over a stream's K view).
inline size_t ggml_metalium_row_bucket_view_offset(const ggml_tensor * view)
{
    size_t offset = 0;
    std::memcpy(&offset, view->op_params, sizeof(offset));
    return offset;
}

inline ggml_metalium_row_bucket_view_form ggml_metalium_row_bucket_view_of(const ggml_tensor * view, const ggml_tensor * src, int a,
                                                                           int64_t rows)
{
    ggml_metalium_row_bucket_view_form form;
    const size_t step = src->nb[a], span = step * static_cast<size_t>(rows);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        const size_t stride = view->nb[d];
        if (stride == step && view->ne[d] == rows && form.axis < 0) {
            form.axis = d;
        } else if (stride >= span && stride % span == 0) {
            form.spans[d] = static_cast<int64_t>(stride / span);   // a dim of one included: its stride scales with the rows
        } else if (view->ne[d] > 1 && stride >= span) {
            return form;
        } else if (view->ne[d] > 1 && stride >= step) {
            return form;   // a step along the axis other than the axis's own
        }
    }
    const size_t offset = ggml_metalium_row_bucket_view_offset(view);
    form.offset_spans = static_cast<int64_t>(offset / span);
    form.offset_rest = offset % span;
    form.ok = form.axis >= 0 && form.offset_rest < step;
    return form;
}

// A node the pass computes: ggml_build_forward_select leaves an unselected branch's nodes without the flag, and the
// shadow neither runs nor keys them.
inline bool ggml_metalium_row_bucket_computes(const ggml_tensor * node)
{
    return (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
}

// The input leaves only an unselected ggml_build_forward_select branch reads (no reader computes): their uploads can wait
// on the host for good, whatever rows the graph runs at.
inline std::vector<ggml_tensor *> ggml_metalium_unselected_inputs(const ggml_cgraph * graph, const ggml_metalium_row_bucket_persistent & persistent)
{
    std::unordered_map<ggml_tensor *, bool> computed;   // leaf -> a computed node reads it
    std::unordered_set<const ggml_tensor *> nodes(graph->nodes, graph->nodes + graph->n_nodes);
    for (int i = 0; i < graph->n_nodes; ++i) {
        for (ggml_tensor * src : graph->nodes[i]->src) {
            if (src != nullptr && nodes.count(src) == 0 && src->op == GGML_OP_NONE && src->view_src == nullptr && !persistent(src)) {
                computed[src] |= ggml_metalium_row_bucket_computes(graph->nodes[i]);
            }
        }
    }
    std::vector<ggml_tensor *> unselected;
    for (const auto & [leaf, read] : computed) {
        if (!read) {
            unselected.push_back(leaf);
        }
    }
    return unselected;
}

// Each tensor's readers among the graph's computed nodes.
inline std::unordered_map<const ggml_tensor *, int> ggml_metalium_row_bucket_readers(const ggml_cgraph * graph)
{
    std::unordered_map<const ggml_tensor *, int> readers;
    for (int i = 0; i < graph->n_nodes; ++i) {
        for (const ggml_tensor * src : graph->nodes[i]->src) {
            if (src != nullptr && ggml_metalium_row_bucket_computes(graph->nodes[i])) {
                readers[src]++;
            }
        }
    }
    return readers;
}

// The token-axis plan of `graph`, eligible when every seed reports the same R of at least 2 and every op keeps its rows
// independent. `uses`: a tensor's readers in the whole graph (more than the split's own: read outside it).
inline ggml_metalium_row_bucket_plan ggml_metalium_row_bucket_plan_graph(const ggml_cgraph * graph,
                                                                         const ggml_metalium_row_bucket_persistent & persistent,
                                                                         const ggml_metalium_tp_readers & uses,
                                                                         const ggml_metalium_kv_steps * kv_steps = nullptr,
                                                                         const ggml_metalium_row_bucket_at * at = nullptr)
{
    ggml_metalium_row_bucket_plan plan;
    const auto refuse = [&plan](const char * reason, const ggml_tensor * at) {
        if (plan.refusal == nullptr) {
            plan.refusal = reason;
            plan.refused_at = at;
        }
        return plan;
    };
    std::unordered_map<const ggml_tensor *, int> node_index, input_index;
    for (int i = 0; i < graph->n_nodes; ++i) {
        node_index.emplace(graph->nodes[i], i);
    }
    // the leaves the computed nodes read: persistent ones read as they are, every other one an input of the shadow
    for (int i = 0; i < graph->n_nodes; ++i) {
        for (ggml_tensor * src : graph->nodes[i]->src) {
            if (src == nullptr || !ggml_metalium_row_bucket_computes(graph->nodes[i]) || node_index.count(src) != 0 || input_index.count(src) != 0) {
                continue;
            }
            if (src->op != GGML_OP_NONE || src->view_src != nullptr) {
                const bool view_op = src->op == GGML_OP_VIEW || src->op == GGML_OP_RESHAPE || src->op == GGML_OP_PERMUTE ||
                                     src->op == GGML_OP_TRANSPOSE;
                if (!view_op || src->view_src == nullptr || !persistent(src->view_src)) {
                    return refuse("a source is made outside the split", graph->nodes[i]);
                }
                if (std::find(plan.outside_views.begin(), plan.outside_views.end(), src) == plan.outside_views.end()) {
                    plan.outside_views.push_back(src);
                }
                continue;
            }
            if (!persistent(src)) {
                if (!ggml_is_contiguous(src)) {
                    return refuse("an input is not contiguous", src);
                }
                input_index.emplace(src, static_cast<int>(plan.inputs.size()));
                plan.inputs.push_back(src);
            }
        }
    }
    // the seeds, by role
    const auto storage_leaf = [&](const ggml_tensor * t) -> const ggml_tensor * {
        while (t != nullptr && node_index.count(t) != 0 &&
               (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_CPY || t->op == GGML_OP_CONT)) {
            t = t->src[0];
        }
        return t != nullptr && input_index.count(t) != 0 ? t : nullptr;
    };
    const auto seed = [&](const ggml_tensor * leaf, int dim) {
        if (leaf == nullptr) {
            return false;
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (d != dim && d > 1 && leaf->ne[d] != 1) {
                return false;   // one stream, one position section
            }
        }
        const int64_t extent = leaf->ne[dim];
        if (plan.rows == 0) {
            plan.rows = extent;
        }
        const auto [it, fresh] = plan.axis.emplace(leaf, dim);
        return extent == plan.rows && (fresh || it->second == dim);
    };
    bool kv_writes = false;
    int64_t kv_rows = 0;   // the tokens the first K/V write writes
    const ggml_tensor * unseeded = nullptr;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (!ggml_metalium_row_bucket_computes(node)) {
            continue;
        }
        bool seeded = true;
        switch (node->op) {
            case GGML_OP_SET_ROWS:   // rows, ids, destination
                if (persistent(ggml_metalium_read_storage(node->src[2]))) {
                    kv_writes = true;
                    kv_rows = kv_rows == 0 && node->src[1] != nullptr ? node->src[1]->ne[0] : kv_rows;
                    seeded = seed(storage_leaf(node->src[1]), 0);
                }
                break;
            case GGML_OP_FLASH_ATTN_EXT:
                if (node->src[3] != nullptr) {
                    seeded = seed(storage_leaf(node->src[3]), 1);
                }
                break;
            case GGML_OP_ROPE:
                seeded = seed(storage_leaf(node->src[1]), 0);
                break;
            case GGML_OP_GET_ROWS:
                if (persistent(ggml_metalium_read_storage(node->src[0]))) {
                    seeded = seed(storage_leaf(node->src[1]), 0);
                }
                break;
            default:
                break;
        }
        if (!seeded && unseeded == nullptr) {
            unseeded = node;
        }
    }
    if (!kv_writes) {
        return refuse("no K/V write: not an attention graph", nullptr);
    }
    // a one-token graph at B = R = 1: no row is padded, so the token axis is not walked (its seeds and walk only place pad rows)
    const bool decode = at == nullptr && kv_steps != nullptr && kv_steps->decode && kv_rows == 1;
    if (decode) {
        plan.rows = 1;
        plan.axis.clear();
    } else if (!plan.outside_views.empty()) {
        // a prefill's token axis is walked from the split's own sources only
        return refuse("a source is made outside the split", nullptr);
    } else {
        if (unseeded != nullptr) {
            return refuse("an input carrying the token axis is not one stream of the other inputs' rows", unseeded);
        }
        for (const ggml_tensor * leaf : plan.inputs) {
            if (ggml_metalium_row_bucket_embedding_input(leaf) && !seed(leaf, 1)) {
                return refuse("the embedding input is not one stream of the other inputs' rows", leaf);
            }
        }
        if (plan.rows < 2) {
            return refuse("fewer than two tokens", nullptr);
        }
    }
    // a pad row repeats the last token's routing: below 16 tokens the pads at least double each expert's rows and the
    // padded MUL_MAT_ID costs more than the per-R program misses it saves (measured on Qwen3-30B-A3B, R = 5 and 9)
    constexpr int64_t expert_rows_min = 16;
    if (at == nullptr && !decode && plan.rows < expert_rows_min &&
        std::any_of(graph->nodes, graph->nodes + graph->n_nodes, [](const ggml_tensor * node) {
            return node->op == GGML_OP_MUL_MAT_ID && ggml_metalium_row_bucket_computes(node);
        })) {
        return refuse("an expert graph of fewer than 16 tokens", nullptr);
    }
    const int64_t R = plan.rows;

    // the walk: each node's axis dim from its sources'
    const auto axis_of = [&plan](const ggml_tensor * t) {
        const auto it = plan.axis.find(t);
        return it == plan.axis.end() ? -1 : it->second;
    };
    // an operand without the axis must broadcast along it
    const auto broadcasts = [](const ggml_tensor * t, int dim) { return t == nullptr || t->ne[dim] == 1; };
    for (int i = 0; i < graph->n_nodes && !decode; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (!ggml_metalium_row_bucket_computes(node)) {
            continue;
        }
        std::array<int, GGML_MAX_SRC> src_axis;
        bool any = false;
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            src_axis[j] = node->src[j] != nullptr ? axis_of(node->src[j]) : -1;
            any = any || src_axis[j] >= 0;
        }
        if (!any) {
            continue;   // an op of axis-free sources carries no axis whatever its extents
        }
        int out = -1;
        const int a0 = src_axis[0], a1 = src_axis[1];
        switch (node->op) {
            case GGML_OP_GET_ROWS:
                if (a0 < 0 && a1 == 0) {
                    out = 1;                            // a row per token of an axis-free table
                } else if (a0 == 2 && a1 == 1) {
                    out = 2;                            // per token: rows of its own matrix
                } else if (a0 == 1 && a1 < 0) {
                    out = -1;                           // the output-row gather consumes the axis
                } else {
                    return refuse("a GET_ROWS reads the token axis otherwise than per token", node);
                }
                break;
            case GGML_OP_MUL_MAT:
                if (a0 >= 0 || a1 < 1) {
                    return refuse("a MUL_MAT reduces along the token axis", node);
                }
                out = a1;
                break;
            case GGML_OP_MUL_MAT_ID:
                // experts, rows [k, R] by token, ids [k, R]
                if (a0 >= 0 || a1 != 2 || src_axis[2] != 1) {
                    return refuse("a MUL_MAT_ID reads the token axis otherwise than per token", node);
                }
                out = 2;
                break;
            case GGML_OP_ADD:
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV:
            case GGML_OP_GLU:
            case GGML_OP_ADD_ID:
                // the embedding rows a device-side scale MUL reads unnamed (Gemma: the scheduler's copy of the GET_ROWS rows):
                // an input leaf of exactly the product's shape, row for row with the per-token scale seed, carries its tokens
                if (node->op == GGML_OP_MUL && node->src[2] == nullptr) {
                    for (int j = 0; j < 2; ++j) {
                        const ggml_tensor * x = node->src[j], * scale = node->src[1 - j];
                        if (src_axis[j] < 0 && src_axis[1 - j] == 1 && ggml_metalium_row_bucket_named(scale, "inp_scale_rows") &&
                            input_index.count(scale) != 0 && scale->ne[0] == 1 && scale->ne[2] == 1 && scale->ne[3] == 1 &&
                            input_index.count(x) != 0 && x->ne[0] == node->ne[0] && x->ne[1] == R && x->ne[2] == 1 && x->ne[3] == 1) {
                            plan.axis[x] = 1;
                            src_axis[j] = 1;
                        }
                    }
                }
                out = src_axis[0] >= 0 ? src_axis[0] : src_axis[1];
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (node->src[j] != nullptr && src_axis[j] != out && !broadcasts(node->src[j], out)) {
                        return refuse("an elementwise op reads the token axis at different dims", node);
                    }
                }
                if (src_axis[0] < 0 && node->ne[out] != 1 && node->src[0]->ne[out] != 1) {
                    return refuse("an elementwise op's first operand spans the token axis without carrying it", node);
                }
                break;
            case GGML_OP_SCALE:
            case GGML_OP_UNARY:
            case GGML_OP_CLAMP:
            case GGML_OP_CONT:
            case GGML_OP_DUP:
            case GGML_OP_RMS_NORM:
            case GGML_OP_NORM:
            case GGML_OP_L2_NORM:
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K:
            case GGML_OP_SUM_ROWS:
                out = a0;
                if ((node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_NORM || node->op == GGML_OP_L2_NORM ||
                     node->op == GGML_OP_ARGSORT || node->op == GGML_OP_TOP_K || node->op == GGML_OP_SUM_ROWS) && out == 0) {
                    return refuse("a reduction along the token axis", node);
                }
                if (node->op == GGML_OP_CONT && !ggml_are_same_shape(node, node->src[0])) {
                    out = -2;   // CONT to another shape: its axis as a reshape's, below
                }
                break;
            case GGML_OP_SOFT_MAX:
                out = a0;
                if (out <= 0 || (node->src[1] != nullptr && src_axis[1] != out && !broadcasts(node->src[1], out))) {
                    return refuse("a SOFT_MAX reads the token axis otherwise than per row", node);
                }
                break;
            case GGML_OP_ROPE:
                if (a0 != 2 || a1 != 0) {
                    return refuse("a ROPE's tokens are not its positions'", node);
                }
                out = 2;
                break;
            case GGML_OP_FLASH_ATTN_EXT:
                if (a0 != 1 || src_axis[1] >= 0 || src_axis[2] >= 0 || (node->src[3] != nullptr && src_axis[3] != 1) ||
                    node->src[5] != nullptr || node->src[0]->ne[3] != 1) {
                    return refuse("a FLASH_ATTN_EXT reads the token axis otherwise than as one stream of queries", node);
                }
                out = 2;
                break;
            case GGML_OP_SET_ROWS:
                if (src_axis[2] >= 0 || a0 != 1 || a1 != 0 || node->src[0]->ne[2] != 1 || node->src[0]->ne[3] != 1) {
                    return refuse("a SET_ROWS writes the token axis otherwise than a row per token", node);
                }
                out = -1;
                break;
            case GGML_OP_CPY:
                if (a1 >= 0 || node->src[1]->op != GGML_OP_NONE || persistent(node->src[1]) ||
                    !ggml_are_same_shape(node->src[0], node->src[1])) {
                    return refuse("a CPY writes the token axis into a tensor it does not make", node);
                }
                out = a0;
                plan.axis[node->src[1]] = out;
                break;
            case GGML_OP_CONCAT: {
                int32_t dim = 0;
                std::memcpy(&dim, node->op_params, sizeof(dim));
                out = a0 >= 0 ? a0 : a1;
                if (dim == out || (node->src[0] != nullptr && a0 != out) || (node->src[1] != nullptr && a1 != out)) {
                    return refuse("a CONCAT along the token axis or of an operand without it", node);
                }
                break;
            }
            case GGML_OP_VIEW: {
                const ggml_metalium_row_bucket_view_form form = ggml_metalium_row_bucket_view_of(node, node->src[0], a0, R);
                if (!form.ok) {
                    return refuse("a view does not keep the token axis whole", node);
                }
                out = form.axis;
                break;
            }
            case GGML_OP_RESHAPE:
                out = -2;
                break;
            case GGML_OP_PERMUTE: {
                int32_t to[GGML_MAX_DIMS];
                std::memcpy(to, node->op_params, sizeof(to));
                out = to[a0];
                break;
            }
            case GGML_OP_TRANSPOSE:
                out = a0 <= 1 ? 1 - a0 : a0;
                break;
            default:
                return refuse("an op the token-axis walk does not know reads the token axis", node);
        }
        if (out == -2) {
            // a reshape: the axis one whole dim, the elements below it and above it as many as the source's
            int64_t below = 1;
            for (int d = 0; d < a0; ++d) {
                below *= node->src[0]->ne[d];
            }
            int64_t prefix = 1;
            out = -1;
            for (int d = 0; d < GGML_MAX_DIMS && out < 0; ++d) {
                if (prefix == below && node->ne[d] == R) {
                    out = d;
                }
                prefix *= node->ne[d];
            }
            if (out < 0) {
                return refuse("a reshape merges or splits the token axis", node);
            }
        }
        if (node->view_src != nullptr && node->op != GGML_OP_VIEW && node->op != GGML_OP_RESHAPE && node->op != GGML_OP_PERMUTE &&
            node->op != GGML_OP_TRANSPOSE && node->op != GGML_OP_SET_ROWS && node->op != GGML_OP_CPY &&
            persistent(node->view_src)) {
            return refuse("an op writes a persistent tensor in place", node);
        }
        if (out >= 0) {
            if (node->ne[out] != R) {
                return refuse("a node's token dim is not R", node);
            }
            plan.axis[node] = out;
        }
    }
    // what is read after the pass: a flagged output, or a node with readers outside the split
    const std::unordered_map<const ggml_tensor *, int> inside = ggml_metalium_row_bucket_readers(graph);
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (!ggml_metalium_row_bucket_computes(node)) {
            continue;
        }
        const auto local = inside.find(node);
        if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && uses(node) <= (local == inside.end() ? 0 : local->second)) {
            continue;
        }
        if (axis_of(node) >= 0 || (node->view_src != nullptr && axis_of(node->view_src) >= 0)) {
            return refuse("an output carries the token axis", node);
        }
        plan.outputs.push_back(node);
    }
    plan.bucket = decode ? 1 : ggml_metalium_row_bucket(R);
    if (at != nullptr) {
        if (at->bucket != 1 && (at->bucket < plan.bucket || at->bucket % 32 != 0)) {
            return refuse("the bucket asked is below the graph's rows", nullptr);
        }
        plan.bucket = at->bucket;
    }

    // GGML_METALIUM_KV_BUCKET: every attention reads a mask leaf of n_kv cells, read by attentions alone, and K and V as
    // (permutes of) one view of a persistent cache each, the view's dim of n_kv cells stepping whole cells of the cache;
    // the shadow then reads each mask's bucket of cells, clamped to its caches' cells past their views' start. Any other
    // form keeps n_kv for every attention.
    if (kv_steps != nullptr) {
        const std::unordered_map<const ggml_tensor *, int> readers = ggml_metalium_row_bucket_readers(graph);
        struct mask_use {
            size_t group;
            int64_t cap = INT64_MAX;
            int attentions = 0;
        };
        std::unordered_map<const ggml_tensor *, mask_use> masks;
        std::unordered_map<const ggml_tensor *, ggml_metalium_row_bucket_plan::kv_dim> axis;
        std::unordered_map<const ggml_tensor *, int> chains;   // the K/V chains through each link: its only readers
        bool ok = true;
        // a computed mask (Inkling 2: the KQ mask cast and added to a relative-position bias gathered by cell): its cell axis
        // walked back to the inputs through value-moving ops, elementwise ops and one GET_ROWS whose ids carry the cells; every
        // tensor on the walk is read only by the walk or the attention (checked below)
        std::unordered_set<const ggml_tensor *> walked;
        // masks whose walks meet (every layer's cast of one KQ mask input) share a group
        std::vector<size_t> parent;
        const auto root_of = [&parent](size_t g) {
            while (parent[g] != g) {
                g = parent[g] = parent[parent[g]];
            }
            return g;
        };
        std::function<bool(const ggml_tensor *, int, size_t, int64_t)> mark = [&](const ggml_tensor * t, int d, size_t g,
                                                                                 int64_t cells) -> bool {
            if (t == nullptr || d < 0 || d >= GGML_MAX_DIMS || t->ne[d] != cells) {
                return false;
            }
            if (const auto it = axis.find(t); it != axis.end()) {
                if (it->second.dim != d) {
                    return false;
                }
                parent[root_of(it->second.group)] = root_of(g);
                return true;
            }
            axis[t] = { d, g };
            walked.insert(t);
            if (input_index.count(t) != 0) {   // padded along its first dim (row_bucket_pad_cells / _pad_ids)
                return d == 0 && ggml_is_contiguous(t) && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32);
            }
            if (node_index.count(t) == 0) {
                return false;
            }
            const ggml_tensor * a = t->src[0];
            switch (t->op) {
                case GGML_OP_CPY:   // a cast: the destination leaf the copy writes is on the axis too
                    return mark(a, d, g, cells) && (t->src[1] == nullptr || mark(t->src[1], d, g, cells));
                case GGML_OP_CONT:
                case GGML_OP_DUP:
                case GGML_OP_SCALE:
                    return a != nullptr && ggml_are_same_shape(a, t) && mark(a, d, g, cells);
                case GGML_OP_ADD:
                case GGML_OP_SUB:
                case GGML_OP_MUL:
                    for (int j = 0; j < 2; ++j) {
                        const ggml_tensor * b = t->src[j];
                        if (b == nullptr || (b->ne[d] != t->ne[d] && b->ne[d] != 1) || (b->ne[d] == t->ne[d] && !mark(b, d, g, cells))) {
                            return false;
                        }
                    }
                    return true;
                case GGML_OP_PERMUTE: {
                    int32_t to[GGML_MAX_DIMS];
                    std::memcpy(to, t->op_params, sizeof(to));
                    const int from = static_cast<int>(std::find(to, to + GGML_MAX_DIMS, d) - to);
                    return mark(a, from, g, cells);
                }
                case GGML_OP_RESHAPE: {
                    int64_t below = 1;
                    for (int k = 0; k < d; ++k) {
                        below *= t->ne[k];
                    }
                    int64_t src_below = 1;
                    for (int k = 0; k < GGML_MAX_DIMS; ++k) {
                        if (src_below == below && a->ne[k] == t->ne[d]) {
                            return mark(a, k, g, cells);
                        }
                        src_below *= a->ne[k];
                    }
                    return false;
                }
                case GGML_OP_GET_ROWS: {   // rows of the table by the ids: the cells are the ids' first dim
                    const ggml_tensor * ids = t->src[1];
                    if (d != 1 || ids == nullptr || ids->type != GGML_TYPE_I32 || a == nullptr || a->ne[1] < 1 ||
                        !mark(ids, 0, g, cells)) {
                        return false;
                    }
                    if (input_index.count(ids) != 0) {
                        const int32_t pad = static_cast<int32_t>(a->ne[1] - 1);
                        const auto [it, fresh] = plan.kv_pad_ids.emplace(ids, pad);
                        return fresh || it->second == pad;
                    }
                    return true;
                }
                default:
                    return false;
            }
        };
        const auto mark_computed_mask = [&](const ggml_tensor * m, size_t g) { return mark(m, 0, g, m->ne[0]); };
        for (int i = 0; i < graph->n_nodes && ok; ++i) {
            const ggml_tensor * node = graph->nodes[i];
            if (node->op != GGML_OP_FLASH_ATTN_EXT || !ggml_metalium_row_bucket_computes(node)) {
                continue;
            }
            const ggml_tensor * m = node->src[3];
            ok = m != nullptr && (input_index.count(m) != 0 || node_index.count(m) != 0) && ggml_is_contiguous(m) &&
                 (m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_F32);
            if (!ok) {
                break;
            }
            mask_use & use = masks.emplace(m, mask_use{ masks.size() }).first->second;
            if (parent.size() <= use.group) {
                parent.push_back(use.group);
            }
            ++use.attentions;
            if (node_index.count(m) != 0 && use.attentions == 1) {
                ok = mark_computed_mask(m, use.group);
            }
            for (int j = 1; j <= 2 && ok; ++j) {
                const ggml_tensor * t = node->src[j];
                int d = 1;   // FLASH_ATTN_EXT reads K and V as [D, n_kv, heads, streams]
                std::vector<std::pair<const ggml_tensor *, int>> chain;
                while (t != nullptr && t->op == GGML_OP_PERMUTE) {
                    int32_t to[GGML_MAX_DIMS];
                    std::memcpy(to, t->op_params, sizeof(to));
                    chain.emplace_back(t, d);
                    d = static_cast<int>(std::find(to, to + GGML_MAX_DIMS, d) - to);
                    t = t->src[0];
                }
                const ggml_tensor * root = t != nullptr ? t->view_src : nullptr;
                // MLA (llama's V of a shared latent cache): V a view of K's view at its offset, the same cells, a prefix of each row
                if (t != nullptr && t->op == GGML_OP_VIEW && t->src[0] != nullptr && t->src[0]->op == GGML_OP_VIEW && t->src[0] != root &&
                    t->src[0]->view_src == root && t->view_offs == t->src[0]->view_offs && d < GGML_MAX_DIMS && t->ne[d] == m->ne[0] &&
                    t->nb[d] == t->src[0]->nb[d]) {
                    chain.emplace_back(t, d);
                    t = t->src[0];
                }
                ok = t != nullptr && t->op == GGML_OP_VIEW && root != nullptr && persistent(root) && t->src[0] == root &&
                     d < GGML_MAX_DIMS && t->ne[d] == m->ne[0] && t->nb[d] == root->nb[1] && root->ne[2] == 1 && root->ne[3] == 1;
                if (!ok) {
                    break;
                }
                chain.emplace_back(t, d);
                for (const auto & [link, dim] : chain) {
                    const auto [it, fresh] = axis.emplace(link, ggml_metalium_row_bucket_plan::kv_dim{ dim, use.group });
                    ok = ok && (fresh || (it->second.dim == dim && it->second.group == use.group));
                    ++chains[link];
                }
                use.cap = std::min<int64_t>(use.cap, root->ne[1] - static_cast<int64_t>(t->view_offs / root->nb[1]));
            }
        }
        for (const auto & [link, n] : chains) {
            const auto r = readers.find(link);
            ok = ok && r != readers.end() && r->second == n && uses(link) <= n;
        }
        for (const auto & [m, use] : masks) {
            const auto r = readers.find(m);
            // a cast mask (ggml_cast's CPY) counts its own destination read
            ok = ok && r != readers.end() && r->second == use.attentions + (m->op == GGML_OP_CPY && m->src[1] == m ? 1 : 0);
        }
        // a walked tensor's readers are walked tensors, or the attentions reading it as their mask
        for (int i = 0; i < graph->n_nodes && ok && !walked.empty(); ++i) {
            const ggml_tensor * node = graph->nodes[i];
            if (walked.count(node) != 0 || !ggml_metalium_row_bucket_computes(node)) {
                continue;
            }
            for (int j = 0; j < GGML_MAX_SRC && ok; ++j) {
                ok = node->src[j] == nullptr || walked.count(node->src[j]) == 0 || (node->op == GGML_OP_FLASH_ATTN_EXT && j == 3);
            }
        }
        if (!ok) {
            plan.kv_pad_ids.clear();
        }
        if (ok && !masks.empty()) {
            // one group per set of masks whose walks met: its cells (all equal), the smallest cache cap of its attentions
            std::vector<size_t> compact(parent.size(), SIZE_MAX);
            std::vector<std::pair<const ggml_tensor *, int64_t>> caps;   // per compact group: a mask, the cap
            std::vector<std::pair<const ggml_tensor *, mask_use>> ordered(masks.begin(), masks.end());
            std::sort(ordered.begin(), ordered.end(), [](const auto & a, const auto & b) { return a.second.group < b.second.group; });
            for (const auto & [m, use] : ordered) {
                axis[m] = { 0, use.group };
                size_t & c = compact[root_of(use.group)];
                if (c == SIZE_MAX) {
                    c = caps.size();
                    caps.emplace_back(m, use.cap);
                } else {
                    ok = ok && caps[c].first->ne[0] == m->ne[0];
                    caps[c].second = std::min(caps[c].second, use.cap);
                }
            }
            if (ok) {
                for (auto & [t, dim] : axis) {
                    dim.group = compact[root_of(dim.group)];
                }
                plan.kv_groups.resize(caps.size());
                for (size_t c = 0; c < caps.size(); ++c) {
                    const int64_t cells = caps[c].first->ne[0];
                    const int64_t asked = at != nullptr && at->kv_bucket > 0 ? at->kv_bucket : ggml_metalium_kv_bucket(cells, *kv_steps);
                    plan.kv_groups[c] = { caps[c].first, cells, std::max(cells, std::min(asked, caps[c].second)), std::max(cells, caps[c].second) };
                }
                plan.kv_axis = std::move(axis);
            } else {
                plan.kv_pad_ids.clear();
            }
        }
    }

    // the structure with R a symbol: per node its op, type, params, flags, ne (the axis -1), view strides as spans, and
    // each source as a node, an input or a persistent leaf
    std::vector<uint64_t> & p = plan.props;
    const auto put_shape = [&](const ggml_tensor * t) {
        const int a = axis_of(t);
        const auto kv = plan.kv_axis.find(t);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            p.push_back(d == a ? ~uint64_t{ 0 } : kv != plan.kv_axis.end() && kv->second.dim == d ? static_cast<uint64_t>(plan.kv_groups[kv->second.group].bucket)
                                                                                                : static_cast<uint64_t>(t->ne[d]));
        }
    };
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
        const ggml_tensor * leaf = plan.inputs[k];
        p.push_back(static_cast<uint64_t>(leaf->type) << 32 | static_cast<uint32_t>(leaf->flags));
        put_shape(leaf);
        plan.prop_of.resize(p.size(), -static_cast<int32_t>(k) - 1);
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (!ggml_metalium_row_bucket_computes(node)) {
            continue;
        }
        p.push_back(static_cast<uint64_t>(node->op) << 40 | static_cast<uint64_t>(node->type) << 32 |
                    static_cast<uint32_t>(node->flags));
        put_shape(node);
        for (size_t k = 0; k < sizeof(node->op_params) / (sizeof(uint64_t)); ++k) {
            uint64_t word;
            std::memcpy(&word, reinterpret_cast<const char *>(node->op_params) + k * sizeof(word), sizeof(word));
            p.push_back(word);
        }
        if (node->op == GGML_OP_VIEW) {
            const int a = axis_of(node->src[0]);
            if (a >= 0) {
                const ggml_metalium_row_bucket_view_form form = ggml_metalium_row_bucket_view_of(node, node->src[0], a, R);
                for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                    p.push_back(d == form.axis ? ~uint64_t{ 0 } : form.spans[d] > 0 ? uint64_t{ 1 } << 63 | static_cast<uint64_t>(form.spans[d])
                                                                       : static_cast<uint64_t>(node->nb[d]));
                }
                p.push_back(static_cast<uint64_t>(form.offset_spans));
                p.push_back(form.offset_rest);
            } else {
                p.insert(p.end(), node->nb, node->nb + GGML_MAX_DIMS);
                p.push_back(node->view_offs);
            }
        }
        for (const ggml_tensor * src : node->src) {
            if (src == nullptr) {
                p.push_back(0);
            } else if (const auto n = node_index.find(src); n != node_index.end()) {
                p.push_back(uint64_t{ 1 } << 62 | static_cast<uint64_t>(n->second));
            } else if (const auto k = input_index.find(src); k != input_index.end()) {
                p.push_back(uint64_t{ 2 } << 62 | static_cast<uint64_t>(k->second));
            } else if (src->view_src != nullptr && src->op != GGML_OP_NONE) {
                // an outside view: its root, place and shape (the view tensor itself is the graph's, made again per build)
                p.push_back(uint64_t{ 3 } << 62);
                p.push_back(reinterpret_cast<uintptr_t>(src->view_src));
                p.push_back(static_cast<uint64_t>(src->type));
                p.push_back(src->view_offs);
                p.insert(p.end(), src->ne, src->ne + GGML_MAX_DIMS);
                p.insert(p.end(), src->nb, src->nb + GGML_MAX_DIMS);
            } else {
                p.push_back(reinterpret_cast<uintptr_t>(src));
            }
        }
        plan.prop_of.resize(p.size(), i);
    }
    p.push_back(static_cast<uint64_t>(plan.bucket));
    plan.prop_of.resize(p.size(), graph->n_nodes - 1);
    uint64_t h = 0xcbf29ce484222325ull;
    for (const uint64_t word : p) {
        h = (h ^ word) * 0x100000001b3ull;
    }
    plan.key = h;
    return plan;
}

// The shadow arena's bytes for a first shadow of `layout_bytes` at `plan`: a bucket of the default ubatch (512 rows; the
// layout scales with the rows) and a mask over every cell of the caches (4 bytes a cell). Each growth of the arena places
// every shadow again at new addresses, which releases every kept trace.
inline size_t ggml_metalium_row_bucket_arena_bytes(size_t layout_bytes, const ggml_metalium_row_bucket_plan & plan)
{
    const size_t rows = static_cast<size_t>(std::max<int64_t>(plan.bucket, 512));
    size_t mask_room = 0;
    for (const ggml_metalium_row_bucket_plan::kv_group & g : plan.kv_groups) {
        mask_room += rows * static_cast<size_t>(std::max<int64_t>(0, g.limit - std::max(g.bucket, g.cells))) * 4;
    }
    return std::max(layout_bytes, layout_bytes / static_cast<size_t>(plan.bucket) * rows) + mask_room;
}

// --- The shadow at B ------------------------------------------------------------------------------------------------
// Every node and input of the planned graph twinned at B rows (ggml_metalium_tp_shadow's fields: `owned` the inputs then
// the nodes that own storage, `views` the twins that view another, `graph` the twins in node order); persistent leaves
// are read as they are. Twins in the planned graph's input and node order (`inputs`, `nodes`), for the binding of each
// graph that shares the shadow.
struct ggml_metalium_row_bucket_shadow {
    ggml_metalium_tp_shadow shadow;
    std::vector<ggml_tensor *> inputs;
    std::vector<ggml_tensor *> nodes;   // null for a node the pass does not compute
    // a twin view ggml would refuse (past its storage): the node it twins, nothing else made; the graph runs at its rows
    const ggml_tensor * refused_view = nullptr;
};

// Whether ggml_view_4d(src, ne, ..., offset) passes ggml's bound: the view's contiguous bytes from its offset in the
// storage it resolves to stay inside that storage.
inline bool ggml_metalium_row_bucket_view_fits(const ggml_tensor * src, const std::array<int64_t, GGML_MAX_DIMS> & ne, size_t offset)
{
    const ggml_tensor * storage = src->view_src != nullptr ? src->view_src : src;
    const size_t from = offset + (src->view_src != nullptr ? src->view_offs : 0);
    size_t bytes = ggml_row_size(src->type, ne[0]);
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        bytes *= static_cast<size_t>(ne[d]);
    }
    return bytes == 0 || bytes + from <= ggml_nbytes(storage);
}

inline ggml_metalium_row_bucket_shadow ggml_metalium_row_bucket_shadow_graph(const ggml_cgraph * graph,
                                                                             const ggml_metalium_row_bucket_plan & plan,
                                                                             const ggml_metalium_tp_readers & uses)
{
    ggml_metalium_row_bucket_shadow made;
    ggml_metalium_tp_shadow & shadow = made.shadow;
    const int64_t R = plan.rows, B = plan.bucket;
    const std::unordered_map<const ggml_tensor *, int> inside = ggml_metalium_row_bucket_readers(graph);
    // the twins, and in the graph's hash set every tensor the twins read (persistent leaves included)
    const size_t created = plan.inputs.size() + plan.outside_views.size() + static_cast<size_t>(graph->n_nodes);
    const size_t size = created + inside.size();
    shadow.ctx.reset(ggml_init({ created * ggml_tensor_overhead() + ggml_graph_overhead_custom(size, false), nullptr, true }));
    ggml_context * ctx = shadow.ctx.get();
    shadow.graph = ggml_new_graph_custom(ctx, size, false);
    const auto axis_of = [&plan](const ggml_tensor * t) {
        const auto it = plan.axis.find(t);
        return it == plan.axis.end() ? -1 : it->second;
    };
    const auto ne_at = [&](const ggml_tensor * t) {
        std::array<int64_t, GGML_MAX_DIMS> ne = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
        if (const int a = axis_of(t); a >= 0) {
            ne[a] = B;
        }
        if (const auto kv = plan.kv_axis.find(t); kv != plan.kv_axis.end()) {
            ne[kv->second.dim] = plan.kv_groups[kv->second.group].bucket;
        }
        return ne;
    };
    std::unordered_map<const ggml_tensor *, ggml_tensor *> twin;
    const auto read = [&twin](ggml_tensor * t) {
        const auto it = twin.find(t);
        return it == twin.end() ? t : it->second;   // a persistent leaf is read as it is
    };
    const auto name = [](ggml_tensor * t, const ggml_tensor * of) { ggml_format_name(t, "%s (bucket)", of->name); };
    for (ggml_tensor * view : plan.outside_views) {
        if (!ggml_metalium_row_bucket_view_fits(view->view_src, { view->ne[0], view->ne[1], view->ne[2], view->ne[3] }, view->view_offs)) {
            made.refused_view = view;
            return made;
        }
        ggml_tensor * t = ggml_view_4d(ctx, view->view_src, view->ne[0], view->ne[1], view->ne[2], view->ne[3], view->nb[1],
                                       view->nb[2], view->nb[3], view->view_offs);
        name(t, view);
        twin[view] = t;
        shadow.views.push_back(t);
    }
    for (ggml_tensor * leaf : plan.inputs) {
        const auto ne = ne_at(leaf);
        ggml_tensor * t = ggml_new_tensor(ctx, leaf->type, GGML_MAX_DIMS, ne.data());
        t->flags = leaf->flags;
        name(t, leaf);
        twin[leaf] = t;
        made.inputs.push_back(t);
        shadow.owned.push_back(t);
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (!ggml_metalium_row_bucket_computes(node)) {
            made.nodes.push_back(nullptr);
            continue;
        }
        std::array<ggml_tensor *, GGML_MAX_SRC> srcs{};
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            srcs[j] = node->src[j] != nullptr ? read(node->src[j]) : nullptr;
        }
        const auto ne = ne_at(node);
        ggml_tensor * t = nullptr;
        switch (node->op) {
            case GGML_OP_VIEW: {
                const int a = axis_of(node->src[0]);
                if (a < 0) {
                    const size_t offset = ggml_metalium_row_bucket_view_offset(node);
                    if (!ggml_metalium_row_bucket_view_fits(srcs[0], ne, offset)) {
                        made.refused_view = node;
                        return made;
                    }
                    t = ggml_view_4d(ctx, srcs[0], ne[0], ne[1], ne[2], ne[3], node->nb[1], node->nb[2], node->nb[3], offset);
                    break;
                }
                const ggml_metalium_row_bucket_view_form form = ggml_metalium_row_bucket_view_of(node, node->src[0], a, R);
                const size_t step = srcs[0]->nb[a], span = step * static_cast<size_t>(B);
                std::array<size_t, GGML_MAX_DIMS> nb;
                for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                    nb[d] = d == form.axis ? step : form.spans[d] > 0 ? static_cast<size_t>(form.spans[d]) * span : node->nb[d];
                }
                const size_t offset = static_cast<size_t>(form.offset_spans) * span + form.offset_rest;
                if (!ggml_metalium_row_bucket_view_fits(srcs[0], ne, offset)) {
                    made.refused_view = node;
                    return made;
                }
                t = ggml_view_4d(ctx, srcs[0], ne[0], ne[1], ne[2], ne[3], nb[1], nb[2], nb[3], offset);
                break;
            }
            case GGML_OP_RESHAPE:
                t = ggml_reshape_4d(ctx, srcs[0], ne[0], ne[1], ne[2], ne[3]);
                break;
            case GGML_OP_PERMUTE: {
                int32_t to[GGML_MAX_DIMS];
                std::memcpy(to, node->op_params, sizeof(to));
                t = ggml_permute(ctx, srcs[0], to[0], to[1], to[2], to[3]);
                break;
            }
            case GGML_OP_TRANSPOSE:
                t = ggml_transpose(ctx, srcs[0]);
                break;
            case GGML_OP_SET_ROWS:
                t = ggml_set_rows(ctx, srcs[2], srcs[0], srcs[1]);
                break;
            case GGML_OP_CPY:
                // ggml_cast's CPY names itself as its destination: its twin is a cast of its own, not a copy onto the graph's node
                t = node->src[1] == node ? ggml_cast(ctx, srcs[0], node->type) : ggml_cpy(ctx, srcs[0], srcs[1]);
                break;
            default:
                // an in-place op writes its twin source's storage, as the original writes its source's
                t = node->view_src != nullptr ? ggml_view_tensor(ctx, srcs[0])
                                              : ggml_new_tensor(ctx, node->type, GGML_MAX_DIMS, ne.data());
                t->op = node->op;
                std::memcpy(t->op_params, node->op_params, sizeof(node->op_params));
                std::copy(srcs.begin(), srcs.end(), t->src);
                break;
        }
        GGML_ASSERT(std::equal(ne.begin(), ne.end(), t->ne) && "metalium: a row-bucket twin's ne is not its plan's");
        t->flags = node->flags;   // an unselected branch's node (no GGML_TENSOR_FLAG_COMPUTE) stays skipped
        name(t, node);
        twin[node] = t;
        made.nodes.push_back(t);
        ggml_graph_add_node(shadow.graph, t);
        (t->view_src != nullptr ? shadow.views : shadow.owned).push_back(t);
    }
    // use counts: the readers among the twins, and for a twin read after the pass its readers outside the split, which
    // keep it from release
    ggml_hash_set & set = shadow.graph->visited_hash_set;
    const auto count = [&](const ggml_tensor * t) -> int32_t & {
        const size_t pos = ggml_hash_find(&set, t);
        GGML_ASSERT(pos != GGML_HASHSET_FULL);
        if (!ggml_bitset_get(set.used, pos)) {
            set.keys[pos] = const_cast<ggml_tensor *>(t);
            ggml_bitset_set(set.used, pos);
            shadow.graph->use_counts[pos] = 0;
        }
        return shadow.graph->use_counts[pos];
    };
    for (int i = 0; i < shadow.graph->n_nodes; ++i) {
        count(shadow.graph->nodes[i]);
        for (const ggml_tensor * src : shadow.graph->nodes[i]->src) {
            if (src != nullptr) {
                count(src)++;
            }
        }
    }
    for (const ggml_tensor * output : plan.outputs) {
        const auto local = inside.find(output);
        ggml_tensor * t = twin.at(output);
        t->flags |= GGML_TENSOR_FLAG_OUTPUT;   // read after the pass, through its original: never released
        count(t) += std::max(1, uses(output) - (local == inside.end() ? 0 : local->second));
    }
    return made;
}

// One graph bound to a shadow it shares: each input with its twin and axis dim (-1: none; `written`: a CPY of the
// graph writes it or only FILLs read it, nothing uploads it), and each node read after the pass with its twin.
struct ggml_metalium_row_bucket_binding {
    struct input {
        ggml_tensor * tensor;
        ggml_tensor * twin;
        int axis;
        bool written;
        bool row_ids;    // row ids a GET_ROWS reads off the token axis: shifted to the rows kept when the shadow keeps fewer
        // an attention mask: its kv_cells (n_kv) padded to the shadow's kv_bucket with -inf first (0 / 0: not a mask)
        int64_t kv_cells = 0;
        int64_t kv_bucket = 0;
        int32_t kv_pad_id = 0;   // an I32 input's pad cells (ggml_metalium_row_bucket_plan::kv_pad_ids)
    };
    int64_t rows = 0;
    int64_t bucket = 0;
    bool kv_bucketed = false;
    std::vector<input> inputs;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> outputs;
};

inline ggml_metalium_row_bucket_binding ggml_metalium_row_bucket_bind(const ggml_cgraph * graph, const ggml_metalium_row_bucket_plan & plan,
                                                                      const std::vector<ggml_tensor *> & input_twins,
                                                                      const std::vector<ggml_tensor *> & node_twins)
{
    ggml_metalium_row_bucket_binding binding{ plan.rows, plan.bucket, plan.kv_bucketed(), {}, {} };
    std::unordered_set<const ggml_tensor *> written;
    // a leaf every reader of which is a FILL of all of it (llama's ggml_fill of a fresh tensor: the shape, never values) is no
    // upload either; a view of it read anywhere (a FILL of part) keeps it an input
    std::unordered_map<const ggml_tensor *, bool> only_fill;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (node->op == GGML_OP_CPY) {
            written.insert(node->src[1]);
        }
        for (const ggml_tensor * src : node->src) {
            if (src != nullptr && src->op == GGML_OP_NONE) {
                // a FILL of the whole leaf: its source, contiguous, all of it, the result the leaf itself or a new tensor
                const bool whole = node->op == GGML_OP_FILL && node->src[0] == src && ggml_is_contiguous(src) &&
                                   ggml_nelements(node) == ggml_nelements(src) &&
                                   (node->view_src == nullptr || (node->view_src == src && node->view_offs == 0));
                const auto [it, fresh] = only_fill.emplace(src, true);
                it->second = it->second && whole;
            }
        }
    }
    for (const auto & [leaf, fill] : only_fill) {
        if (fill) {
            written.insert(leaf);
        }
    }
    std::unordered_set<const ggml_tensor *> row_ids;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (node->op == GGML_OP_GET_ROWS && node->src[1] != nullptr && plan.axis.count(node->src[0]) != 0 &&
            plan.axis.count(node->src[1]) == 0) {
            row_ids.insert(node->src[1]);
        }
    }
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
        const auto it = plan.axis.find(plan.inputs[k]);
        const auto kv = plan.kv_axis.find(plan.inputs[k]);
        const ggml_metalium_row_bucket_plan::kv_group * group = kv != plan.kv_axis.end() ? &plan.kv_groups[kv->second.group] : nullptr;
        binding.inputs.push_back({ plan.inputs[k], input_twins[k], it == plan.axis.end() ? -1 : it->second,
                                   written.count(plan.inputs[k]) != 0, row_ids.count(plan.inputs[k]) != 0,
                                   group != nullptr ? group->cells : 0, group != nullptr ? group->bucket : 0, 0 });
        if (const auto pad = plan.kv_pad_ids.find(plan.inputs[k]); pad != plan.kv_pad_ids.end()) {
            binding.inputs.back().kv_pad_id = pad->second;
        }
    }
    for (ggml_tensor * output : plan.outputs) {
        const auto at = std::find(graph->nodes, graph->nodes + graph->n_nodes, output) - graph->nodes;
        binding.outputs.emplace_back(output, node_twins[static_cast<size_t>(at)]);
    }
    return binding;
}

// `bytes` of a contiguous F16 / F32 mask [cells, ...] as rows of `to` cells: each row's cells past `cells` -inf, so a
// shadow attending to more cells than the graph gives the extra ones no weight, whatever they hold.
// An I32 cell axis padded with `id` (a row the ids' readers hold), each row of `cells` ids to `to`.
inline std::vector<std::byte> ggml_metalium_row_bucket_pad_ids(const std::vector<std::byte> & bytes, int64_t cells, int64_t to, int32_t id)
{
    const size_t rows = bytes.size() / (sizeof(int32_t) * static_cast<size_t>(cells));
    GGML_ASSERT(rows * sizeof(int32_t) * static_cast<size_t>(cells) == bytes.size() && to >= cells);
    std::vector<int32_t> out(rows * static_cast<size_t>(to), id);
    for (size_t r = 0; r < rows; ++r) {
        std::memcpy(out.data() + r * static_cast<size_t>(to), bytes.data() + r * sizeof(int32_t) * static_cast<size_t>(cells),
                    sizeof(int32_t) * static_cast<size_t>(cells));
    }
    const std::byte * p = reinterpret_cast<const std::byte *>(out.data());
    return std::vector<std::byte>(p, p + out.size() * sizeof(int32_t));
}

inline std::vector<std::byte> ggml_metalium_row_bucket_pad_cells(const std::vector<std::byte> & bytes, ggml_type type, int64_t cells, int64_t to)
{
    const size_t elem = type == GGML_TYPE_F16 ? 2 : 4;
    const size_t rows = bytes.size() / (elem * static_cast<size_t>(cells));
    GGML_ASSERT((type == GGML_TYPE_F16 || type == GGML_TYPE_F32) && rows * elem * static_cast<size_t>(cells) == bytes.size() && to >= cells);
    std::vector<std::byte> out(rows * elem * static_cast<size_t>(to));
    const uint16_t f16_minus_inf = 0xFC00;
    const float f32_minus_inf = -INFINITY;
    for (size_t r = 0; r < rows; ++r) {
        std::byte * row = out.data() + r * elem * static_cast<size_t>(to);
        std::memcpy(row, bytes.data() + r * elem * static_cast<size_t>(cells), elem * static_cast<size_t>(cells));
        for (int64_t c = cells; c < to; ++c) {
            std::memcpy(row + static_cast<size_t>(c) * elem, type == GGML_TYPE_F16 ? static_cast<const void *>(&f16_minus_inf)
                                                                                   : static_cast<const void *>(&f32_minus_inf), elem);
        }
    }
    return out;
}

// I32 row ids of `rows` rows as ids into their last `bucket` (bucket < rows): each id less the rows dropped, at least 0.
inline std::vector<std::byte> ggml_metalium_row_bucket_shift_ids(const std::vector<std::byte> & bytes, int64_t rows, int64_t bucket)
{
    std::vector<std::byte> out = bytes;
    for (size_t i = 0; i + sizeof(int32_t) <= out.size(); i += sizeof(int32_t)) {
        int32_t v;
        std::memcpy(&v, out.data() + i, sizeof(v));
        v = std::max<int32_t>(0, v - static_cast<int32_t>(rows - bucket));
        std::memcpy(out.data() + i, &v, sizeof(v));
    }
    return out;
}

// `bytes` of a contiguous input [ne] with the token axis at `dim` (R rows) as B rows: each pad row repeats row R-1; for
// B < R (the decode warm-up's 1-row shadow) the last B rows.
inline std::vector<std::byte> ggml_metalium_row_bucket_pad(const std::vector<std::byte> & bytes, const int64_t * ne, size_t elem,
                                                           int dim, int64_t rows, int64_t bucket)
{
    size_t step = elem;
    for (int d = 0; d < dim; ++d) {
        step *= static_cast<size_t>(ne[d]);
    }
    size_t outer = 1;
    for (int d = dim + 1; d < GGML_MAX_DIMS; ++d) {
        outer *= static_cast<size_t>(ne[d]);
    }
    const size_t real = step * static_cast<size_t>(rows), padded = step * static_cast<size_t>(bucket);
    GGML_ASSERT(bytes.size() == real * outer);
    std::vector<std::byte> out(padded * outer);
    for (size_t o = 0; o < outer; ++o) {
        const std::byte * from = bytes.data() + o * real;
        std::byte * to = out.data() + o * padded;
        if (bucket < rows) {   // the last `bucket` rows
            std::copy(from + real - padded, from + real, to);
            continue;
        }
        std::copy(from, from + real, to);
        for (int64_t r = rows; r < bucket; ++r) {
            std::copy(from + real - step, from + real, to + static_cast<size_t>(r) * step);
        }
    }
    return out;
}
