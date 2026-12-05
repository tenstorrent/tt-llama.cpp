// SPDX-License-Identifier: MIT

#pragma once

#include "policy-mul-mat-id.hpp"

#include <cstdlib>

// Block-float storage: block-quantized weights are dequantized on the host at upload and re-quantized to BFLOAT8_B
// (1088 bytes per 32x32 tile) or BFLOAT4_B (576 bytes), the storage rule's store unless an override names one. The
// buffer type's alloc size is the footprint at that store.

inline uint64_t ggml_metalium_tile_count(const int64_t * ne)
{
    uint64_t tiles = (uint64_t)((ne[0] + 31) / 32) * (uint64_t)((ne[1] + 31) / 32);
    for (int dim = 2; dim < GGML_MAX_DIMS; ++dim) {
        tiles *= (uint64_t)ne[dim];
    }
    return tiles;
}

// DRAM bytes of a block-float tensor at the chosen store (exponent bytes included). A coarser store can take fewer
// bytes than the GGML blocks.
inline uint64_t ggml_metalium_block_float_device_bytes(
    const int64_t * ne,
    ggml_metalium_store store)
{
    return ggml_metalium_tile_count(ne) * ggml_metalium_store_tile_bytes(store);
}

inline uint64_t ggml_metalium_block_float_alloc_size_bytes(
    const int64_t * ne,
    ggml_metalium_store store,
    uint64_t ggml_bytes)
{
    const uint64_t device_bytes = ggml_metalium_block_float_device_bytes(ne, store);
    return device_bytes > ggml_bytes ? device_bytes : ggml_bytes;
}

enum class ggml_metalium_storage_override {
    none,
    bfloat8,
    bfloat4,
    gguf,  // the type's GGUF records, decoded by the native op (ttggml::gguf_linear), for the weights its decoder takes
    tq2_0,  // TQ1_0 only: as gguf, with its blocks repacked losslessly into TQ2_0's records at upload
    invalid,
};

inline ggml_metalium_storage_override ggml_metalium_parse_storage_override(const char * environment_value)
{
    if (environment_value == nullptr) {
        return ggml_metalium_storage_override::none;
    }
    if (std::strcmp(environment_value, "BFLOAT8_B") == 0) {
        return ggml_metalium_storage_override::bfloat8;
    }
    if (std::strcmp(environment_value, "BFLOAT4_B") == 0) {
        return ggml_metalium_storage_override::bfloat4;
    }
    if (std::strcmp(environment_value, "GGUF") == 0) {
        return ggml_metalium_storage_override::gguf;
    }
    if (std::strcmp(environment_value, "TQ2_0") == 0) {
        return ggml_metalium_storage_override::tq2_0;
    }
    return ggml_metalium_storage_override::invalid;
}

// The GGUF records type the overrides name for a block-float type (its own as named, else the general one): the type's
// own under GGUF, TQ2_0 for TQ1_0 under TQ2_0, none otherwise. A tensor the native op does not take keeps the
// block-float store.
inline std::optional<ggml_type> ggml_metalium_gguf_records_type(
    ggml_type type,
    ggml_metalium_storage_override own,
    ggml_metalium_storage_override general)
{
    const ggml_metalium_storage_override named = own != ggml_metalium_storage_override::none ? own : general;
    if (named == ggml_metalium_storage_override::gguf) {
        return type;
    }
    if (named == ggml_metalium_storage_override::tq2_0 && type == GGML_TYPE_TQ1_0) {
        return GGML_TYPE_TQ2_0;
    }
    return std::nullopt;
}

// Q8_0 expert stacks under the GGUF rule (GGML_METALIUM_Q8_0_EXPERTS_GGUF, default on, =0 off): the native stacked op in
// place of the BFLOAT8_B sparse matmul, the same bytes a value.
inline bool ggml_metalium_q8_0_experts_gguf()
{
    static const bool on = [] {
        const char * v = std::getenv("GGML_METALIUM_Q8_0_EXPERTS_GGUF");
        return v == nullptr || !(v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

// The types whose weights keep their own GGUF records on Blackhole when no override names a store for them: Q4_0, which
// the native op decodes exactly, at the BFLOAT4_B footprint; IQ4_NL and Q8_0 for expert stacks only
// (ggml_metalium_gguf_rule_stack): IQ4_NL's codebook is not on a block-float grid (BFLOAT4_B experts: Inkling 2 KL -b 1
// 0.0154, native 0.0062); Q8_0 stacks take the native stacked op at decode.
inline bool ggml_metalium_gguf_rule_type(ggml_type type)
{
    return type == GGML_TYPE_Q4_0 || type == GGML_TYPE_IQ4_NL || (type == GGML_TYPE_Q8_0 && ggml_metalium_q8_0_experts_gguf());
}

// Whether the rule (no override) keeps a weight of `type` with `matrices` matrices as its GGUF records: IQ4_NL and Q8_0
// expert stacks only, their dense weights keep their block-float store.
inline bool ggml_metalium_gguf_rule_stack(ggml_type type, int64_t matrices)
{
    return (type != GGML_TYPE_IQ4_NL && type != GGML_TYPE_Q8_0) || matrices > 1;
}

// Dense Q4_K and Q5_K weights (one matrix, not an expert stack) keep their own GGUF records on Blackhole when no override
// names a store for the type, unless GGML_METALIUM_DENSE_GGUF=0: the BFLOAT4_B store of these types rounds every weight
// to ~1.3e-2 NMSE (KLD vs CPU 8-17x that of BFLOAT8_B or the native op on dense models). Expert stacks keep their
// block-float store, which moe_compute packs; a weight the native op does not take keeps the block-float store.
inline bool ggml_metalium_gguf_dense_rule_type(ggml_type type)
{
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K;
}

inline bool ggml_metalium_gguf_dense_rule(ggml_type type, int64_t matrices, bool store_named, bool blackhole, bool switch_on)
{
    return switch_on && blackhole && !store_named && matrices == 1 && ggml_metalium_gguf_dense_rule_type(type);
}

// The GGUF records type holding a block-float type's weights on a device: the overrides' (see above); with none named,
// the type's own on Blackhole for a type the rule keeps native. Any override of the type, its own or the general one,
// turns the rule off.
inline std::optional<ggml_type> ggml_metalium_gguf_store_records_type(
    ggml_type type,
    ggml_metalium_storage_override own,
    ggml_metalium_storage_override general,
    bool blackhole)
{
    const ggml_metalium_storage_override named = own != ggml_metalium_storage_override::none ? own : general;
    if (named == ggml_metalium_storage_override::none) {
        return blackhole && ggml_metalium_gguf_rule_type(type) ? std::optional<ggml_type>(type) : std::nullopt;
    }
    return ggml_metalium_gguf_records_type(type, own, general);
}

// Whether the GGUF store may hold a weight of `matrices` matrices named `name`: one matrix (MUL_MAT's src0) or an
// expert stack ("...exps.weight", read only by MUL_MAT_ID). Other stacks, such as MLA's attn_k_b and attn_v_b, are read
// per head by a batched MUL_MAT, which the native op does not take.
inline bool ggml_metalium_gguf_store_admits_stack(int64_t matrices, std::string_view name)
{
    constexpr std::string_view suffix = "exps.weight";
    return matrices == 1 || (name.size() >= suffix.size() && name.substr(name.size() - suffix.size()) == suffix);
}

// The store the overrides name for a block-float type: the type's own (GGML_METALIUM_<TYPE>_STORAGE_DTYPE), else the
// general one (GGML_METALIUM_QUANT_STORAGE_DTYPE), whose BFLOAT4_B reaches only types no wider than BFLOAT4_B per
// value. The caller refuses an invalid value first.
inline std::optional<ggml_metalium_store> ggml_metalium_block_float_override_store(
    ggml_type type,
    ggml_metalium_storage_override own,
    ggml_metalium_storage_override general)
{
    switch (own) {
        case ggml_metalium_storage_override::bfloat4: return ggml_metalium_store::bfloat4_b;
        case ggml_metalium_storage_override::bfloat8: return ggml_metalium_store::bfloat8_b;
        default: break;
    }
    switch (general) {
        case ggml_metalium_storage_override::bfloat4:
            return ggml_metalium_block_float_class_store(type) == ggml_metalium_store::bfloat4_b
                ? ggml_metalium_store::bfloat4_b : ggml_metalium_block_float_rule_store(type);
        case ggml_metalium_storage_override::bfloat8: return ggml_metalium_store::bfloat8_b;
        default: return std::nullopt;
    }
}

inline std::string ggml_metalium_storage_policy_line(ggml_type type, ggml_metalium_store store,
                                                     bool dense_beside_expert_stacks = false)
{
    return "Metalium runtime storage policy: GGML_TYPE_" + ggml_metalium_type_name_upper(type) +
        (dense_beside_expert_stacks ? " beside expert stacks" : "") + " -> " + ggml_metalium_store_name(store);
}

// Device footprint of one graph on the eager path (no release schedule): a node's result stays allocated until the
// scheduler allocates the next graph, so it is the sum of the materialized results (views alias their source;
// fusion-inert nodes, `skip(node)`, are never computed) plus the inputs the scheduler copies onto the device. `step`
// carries earlier splits' results and the inputs already counted.
inline bool ggml_metalium_graph_footprint_is_view(const ggml_tensor * tensor)
{
    return tensor->view_src != nullptr || tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE ||
        tensor->op == GGML_OP_TRANSPOSE || tensor->op == GGML_OP_PERMUTE;
}

// Working set a FLASH_ATTN_EXT allocates beside its operands and result where operands are realized (q_tokens != 1:
// prefill SDPA, stock-op softcap): each operand read through a view becomes a new DRAM tensor, and the [B, NQ, Sq, Dv]
// output is transposed into ggml's layout, a second result-sized buffer. A cache K or V window is a slice copy unless
// it spans the whole root; V as a dim-prefix of K (MLA) is not realized apart. Decode reads the cache in place.
template <typename Bytes>
inline uint64_t ggml_metalium_attention_working_set_bytes(const ggml_tensor * node, Bytes && bytes)
{
    if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT) {
        return 0;
    }
    const ggml_tensor * q = node->src[0];
    const ggml_tensor * k = node->src[1];
    const ggml_tensor * v = node->src[2];
    if (q == nullptr || k == nullptr || q->ne[1] == 1) {
        return 0;
    }
    const auto realized = [&](const ggml_tensor * t) -> uint64_t {
        return t != nullptr && ggml_metalium_graph_footprint_is_view(t) ? (uint64_t) bytes(t) : 0;
    };
    uint64_t total = (uint64_t) bytes(node) + realized(q) + realized(k) + realized(node->src[3]);
    if (v != nullptr && !(ggml_metalium_graph_footprint_is_view(v) && ggml_metalium_graph_footprint_is_view(k) &&
                          ggml_metalium_read_storage(v) == ggml_metalium_read_storage(k) && v->ne[0] < k->ne[0])) {
        total += realized(v);
    }
    return total;
}

struct ggml_metalium_graph_footprint_step {
    std::unordered_set<const ggml_tensor *> nodes;    // results of this step's splits so far
    std::unordered_set<const ggml_tensor *> inputs;   // inputs copied onto the device so far
    std::vector<const ggml_tensor *> kept;            // the results and inputs counted so far

    void clear()
    {
        nodes.clear();
        inputs.clear();
        kept.clear();
    }
};

template <typename Bytes, typename Skip>
inline uint64_t ggml_metalium_graph_footprint_bytes(ggml_cgraph * graph, Bytes && bytes, Skip && skip,
    ggml_metalium_graph_footprint_step * step = nullptr)
{
    ggml_metalium_graph_footprint_step local;
    ggml_metalium_graph_footprint_step & st = step != nullptr ? *step : local;
    const int n_nodes = ggml_graph_n_nodes(graph);
    uint64_t total = 0;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (ggml_metalium_graph_footprint_is_view(node)) {
            continue;
        }
        st.nodes.insert(node);
        if (!skip(node)) {
            total += bytes(node);
            st.kept.push_back(node);
        }
    }
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (src == nullptr || src->buffer != nullptr || ggml_metalium_graph_footprint_is_view(src) ||
                st.nodes.count(src) != 0) {
                continue;
            }
            if (st.inputs.insert(src).second) {
                total += bytes(src);
                st.kept.push_back(src);
            }
        }
    }
    return total;
}

template <typename Bytes>
inline uint64_t ggml_metalium_graph_footprint_bytes(ggml_cgraph * graph, Bytes && bytes,
    ggml_metalium_graph_footprint_step * step = nullptr)
{
    return ggml_metalium_graph_footprint_bytes(graph, bytes, [](const ggml_tensor *) { return false; }, step);
}

// Footprint one step holds under the activation-release schedule: the device's planned peak. A result is allocated at
// its node (a scheduler copy of another backend's result at the start of the split that first reads it) and released
// after its last reader in the step, only when it is no graph input or output and the step's nodes hold every use of it
// and its views (`uses(tensor)`); a result with exactly one use outside the step is released after the next split's
// first node; other graph inputs, outputs and results with outside uses stay to the step's end. The figure is the graph
// inputs plus the most live at one node: results, copies and the node's working set (`working(node)`, else the largest
// result once more).
struct ggml_metalium_release_footprint {
    using layout = std::array<int64_t, 1 + 2 * GGML_MAX_DIMS>;   // type, ne, nb: a scheduler copy's layout is its source's
    struct held {
        uint64_t bytes = 0;
        size_t from = 0;                       // the position it is allocated at
        size_t last_read = SIZE_MAX;           // the position of its last reader in the step so far
        size_t split = 0;                      // the split it is allocated in
        int32_t graph_uses = 0;                // 0: a copy the scheduler made of another backend's result
        bool kept = false;                     // a graph input or output
        layout shape{};
    };
    std::unordered_map<const ggml_tensor *, held> tensors;          // the results and copies the step allocates
    std::unordered_set<const ggml_tensor *> nodes;                  // every node of the step's splits so far
    std::unordered_set<const ggml_tensor *> inputs;                 // graph inputs the step reads
    std::unordered_map<const ggml_tensor *, int32_t> uses;          // uses by the step's nodes
    std::unordered_map<const ggml_tensor *, std::vector<std::pair<const ggml_tensor *, int32_t>>> views;  // view, its graph uses
    std::vector<size_t> split_start;                                // each split's first position
    std::vector<std::vector<layout>> gap_copies;                    // per split: the copies the nodes before it read
    std::vector<std::pair<size_t, uint64_t>> working;               // position, the modelled working set of its op
    const void * end = nullptr;                                     // past the last node of the previous split
    size_t positions = 0;
    uint64_t input_bytes = 0;
    uint64_t largest = 0;
    uint64_t working_peak = 0;                                      // the largest modelled working set

    static layout layout_of(const ggml_tensor * tensor)
    {
        layout key{};
        key[0] = tensor->type;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            key[1 + d] = tensor->ne[d];
            key[1 + GGML_MAX_DIMS + d] = (int64_t) tensor->nb[d];
        }
        return key;
    }

    bool local(const ggml_tensor * tensor, int32_t graph_uses) const
    {
        const auto it = uses.find(tensor);
        return graph_uses >= 1 && it != uses.end() && it->second == graph_uses;
    }

    bool views_local(const ggml_tensor * tensor) const
    {
        const auto it = views.find(tensor);
        return it == views.end() || std::all_of(it->second.begin(), it->second.end(),
            [this](const std::pair<const ggml_tensor *, int32_t> & view) { return local(view.first, view.second); });
    }

    // the position after which `tensor` is released, `positions` for one that stays to the step's end
    size_t release_after(const ggml_tensor * tensor, const held & h, std::vector<std::vector<bool>> & claimed) const
    {
        const size_t read = h.last_read == SIZE_MAX ? 0 : h.last_read + 1;
        if (h.graph_uses == 0) {
            return h.last_read == SIZE_MAX ? positions : read;
        }
        if (h.kept || !views_local(tensor)) {
            return positions;
        }
        if (local(tensor, h.graph_uses)) {
            return h.last_read == SIZE_MAX ? positions : read;
        }
        const auto it = uses.find(tensor);
        if (h.graph_uses != (it == uses.end() ? 0 : it->second) + 1) {
            return positions;
        }
        for (size_t split = h.split + 1; split < gap_copies.size(); ++split) {
            for (size_t k = 0; k < gap_copies[split].size(); ++k) {
                if (!claimed[split][k] && gap_copies[split][k] == h.shape) {
                    claimed[split][k] = true;
                    return std::max(read, split_start[split] + 1);
                }
            }
        }
        return positions;
    }

    uint64_t bytes() const
    {
        std::vector<std::pair<const ggml_tensor *, const held *>> order;
        order.reserve(tensors.size());
        for (const auto & [tensor, h] : tensors) {
            order.emplace_back(tensor, &h);
        }
        std::sort(order.begin(), order.end(), [](const auto & a, const auto & b) { return a.second->from < b.second->from; });
        std::vector<std::vector<bool>> claimed(gap_copies.size());
        for (size_t split = 0; split < gap_copies.size(); ++split) {
            claimed[split].assign(gap_copies[split].size(), false);
        }
        std::vector<int64_t> delta(positions + 1, 0);
        for (const auto & [tensor, h] : order) {
            const size_t to = std::min(positions, std::max(h->from + 1, release_after(tensor, *h, claimed)));
            if (h->from < to) {
                delta[h->from] += (int64_t) h->bytes;
                delta[to] -= (int64_t) h->bytes;
            }
        }
        // an op's working set is live at its node only; the largest result once more stands in for ops the backend does
        // not model
        std::vector<uint64_t> work(positions, 0);
        for (const auto & [p, w] : working) {
            if (p < positions) {
                work[p] = std::max(work[p], w);
            }
        }
        int64_t live = 0;
        uint64_t peak = largest;
        for (size_t p = 0; p < positions; ++p) {
            live += delta[p];
            peak = std::max(peak, (uint64_t) live + std::max(work[p], largest));
        }
        return input_bytes + peak;
    }

    uint64_t kept_bytes() const
    {
        uint64_t kept = input_bytes + working_peak;
        for (const auto & item : tensors) {
            kept += item.second.bytes;
        }
        return kept;
    }

    void clear() { *this = ggml_metalium_release_footprint(); }
};

template <typename Bytes, typename Skip, typename Uses, typename Working>
inline void ggml_metalium_release_footprint_add(ggml_cgraph * graph, Bytes && bytes, Skip && skip, Uses && uses,
    Working && working, ggml_metalium_release_footprint & step)
{
    using footprint = ggml_metalium_release_footprint;
    const int n_nodes = ggml_graph_n_nodes(graph);
    const size_t split = step.split_start.size();
    const size_t base = step.positions;
    step.split_start.push_back(base);
    step.gap_copies.emplace_back();
    if (step.end != nullptr) {
        for (ggml_tensor ** other = (ggml_tensor **) step.end; other < graph->nodes; ++other) {
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                const ggml_tensor * src = (*other)->src[j];
                if (src != nullptr && src->op == GGML_OP_NONE && src->view_src == nullptr && uses(src) == 0) {
                    step.gap_copies.back().push_back(footprint::layout_of(src));
                }
            }
        }
    }
    step.end = graph->nodes + n_nodes;

    std::unordered_map<const ggml_tensor *, size_t> position;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        position[node] = base + i;
        step.nodes.insert(node);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (node->src[j] != nullptr) {
                step.uses[node->src[j]]++;
            }
        }
        if (ggml_metalium_graph_footprint_is_view(node)) {
            step.views[ggml_metalium_read_storage(node)].emplace_back(node, uses(node));
        } else if (!skip(node) && ggml_metalium_node_computes(node)) {
            footprint::held h;
            h.bytes = bytes(node);
            h.from = base + i;
            h.split = split;
            h.graph_uses = uses(node);
            h.kept = (node->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) != 0;
            h.shape = footprint::layout_of(node);
            step.largest = std::max(step.largest, h.bytes);
            step.tensors.emplace(node, h);
            const uint64_t w = working(node);
            if (w != 0) {
                step.working.emplace_back(base + i, w);
                step.working_peak = std::max(step.working_peak, w);
            }
        }
    }
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (src == nullptr || src->buffer != nullptr || ggml_metalium_graph_footprint_is_view(src) ||
                step.nodes.count(src) != 0 || step.tensors.count(src) != 0) {
                continue;
            }
            if (uses(src) != 0) {
                if (step.inputs.insert(src).second) {
                    step.input_bytes += bytes(src);
                }
                continue;
            }
            footprint::held h;
            h.bytes = bytes(src);
            h.from = base;
            h.split = split;
            step.tensors.emplace(src, h);
        }
    }
    for (const auto & [producer, reader] : ggml_metalium_release_last_readers(graph, skip)) {
        const auto held = step.tensors.find(producer);
        if (held != step.tensors.end()) {
            held->second.last_read = position.at(reader);
        }
    }
    step.positions += n_nodes;
}

template <typename Bytes, typename Skip, typename Uses>
inline void ggml_metalium_release_footprint_add(ggml_cgraph * graph, Bytes && bytes, Skip && skip, Uses && uses,
    ggml_metalium_release_footprint & step)
{
    ggml_metalium_release_footprint_add(graph, bytes, skip, uses, [](const ggml_tensor *) { return (uint64_t) 0; }, step);
}

// The scheduler hands a backend the splits of one compute graph as views into one node array, so within a graph each
// split starts at a higher node pointer; a lower or equal pointer, another hash set, or a compute in between starts the
// next step. The peak is two live terms: the room the release schedule needs (the largest step's released figure) and
// one retained capture, the largest step whose kept footprint fits the trace byte bound (`trace_bound`), which stays
// bound while the next prompt's step runs under the schedule.
struct ggml_metalium_graph_footprint_tracker {
    const void * keys = nullptr;
    const void * nodes = nullptr;
    bool open = false;
    uint64_t closed_released = 0;   // the largest released figure of the steps before the one in `step`
    uint64_t closed_captured = 0;   // the largest captured() of those steps
    uint64_t steps = 0;
    uint64_t trace_bound = 0;
    ggml_metalium_release_footprint step;

    uint64_t captured() const
    {
        const uint64_t kept = step.kept_bytes();
        return kept <= trace_bound ? kept : 0;
    }

    bool begin_split(const void * graph_keys, const void * split_nodes)
    {
        const bool fresh = !open || graph_keys != keys || split_nodes <= nodes;
        if (fresh) {
            closed_released = released_peak();
            closed_captured = std::max(closed_captured, captured());
            keys = graph_keys;
            step.clear();
            open = true;
            ++steps;
        }
        nodes = split_nodes;
        return fresh;
    }

    uint64_t released_peak() const { return std::max(closed_released, step.bytes()); }

    uint64_t peak() const { return released_peak() + std::max(closed_captured, captured()); }

    void close() { open = false; }
};

// The prefill SDPA's chunk ceiling (tokens per axis, a power of two). A cache wider than the reader takes is written on
// the device (ggml_metalium_kv_update_l1_bytes) and read back as token rows by the CPU attention.
constexpr uint32_t GGML_METALIUM_SDPA_PREFILL_MAX_CHUNK = 256;

// sdpa_decode's rules on the K and V widths, for a KEY/VALUE pair (head_dim_v == head_dim_k) and for the MLA call,
// whose V is the first head_dim_v columns of each K row. Widths in tiles, V at most as wide as K; the output matmul
// walks vDHt / min(vDHt, dst) subblocks with dst = 8 at the bf16 destination (an integer division nothing checks), so
// above 8 tiles vDHt must be a multiple of 8. K's width has no rule of its own. The output subblocks must also cover
// the query-head tiles (ggml_metalium_sdpa_decode_output_splits). nullptr admits; a refusal names its rule.
inline const char * ggml_metalium_sdpa_decode_head_dim_refusal(uint32_t head_dim_k, uint32_t head_dim_v, uint32_t query_heads,
    uint32_t dst_tiles = GGML_METALIUM_SDPA_DECODE_DST_TILES)
{
    if (head_dim_k == 0 || head_dim_k % 32 != 0 || head_dim_v == 0 || head_dim_v % 32 != 0) {
        return "k and v head_dim must be multiples of 32: the decode kernel counts them in tiles";
    }
    if (head_dim_v > head_dim_k) {
        return "v head_dim must not exceed k head_dim: the decode kernel reads V as the first head_dim_v columns of each K row";
    }
    const uint32_t vdht = head_dim_v / 32;
    if (vdht > dst_tiles && vdht % dst_tiles != 0) {
        return "v head_dim / 32 must be at most the destination tiles (8, 4 with fp32 accumulation) or a multiple of them: the width of the output matmul's subblocks";
    }
    if (!ggml_metalium_sdpa_decode_output_splits(query_heads, head_dim_v, dst_tiles)) {
        return "the query-head tiles (q heads / 32, rounded up) must be a multiple of the output matmul's subblock height, min(those tiles, destination tiles / v head_dim tiles): the decode kernel waits forever for rows a remainder leaves unwritten";
    }
    return nullptr;
}
