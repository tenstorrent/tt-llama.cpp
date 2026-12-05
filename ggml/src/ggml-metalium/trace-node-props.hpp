// SPDX-License-Identifier: MIT

#pragma once

// The per-node identity a captured trace is keyed and recognised by (trace.cpp, ggml-metalium.cpp's recognise), on ggml
// alone so the no-device contracts test can build and compare it.

#include "ggml.h"
#include "../ggml-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// What a captured trace bakes for one graph node: the node itself, its op, type, shape, strides, params and flags, its data
// slot, every source tensor with its slot, type, shape and strides, and its readers as the graph was built (the fusion plan
// reads them). The tensor identities matter: with a host KV cache the per-layer splits that carry no weights have the same
// ops, shapes and slots, and only the tensors tell layer i from layer j. Compared bytewise, so every byte is written.
struct metalium_trace_node_props {
    const ggml_tensor * node;
    int32_t op;
    int32_t type;
    int32_t flags;
    int32_t n_src;
    int64_t uses;       // readers as the graph was built; -1 when the graph carries no use counts
    size_t view_offs;
    const void * data;
    int64_t ne[GGML_MAX_DIMS];
    size_t nb[GGML_MAX_DIMS];
    int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    struct {
        const ggml_tensor * tensor;
        const void * data;
        int64_t type;
        int64_t ne[GGML_MAX_DIMS];
        size_t nb[GGML_MAX_DIMS];
    } src[GGML_MAX_SRC];

    bool operator==(const metalium_trace_node_props& other) const {
        return std::memcmp(this, &other, sizeof(*this)) == 0;
    }
};
static_assert(std::is_trivially_copyable_v<metalium_trace_node_props> && std::is_standard_layout_v<metalium_trace_node_props>);
static_assert(sizeof(metalium_trace_node_props) % sizeof(uint64_t) == 0);

// Readers of node i as the graph was built, the count the fusion planner reads; -1 for a graph without use counts, whose
// readers are the sources the props already hold.
inline int64_t metalium_graph_node_uses(const ggml_cgraph* g, int i) {
    const ggml_hash_set& set = g->visited_hash_set;
    if(g->use_counts == nullptr || set.keys == nullptr || set.used == nullptr || set.size == 0) {
        return -1;
    }
    return ggml_node_get_use_count(g, i);
}

// Node i's props up to its last source, the bytes this writes (zeroed first) and returns. The rest is zero in props built
// whole: two props whose bytes up to one node's last source agree agree.
inline size_t metalium_trace_node_props_of(const ggml_cgraph* g, int i, metalium_trace_node_props& p) {
    const ggml_tensor* n = g->nodes[i];
    int last = GGML_MAX_SRC - 1;
    while(last >= 0 && n->src[last] == nullptr) last--;
    const size_t size = offsetof(metalium_trace_node_props, src) + (size_t)(last + 1) * sizeof(p.src[0]);
    std::memset(&p, 0, size);
    p.node = n;
    p.op = n->op;
    p.type = n->type;
    p.flags = n->flags;
    p.uses = metalium_graph_node_uses(g, i);
    p.view_offs = n->view_offs;
    p.data = n->data;
    std::memcpy(p.ne, n->ne, sizeof(p.ne));
    std::memcpy(p.nb, n->nb, sizeof(p.nb));
    std::memcpy(p.op_params, n->op_params, sizeof(p.op_params));
    for(int j = 0; j < GGML_MAX_SRC; j++) {
        const ggml_tensor* s = n->src[j];
        if(s == nullptr) continue;
        p.n_src++;
        p.src[j].tensor = s;
        p.src[j].data = s->data;
        p.src[j].type = s->type;
        std::memcpy(p.src[j].ne, s->ne, sizeof(p.src[j].ne));
        std::memcpy(p.src[j].nb, s->nb, sizeof(p.src[j].nb));
    }
    return size;
}

// Whether node i of `g` has the props `p` holds, as a memcmp of metalium_trace_node_props_of(g, i) against `p` would say for
// props built whole (zero past the node's last source), without building them: the fields first, the use count last.
inline bool metalium_trace_node_props_match(const ggml_cgraph * g, int i, const metalium_trace_node_props & p) {
    const ggml_tensor * n = g->nodes[i];
    if(p.node != n || p.op != (int32_t) n->op || p.type != (int32_t) n->type || p.flags != n->flags || p.view_offs != n->view_offs ||
       p.data != n->data || std::memcmp(p.ne, n->ne, sizeof(p.ne)) != 0 || std::memcmp(p.nb, n->nb, sizeof(p.nb)) != 0 ||
       std::memcmp(p.op_params, n->op_params, sizeof(p.op_params)) != 0) {
        return false;
    }
    int32_t n_src = 0;
    for(int j = 0; j < GGML_MAX_SRC; j++) {
        const ggml_tensor * s = n->src[j];
        const auto & q = p.src[j];
        if(s == nullptr) {
            // a slot the node leaves empty is all zero in the props, before its last source and after
            if(q.tensor != nullptr || q.data != nullptr || q.type != 0) return false;
            continue;
        }
        n_src++;
        if(q.tensor != s || q.data != s->data || q.type != (int64_t) s->type || std::memcmp(q.ne, s->ne, sizeof(q.ne)) != 0 ||
           std::memcmp(q.nb, s->nb, sizeof(q.nb)) != 0) {
            return false;
        }
    }
    return n_src == p.n_src && p.uses == metalium_graph_node_uses(g, i);
}

// One node array's graph as a pass last saw it, and what the pass worked out from its content. `epoch` is the backend's tensor
// epoch (g_metalium_tensor_epoch): it moves whenever a buffer of the backend is made, reset or freed, or a tensor is
// initialised in one, so every graph allocation moves it, a rebuilt graph's included even where its tensors land at the
// addresses they had. While it has not moved and the array holds the same node pointers, every node has the content it had and
// what is kept here still holds. A graph changed in place with no allocation is not seen; recognise compares the full content
// every GGML_METALIUM_GRAPH_SAME_CHECK_EVERY passes and says so.
struct metalium_graph_seen {
    uint64_t epoch = 0;
    std::vector<ggml_tensor *> nodes;
    uint64_t same_passes = 0;                   // passes that found the graph the same since the record was made
    std::optional<uint64_t> recognised;         // the captured key whose props this content matched node for node
    std::optional<std::vector<std::pair<ggml_tensor *, bool>>> inputs;   // the settle's step inputs, each with "a computed node reads it"
    std::optional<std::vector<ggml_tensor *>> results;   // the nodes whose results a step's start may find still bound
    std::optional<bool> head_dim_512;           // a FLASH_ATTN_EXT of head dim 512
    std::optional<bool> release_needed;         // a node that needs the activation-release schedule
};

// Whether `seen` still describes `g` at `epoch`. A record that does not is made again, empty, for `g` at `epoch`.
inline bool metalium_graph_seen_same(metalium_graph_seen & seen, const ggml_cgraph * g, uint64_t epoch) {
    const size_t n = g->n_nodes > 0 ? (size_t) g->n_nodes : 0;
    if(seen.epoch == epoch && seen.nodes.size() == n && (n == 0 || std::memcmp(seen.nodes.data(), g->nodes, n * sizeof(ggml_tensor *)) == 0)) {
        seen.same_passes++;
        return true;
    }
    seen = metalium_graph_seen{};
    seen.epoch = epoch;
    seen.nodes.assign(g->nodes, g->nodes + n);
    return false;
}

// GGML_METALIUM_GRAPH_DIGEST (default on): a compact, exact record of a node array's graph, made when recognise's full compare
// matched a captured key, so the next pass of the same array is checked against it instead of against the full props.
// The node and leaf counts and array bases, the hash set's used slots, keys and reader counts; per node: the node, its op, type, flags, data, view_offs, view_src,
// buffer, extra, shape, strides, op params and source pointers; per leaf: the leaf, its type, data, view_offs, view_src,
// buffer, extra, shape and strides. Every source of every
// node is a node of the graph or recorded as an outside source (a leaf, a weight, an input), so a source's data, type, shape
// and strides are compared as that tensor's own: what the full props hold per source slot is covered. Stricter than the props where it
// adds view_src and buffer. On any mismatch the pass takes the full compare.
struct metalium_graph_digest_node {
    const ggml_tensor * node;
    const void * data;
    const ggml_tensor * view_src;
    const void * buffer;
    const void * extra;
    size_t view_offs;
    int32_t op;
    int32_t type;
    int32_t flags;
    int32_t pad;
    int64_t ne[GGML_MAX_DIMS];
    size_t nb[GGML_MAX_DIMS];
    int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    const ggml_tensor * src[GGML_MAX_SRC];
};
static_assert(std::is_trivially_copyable_v<metalium_graph_digest_node> && std::is_standard_layout_v<metalium_graph_digest_node>);

struct metalium_graph_digest_leaf {
    const ggml_tensor * leaf;
    const void * data;
    const ggml_tensor * view_src;
    const void * buffer;
    const void * extra;
    size_t view_offs;
    int64_t type;
    int64_t ne[GGML_MAX_DIMS];
    size_t nb[GGML_MAX_DIMS];
};
static_assert(std::is_trivially_copyable_v<metalium_graph_digest_leaf> && std::is_standard_layout_v<metalium_graph_digest_leaf>);

inline void metalium_graph_digest_node_of(const ggml_cgraph * g, int i, metalium_graph_digest_node & d) {
    const ggml_tensor * n = g->nodes[i];
    std::memset(&d, 0, sizeof(d));
    d.node = n;
    d.data = n->data;
    d.view_src = n->view_src;
    d.buffer = n->buffer;
    d.extra = n->extra;
    d.view_offs = n->view_offs;
    d.op = n->op;
    d.type = n->type;
    d.flags = n->flags;
    std::memcpy(d.ne, n->ne, sizeof(d.ne));
    std::memcpy(d.nb, n->nb, sizeof(d.nb));
    std::memcpy(d.op_params, n->op_params, sizeof(d.op_params));
    for(int j = 0; j < GGML_MAX_SRC; j++) d.src[j] = n->src[j];
}

inline void metalium_graph_digest_leaf_of(const ggml_tensor * t, metalium_graph_digest_leaf & d) {
    std::memset(&d, 0, sizeof(d));
    d.leaf = t;
    d.data = t->data;
    d.view_src = t->view_src;
    d.buffer = t->buffer;
    d.extra = t->extra;
    d.view_offs = t->view_offs;
    d.type = t->type;
    std::memcpy(d.ne, t->ne, sizeof(d.ne));
    std::memcpy(d.nb, t->nb, sizeof(d.nb));
}

struct metalium_graph_digest {
    uint64_t key = 0;                                   // the captured key whose full props this graph matched
    const void * nodes_base = nullptr;                  // the node and leaf arrays
    const void * leafs_base = nullptr;
    std::vector<metalium_graph_digest_node> nodes;
    std::vector<metalium_graph_digest_leaf> leafs;
    std::vector<metalium_graph_digest_leaf> outside;   // the sources that are no node of the graph, by first use
    // The reader counts (props' uses) as the graph's hash set and use-count table hold them, compared whole in place of a hash
    // lookup per node: equal used slots, keys and counts give every node the count it had. A split graph shares the full graph's
    // table, so readers in other splits are compared too (stricter than per-node counts of this split's nodes).
    const void * hash_keys_base = nullptr;
    const void * use_counts_base = nullptr;
    std::vector<ggml_bitset_t> hash_used;
    std::vector<const ggml_tensor *> hash_keys;        // the used slots' keys, in slot order
    std::vector<int32_t> use_counts;                    // the used slots' counts, in slot order
    std::optional<std::vector<std::pair<ggml_tensor *, bool>>> inputs;   // the input settle's scan of this graph
    // The per-pass scans' node lists of this graph, made on the pass that has none and reused while the record matches: the
    // nodes metalium_release_stale_step_results visits (op, view_src, extra and buffer: fields of the record) and the nodes a
    // replay's metalium_drop_host_copies clears (op, view_src and the written tensor's extra: fields of the record)
    std::optional<std::vector<ggml_tensor *>> stale_nodes;
    std::optional<std::vector<ggml_tensor *>> written_nodes;
    uint64_t hits = 0;
};

// The record of `g`: its nodes and leaves, and every source of a node that is no node of `g` (a weight, an input, a cache: the
// scheduler's split graphs carry no leaves) in the order of first use. Sources that are nodes are compared as nodes.
inline bool metalium_graph_digest_make(const ggml_cgraph * g, metalium_graph_digest & out) {
    std::vector<const ggml_tensor *> nodes(g->nodes, g->nodes + g->n_nodes);
    std::sort(nodes.begin(), nodes.end());
    std::vector<const ggml_tensor *> outside;
    std::vector<const ggml_tensor *> seen_outside;
    for(int i = 0; i < g->n_nodes; i++) {
        for(const ggml_tensor * s : g->nodes[i]->src) {
            if(s == nullptr || std::binary_search(nodes.begin(), nodes.end(), s)) continue;
            const auto at = std::lower_bound(seen_outside.begin(), seen_outside.end(), s);
            if(at != seen_outside.end() && *at == s) continue;
            seen_outside.insert(at, s);
            outside.push_back(s);
        }
    }
    out.nodes_base = g->nodes;
    out.leafs_base = g->leafs;
    const ggml_hash_set & set = g->visited_hash_set;
    out.hash_keys_base = set.keys;
    out.use_counts_base = g->use_counts;
    out.hash_used.clear();
    out.hash_keys.clear();
    out.use_counts.clear();
    if(set.keys != nullptr && set.used != nullptr && g->use_counts != nullptr) {
        out.hash_used.assign(set.used, set.used + ggml_bitset_size(set.size));
        for(size_t slot = 0; slot < set.size; slot++) {
            if(ggml_bitset_get(set.used, slot)) {
                out.hash_keys.push_back(set.keys[slot]);
                out.use_counts.push_back(g->use_counts[slot]);
            }
        }
    }
    out.nodes.resize((size_t) g->n_nodes);
    for(int i = 0; i < g->n_nodes; i++) metalium_graph_digest_node_of(g, i, out.nodes[i]);
    out.leafs.resize((size_t) g->n_leafs);
    for(int i = 0; i < g->n_leafs; i++) metalium_graph_digest_leaf_of(g->leafs[i], out.leafs[i]);
    out.outside.resize(outside.size());
    for(size_t i = 0; i < outside.size(); i++) metalium_graph_digest_leaf_of(outside[i], out.outside[i]);
    return true;
}

// Whether `g` is the graph `d` recorded, field for field. Equal nodes hold the same source pointers, so the recorded outside
// sources are the graph's own; each is compared at its current fields. `why`, where given, names the first difference.
inline bool metalium_graph_digest_matches(const ggml_cgraph * g, const metalium_graph_digest & d, std::string * why = nullptr) {
    const auto differ = [&](const char * what, int64_t at, const ggml_tensor * t) {
        if(why != nullptr) {
            *why = std::string(what) + " " + std::to_string(at) + (t != nullptr ? std::string(" '") + t->name + "'" : std::string());
        }
        return false;
    };
    if(d.nodes.size() != (size_t) g->n_nodes || d.leafs.size() != (size_t) g->n_leafs) return differ("counts", g->n_nodes, nullptr);
    if(d.nodes_base != (const void *) g->nodes || d.leafs_base != (const void *) g->leafs) return differ("array bases", 0, nullptr);
    {
        const ggml_hash_set & set = g->visited_hash_set;
        if(d.hash_keys_base != (const void *) set.keys || d.use_counts_base != (const void *) g->use_counts) {
            return differ("hash set bases", 0, nullptr);
        }
        if(set.keys != nullptr && set.used != nullptr && g->use_counts != nullptr) {
            if(d.hash_used.size() != ggml_bitset_size(set.size) ||
               std::memcmp(d.hash_used.data(), set.used, d.hash_used.size() * sizeof(ggml_bitset_t)) != 0) {
                return differ("hash set slots", 0, nullptr);
            }
            size_t k = 0;
            for(size_t slot = 0; slot < set.size; slot++) {
                if(!ggml_bitset_get(set.used, slot)) continue;
                if(set.keys[slot] != d.hash_keys[k] || g->use_counts[slot] != d.use_counts[k]) return differ("reader count", (int64_t) slot, nullptr);
                k++;
            }
        } else if(!d.hash_used.empty()) {
            return differ("hash set", 0, nullptr);
        }
    }
    metalium_graph_digest_node n;
    for(int i = 0; i < g->n_nodes; i++) {
        metalium_graph_digest_node_of(g, i, n);
        if(std::memcmp(&n, &d.nodes[i], sizeof(n)) != 0) {
            if(why == nullptr) return false;
            const metalium_graph_digest_node & r = d.nodes[i];
            const char * f = n.node != r.node ? "node" : n.data != r.data ? "data" : n.view_src != r.view_src ? "view_src"
                : n.buffer != r.buffer ? "buffer" : n.extra != r.extra ? "extra" : n.view_offs != r.view_offs ? "view_offs"
                : n.op != r.op ? "op" : n.type != r.type ? "type" : n.flags != r.flags ? "flags"
                : std::memcmp(n.ne, r.ne, sizeof(n.ne)) != 0 ? "ne" : std::memcmp(n.nb, r.nb, sizeof(n.nb)) != 0 ? "nb"
                : std::memcmp(n.op_params, r.op_params, sizeof(n.op_params)) != 0 ? "op_params" : "src";
            return differ((std::string("node ") + f).c_str(), i, g->nodes[i]);
        }
    }
    metalium_graph_digest_leaf l;
    for(int i = 0; i < g->n_leafs; i++) {
        metalium_graph_digest_leaf_of(g->leafs[i], l);
        if(std::memcmp(&l, &d.leafs[i], sizeof(l)) != 0) return differ("leaf", i, g->leafs[i]);
    }
    for(size_t i = 0; i < d.outside.size(); i++) {
        metalium_graph_digest_leaf_of(d.outside[i].leaf, l);
        if(std::memcmp(&l, &d.outside[i], sizeof(l)) != 0) return differ("outside source", (int64_t) i, d.outside[i].leaf);
    }
    return true;
}
