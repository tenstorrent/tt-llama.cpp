// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"
#include "kv-cache.hpp"

#include <algorithm>
#include <unordered_map>
#include <vector>

// RAW/WAR/WAW edges on the leaves a graph writes in place, which GGML's value graph lacks: a reader of a view of a leaf
// has no edge to the SET_ROWS that writes the leaf. Read from graph structure alone, whatever the
// backend holds the leaf as (an adopted KV root, a folded store or plain memory): a computed node over view_src writes
// the leaf behind it (a SET_ROWS its destination, a CPY its src[1], an in-place ROPE or SCALE its src[0]), and every
// node that computes, in-place ops included, reads the leaves behind its other sources, a write's result among them.
template <typename AddEdge>
void metalium_add_kv_resource_hazards(
        const std::vector<ggml_tensor *> & nodes,
        AddEdge && add_edge) {
    std::unordered_map<const ggml_tensor *, int> last_writer;
    std::unordered_map<const ggml_tensor *, std::vector<int>> readers_since_write;

    for (int index = 0; index < static_cast<int>(nodes.size()); ++index) {
        ggml_tensor * node = nodes[index];
        if (node == nullptr) {
            continue;
        }
        const bool computes = node->op != GGML_OP_NONE && !metalium_is_lazy_alias(node);
        const ggml_tensor * write_resource = computes && node->view_src != nullptr ? ggml_metalium_storage_leaf(node) : nullptr;
        const int written_source = node->op == GGML_OP_SET_ROWS ? 2 : node->op == GGML_OP_CPY ? 1 : -1;

        std::vector<const ggml_tensor *> read_resources;
        if ((computes && ggml_nelements(node) != 0) || write_resource != nullptr) {
            for (int source = 0; source < GGML_MAX_SRC; ++source) {
                const ggml_tensor * resource = source != written_source ? ggml_metalium_storage_leaf(node->src[source]) : nullptr;
                if (resource != nullptr &&
                    std::find(read_resources.begin(), read_resources.end(), resource) == read_resources.end()) {
                    read_resources.push_back(resource);
                }
            }
        }

        for (const ggml_tensor * resource : read_resources) {
            const auto writer = last_writer.find(resource);
            if (writer != last_writer.end()) {
                add_edge(writer->second, index);
            }
            readers_since_write[resource].push_back(index);
        }

        if (write_resource == nullptr) {
            continue;
        }

        const auto readers = readers_since_write.find(write_resource);
        if (readers != readers_since_write.end()) {
            for (int reader : readers->second) {
                if (reader != index) {
                    add_edge(reader, index);
                }
            }
            readers->second.clear();
        }

        const auto writer = last_writer.find(write_resource);
        if (writer != last_writer.end()) {
            add_edge(writer->second, index);
        }
        last_writer[write_resource] = index;
    }
}
