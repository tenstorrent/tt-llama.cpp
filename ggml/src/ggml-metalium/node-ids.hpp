// SPDX-License-Identifier: MIT

#pragma once

// GGML_METALIUM_NODE_IDS=1: one log line per executed node with the ttnn device-operation ids its programs took
// ([first, end)), so a device profile's programs (run host ID) can be joined to graph nodes without Tracy. Off by default.

#include "compute-policy.hpp"
#include "ggml.h"
#include "../ggml-impl.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

inline bool ggml_metalium_node_ids_on()
{
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_NODE_IDS");
    return on;
}

inline void ggml_metalium_node_ids_log(const ggml_tensor * node, int index, int64_t first, int64_t end, bool capturing)
{
    GGML_LOG_INFO("Metalium node ids: %d %s %s [%lld,%lld,%lld,%lld] %lld %lld%s\n", index, ggml_op_desc(node), node->name,
                 (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2], (long long) node->ne[3],
                 (long long) first, (long long) end, capturing ? " capture" : "");
}
