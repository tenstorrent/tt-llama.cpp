// SPDX-License-Identifier: MIT

#pragma once

// GGML_METALIUM_TP: the shadows' buffer grows. A cached split (plan and shadow) points into the graph graph_optimize saw,
// and the caller may have freed that graph's context since (a ggml context frees without a call into the backend), so
// only the splits of the step being planned, and splits that own their graph, are placed again. Every other cached split leaves the cache without its
// graph being read (it releases its own shadow tensors only) and plans again at its graph's next graph_optimize.
//
// Split: `arena` (null when not placed), `place(buffer)` and `unplace()`; its destructor unplaces it.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// `step`: the splits of the step being planned (null entries ignored). `finish`: waits for the passes that may still read
// the buffer, called once when a split is placed in it. `reallocate`: frees the buffer and returns the larger one.
// Returns how many splits were placed again.
template <typename Split, typename Finish, typename Reallocate>
size_t ggml_metalium_tp_arena_grow(std::unordered_map<uint64_t, std::shared_ptr<Split>> & cached,
                                   const std::vector<Split *> & step, Finish && finish, Reallocate && reallocate) {
    std::unordered_set<const Split *> members;
    std::vector<Split *> again;
    bool placed = false;
    for (Split * split : step) {
        if (split == nullptr || !members.insert(split).second) {
            continue;
        }
        if (split->arena != nullptr) {
            again.push_back(split);
            placed = true;
        }
    }
    for (const auto & entry : cached) {
        placed = placed || entry.second->arena != nullptr;
        // a split that owns its graph (a row-bucket shadow) reads no graph of the caller's: it stays and is placed again
        if constexpr (requires { entry.second->self_contained(); }) {
            if (entry.second->self_contained() && members.insert(entry.second.get()).second && entry.second->arena != nullptr) {
                again.push_back(entry.second.get());
            }
        }
    }
    if (placed) {
        finish();
    }
    std::erase_if(cached, [&members](const auto & entry) {
        if (members.count(entry.second.get()) != 0) {
            return false;
        }
        entry.second->unplace();
        return true;
    });
    for (Split * split : again) {
        split->unplace();
    }
    auto buffer = reallocate();
    for (Split * split : again) {
        split->place(buffer);
    }
    return again.size();
}
