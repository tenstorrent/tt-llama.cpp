// SPDX-License-Identifier: MIT

// Trace anchors of freed backends (trace_anchor_release.hpp).

#include "trace_anchor_release.hpp"

#include "ggml-metalium-internal.hpp"

#include <mutex>
#include <unordered_set>

namespace {

std::mutex g_anchor_runtimes_mutex;
std::unordered_set<uint64_t> g_live_anchor_runtimes;
uint64_t g_last_anchor_runtime = 0;

}  // namespace

uint64_t ggml_metalium_anchor_runtime_open() {
    std::lock_guard<std::mutex> lock(g_anchor_runtimes_mutex);
    const uint64_t serial = ++g_last_anchor_runtime;
    g_live_anchor_runtimes.insert(serial);
    return serial;
}

void ggml_metalium_anchor_runtime_close(uint64_t serial) {
    std::lock_guard<std::mutex> lock(g_anchor_runtimes_mutex);
    g_live_anchor_runtimes.erase(serial);
}

void ggml_metalium_anchor_record(ggml_tensor_extra_metalium * meta, uint64_t serial) {
    meta->trace_anchor = true;
    std::vector<uint64_t> & runtimes = meta->anchor_runtimes;
    if (serial == 0 || (!runtimes.empty() && runtimes.back() == serial)) {
        return;
    }
    if (std::find(runtimes.begin(), runtimes.end(), serial) == runtimes.end()) {
        runtimes.push_back(serial);
    }
}

bool ggml_metalium_trace_anchor_holds(ggml_tensor_extra_metalium * meta) {
    if (!meta->trace_anchor) {
        return false;
    }
    if (meta->anchor_runtimes.empty()) {
        return true;
    }
    {
        std::lock_guard<std::mutex> lock(g_anchor_runtimes_mutex);
        if (ggml_metalium_trace_anchor_live(meta->anchor_runtimes,
                [](uint64_t serial) { return g_live_anchor_runtimes.count(serial) != 0; })) {
            return true;
        }
    }
    meta->trace_anchor = false;
    meta->anchor_runtimes.clear();
    metalium_log_once("trace anchor: a leaf anchored only by the traces of freed backends takes its stores again");
    return false;
}
