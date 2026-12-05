// SPDX-License-Identifier: MIT

// Trace anchors of freed backends. A capture marks every device tensor its graph reads as a trace anchor: the trace reads
// it at its address, so its store is not rebuilt. A weight leaf outlives the backend whose capture marked it; each capture
// records its backend's runtime on the anchor, and once every recording runtime is freed the anchor is dropped, so a later
// backend builds the weight's stores afresh.

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

struct ggml_tensor_extra_metalium;

// A backend runtime's serial for the anchors its captures record, live until ggml_metalium_anchor_runtime_close.
uint64_t ggml_metalium_anchor_runtime_open();
void ggml_metalium_anchor_runtime_close(uint64_t serial);

// Marks the tensor a trace anchor read by a capture of runtime `serial` (0 records no runtime: the mark is kept).
void ggml_metalium_anchor_record(ggml_tensor_extra_metalium * meta, uint64_t serial);

// Whether the tensor's trace anchor keeps its store as is; an anchor only freed runtimes recorded is dropped here.
bool ggml_metalium_trace_anchor_holds(ggml_tensor_extra_metalium * meta);

// Whether a trace anchor still holds its tensor: some runtime that recorded it (`runtimes`) is `live`; an empty set holds.
template <typename Live>
inline bool ggml_metalium_trace_anchor_live(const std::vector<uint64_t> & runtimes, Live live)
{
    if (runtimes.empty()) {
        return true;
    }
    return std::any_of(runtimes.begin(), runtimes.end(), live);
}
