// SPDX-License-Identifier: MIT

#pragma once

// Whether a retained trace may replay over the L1 buffers live now. tt-metal checks a program's circular buffers against
// the lowest live L1 buffer when the program is enqueued, eagerly or under capture, and not when a trace replays. A
// buffer placed in L1 after the capture, below the lowest one live then (the GlobalSemaphores a collective's first call
// creates, an L1 result), can lie in the circular buffer range of a program the trace holds, and a replay overwrites it.
// A trace is current while the lowest live L1 address is at or above the one at its capture; else it is given back and
// captured again over the current L1. GGML_METALIUM_TRACE_L1_GUARD=0 replays without the check.

#include <cstdint>
#include <optional>

// `at_capture` and `now`: the lowest occupied compute L1 address per bank, none when no L1 buffer is live.
inline bool ggml_metalium_trace_l1_current(std::optional<uint64_t> at_capture, std::optional<uint64_t> now)
{
    if (!now.has_value()) {
        return true;
    }
    return at_capture.has_value() && *now >= *at_capture;
}
