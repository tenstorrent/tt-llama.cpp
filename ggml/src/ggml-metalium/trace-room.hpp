// SPDX-License-Identifier: MIT

#pragma once

// Lent room for a trace capture. The capture plan keeps the release schedule's planned room free beside a retained
// trace. On a nearly full device that room and a small decode trace together exceed the free DRAM, so every
// decode capture is refused, and refusing does not make the room. A trace the room refused is captured anyway when it
// fits and holds no more than the trace byte bound; a later step short of its planned room evicts it
// (metalium_trace_reclaim_lent_room).

#include <cstdint>

struct ggml_metalium_trace_room_terms {
    uint64_t planned = 0;         ///< the capture's footprint (held results, largest result, command buffer, temporaries)
    uint64_t largest = 0;         ///< its largest single allocation
    uint64_t kept_room = 0;       ///< the release schedule's planned room
    uint64_t kept_results = 0;    ///< the results the capture keeps bound for its replays
    uint64_t free_bytes = 0;      ///< free DRAM, all banks
    uint64_t largest_block = 0;   ///< largest free block, all banks
    uint64_t bound = 0;           ///< the trace byte bound
};

// True when the strict rule refuses the room and the trace may be lent it.
inline bool ggml_metalium_trace_room_lend(const ggml_metalium_trace_room_terms & t) {
    const uint64_t own = t.planned + t.kept_results;
    if (own + t.kept_room <= t.free_bytes) {
        return false;   // the strict rule admits it
    }
    return t.largest <= t.largest_block && own <= t.free_bytes && own <= t.bound;
}

// A TP shadow's own tensors live in a buffer no scheduler reset clears, so a result a captured pass left on its extra
// stays allocated after the trace goes. Outside the compute in flight, such a result is dropped before traces are
// evicted for room: a computed, owning tensor that is not a cache.
inline bool ggml_metalium_trace_shadow_result_droppable(bool has_extra, bool computes, bool cache, bool view) {
    return has_extra && computes && !cache && !view;
}

// What evicting a trace gives back: its command buffer and reservation, plus the results it pinned, which only go
// when nothing else holds them (`shadow_dropped`: the shadow's extras were dropped first).
inline uint64_t ggml_metalium_trace_room_freed(uint64_t command_and_reserved, uint64_t pinned_results, bool shadow_dropped) {
    return command_and_reserved + (shadow_dropped ? pinned_results : 0);
}

// The bytes the lent traces give back at a step's first compute: what the step's planned room is short of.
inline uint64_t ggml_metalium_trace_room_reclaim(uint64_t step_room, uint64_t free_bytes) {
    return step_room > free_bytes ? step_room - free_bytes : 0;
}
