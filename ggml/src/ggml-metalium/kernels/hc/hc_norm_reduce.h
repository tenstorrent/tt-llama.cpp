// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

// Data-movement helpers of the hyper-connection stream norms' cross-core reduce: the 32 x 32 FP32 tile's element order
// (four 16 x 16 faces) and the moves of a whole staged tile and of a semaphore increment to another core.

namespace hc_norm_reduce {

constexpr uint32_t face = 16;
constexpr uint32_t tile_words = 4 * face * face;
constexpr uint32_t tile_bytes_f32 = tile_words * 4;

// The element index of (row, col) in a 32 x 32 tile of four 16 x 16 faces.
constexpr uint32_t element(uint32_t row, uint32_t col) {
    return ((row / face) * 2 + col / face) * face * face + (row % face) * face + col % face;
}

inline void zero_tile(uint32_t addr) {
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < tile_words; ++i) {
        t[i] = 0;
    }
}

// Column 0 of the FP32 tile at `from` (a row reduce's sums) as row `row` of the FP32 tile at `to`.
inline void column0_to_row(uint32_t to, uint32_t from, uint32_t row) {
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to);
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from);
    for (uint32_t r = 0; r < 2 * face; ++r) {
        dst[element(row, r)] = src[element(r, 0)];
    }
}

// Row `row` of the FP32 tile at `from` as column 0 of the FP32 tile at `to` (the other columns left as they are).
inline void row_to_column0(uint32_t to, uint32_t from, uint32_t row) {
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to);
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from);
    for (uint32_t r = 0; r < 2 * face; ++r) {
        dst[element(r, 0)] = src[element(row, r)];
    }
}

// The FP32 tile at `from` written to `to` on core (x, y), then that core's semaphore at `sem_addr` incremented once (the
// increment travels behind the data on the same NoC).
inline void send_tile_then_signal(uint32_t from, uint32_t x, uint32_t y, uint32_t to, uint32_t sem_addr) {
    noc_async_write(from, get_noc_addr(x, y, to), tile_bytes_f32);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x, y, sem_addr), 1);
}

}  // namespace hc_norm_reduce
