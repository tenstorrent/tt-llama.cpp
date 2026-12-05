// SPDX-License-Identifier: MIT

#include <cstdint>
#include <type_traits>

#include "hc/hc_norm_reduce.h"

// Reader of the hc_pre_rows program (hc_pre_rows.cpp). The core holds tile columns [col0, col0 + w) of the one tile row.
// Per column tile j: x's tile col0 + j, and for each stream s the gate row's tile s x cols + col0 + j (whole: one request a
// tile), whose row 0 (the stream's 32 values) is laid out as row s of gate tile j (the other rows 0). Once: the mask
// tiles, 1 in rows 0 to hc - 1 (the streams), and 1 in row 0 (the result's row); 0 elsewhere.
// Named compile args: hc, cols, x_tile_bytes, gate_tile_bytes, gate_elem_bytes. Compile args: the x and gate accessors.
// Runtime args: their addresses, col0, w.

namespace {

using hc_norm_reduce::element;
using hc_norm_reduce::face;

// Zero [addr, addr + bytes) from the zeros region by NoC reads (RISC-V stores take ~2 µs a tile).
void zero_l1(uint32_t addr, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, addr + done, bytes - done < MEM_ZEROS_SIZE ? bytes - done : MEM_ZEROS_SIZE);
    }
}

// Row s of the tile at `to` from row 0 of the stored tile at `from` (its top faces' first rows).
template <typename T>
void place_row(uint32_t to, uint32_t from, uint32_t face_bytes, uint32_t s) {
    volatile tt_l1_ptr T* dst = reinterpret_cast<volatile tt_l1_ptr T*>(to);
    volatile tt_l1_ptr T* lo = reinterpret_cast<volatile tt_l1_ptr T*>(from);
    volatile tt_l1_ptr T* hi = reinterpret_cast<volatile tt_l1_ptr T*>(from + face_bytes);
    for (uint32_t c = 0; c < face; ++c) {
        dst[element(s, c)] = lo[c];
        dst[element(s, face + c)] = hi[c];
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t x_tile_bytes = get_named_compile_time_arg_val("x_tile_bytes");
    constexpr uint32_t gate_tile_bytes = get_named_compile_time_arg_val("gate_tile_bytes");
    constexpr uint32_t gate_elem_bytes = get_named_compile_time_arg_val("gate_elem_bytes");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto gate_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_tile_bytes);
    const auto gate = TensorAccessor(gate_args, get_arg_val<uint32_t>(1), gate_tile_bytes);
    const uint32_t col0 = get_arg_val<uint32_t>(2);
    const uint32_t w = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_x = 0, cb_gate = 1, cb_mask = 2, cb_scratch = 3;
    constexpr uint32_t face_bytes = face * face * gate_elem_bytes;
    using T = std::conditional_t<gate_elem_bytes == 4, uint32_t, uint16_t>;

    const uint32_t scratch = get_write_ptr(cb_scratch);
    cb_reserve_back(cb_x, w);
    const uint32_t to_x = get_write_ptr(cb_x);
    for (uint32_t j = 0; j < w; ++j) {
        noc_async_read_page(col0 + j, x, to_x + j * x_tile_bytes);
        for (uint32_t s = 0; s < hc; ++s) {
            const uint32_t page = s * cols + col0 + j;
            noc_async_read_page(page, gate, scratch + (j * hc + s) * gate_tile_bytes);
        }
    }
    // the masks' and the gate tiles' zeros with the reads; their rows once everything lands
    cb_reserve_back(cb_mask, 2);
    const uint32_t mask = get_write_ptr(cb_mask);
    zero_l1(mask, 2 * gate_tile_bytes);
    cb_reserve_back(cb_gate, w);
    const uint32_t to_gate = get_write_ptr(cb_gate);
    zero_l1(to_gate, w * gate_tile_bytes);
    noc_async_read_barrier();
    {
        volatile tt_l1_ptr T* m = reinterpret_cast<volatile tt_l1_ptr T*>(mask);
        volatile tt_l1_ptr T* r0 = reinterpret_cast<volatile tt_l1_ptr T*>(mask + gate_tile_bytes);
        const T one = gate_elem_bytes == 4 ? static_cast<T>(0x3F800000u) : static_cast<T>(0x3F80u);
        for (uint32_t c = 0; c < 2 * face; ++c) {
            for (uint32_t s = 0; s < hc; ++s) {
                m[element(s, c)] = one;
            }
            r0[element(0, c)] = one;
        }
    }
    for (uint32_t j = 0; j < w; ++j) {
        for (uint32_t s = 0; s < hc; ++s) {
            place_row<T>(to_gate + j * gate_tile_bytes, scratch + (j * hc + s) * gate_tile_bytes, face_bytes, s);
        }
    }
    cb_push_back(cb_mask, 2);
    cb_push_back(cb_gate, w);
    cb_push_back(cb_x, w);
}
