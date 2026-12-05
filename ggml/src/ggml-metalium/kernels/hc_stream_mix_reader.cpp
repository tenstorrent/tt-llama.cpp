// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the hc_stream_mix program (hc_stream_mix.cpp). Output tile i of this core's run [first, last) is tile row
// i / col_tiles, tile column i % col_tiles of the mix; stream s of it is page (i / col_tiles) x hc x col_tiles + s x col_tiles
// + i % col_tiles of x and of the gate. A step pushes `block` output tiles' streams (tile k x hc + s) to each CB; a short
// last step pushes the whole block, its unused tiles unread.
// Named compile args: hc, col_tiles, block, tile_bytes. Compile args: the x and gate accessors. Runtime args: their
// addresses, first, last.

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t block = get_named_compile_time_arg_val("block");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto gate_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), tile_bytes);
    const auto gate = TensorAccessor(gate_args, get_arg_val<uint32_t>(1), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t last = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_x = 0, cb_gate = 1;

    for (uint32_t i = first; i < last; i += block) {
        const uint32_t n = last - i < block ? last - i : block;
        cb_reserve_back(cb_x, block * hc);
        cb_reserve_back(cb_gate, block * hc);
        uint32_t to_x = get_write_ptr(cb_x), to_gate = get_write_ptr(cb_gate);
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t o = i + k;
            uint32_t page = o / cols * hc * cols + o % cols;
            for (uint32_t s = 0; s < hc; ++s, page += cols) {
                noc_async_read_page(page, x, to_x);
                noc_async_read_page(page, gate, to_gate);
                to_x += tile_bytes;
                to_gate += tile_bytes;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, block * hc);
        cb_push_back(cb_gate, block * hc);
    }
}
