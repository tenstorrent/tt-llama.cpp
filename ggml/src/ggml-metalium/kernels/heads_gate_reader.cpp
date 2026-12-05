// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the heads_gate program (heads_gate.cpp): per output tile t of this core's run (head h = t / d_tiles, tile
// column c = t % d_tiles of the heads' one tile row), row h's face rows 0 and 1 of heads page c (64 B reads, 64-aligned)
// copied into row 0 of an x tile (the other rows are not meaningful), and gate page t. Named compile args: bytes, elem,
// d_tiles. Compile args: the heads and gate accessors. Runtime args: their addresses, first, count.

void kernel_main() {
    constexpr uint32_t bytes = get_named_compile_time_arg_val("bytes");
    constexpr uint32_t elem = get_named_compile_time_arg_val("elem");
    constexpr uint32_t d_tiles = get_named_compile_time_arg_val("d_tiles");
    constexpr uint32_t face = 256 * elem, face_row = 16 * elem;
    constexpr auto h_args = TensorAccessorArgs<0>();
    constexpr auto g_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    const auto heads = TensorAccessor(h_args, get_arg_val<uint32_t>(0), bytes);
    const auto gate = TensorAccessor(g_args, get_arg_val<uint32_t>(1), bytes);
    const uint32_t first = get_arg_val<uint32_t>(2), count = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_x = 0, cb_g = 1, cb_chunks = 2;
    const uint32_t chunks = (get_write_ptr(cb_chunks) + 63) & ~63u;

    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t t = first + i, h = t / d_tiles, c = t % d_tiles;
        cb_reserve_back(cb_x, 1);
        cb_reserve_back(cb_g, 1);
        const uint64_t page = heads.get_noc_addr(c);
        uint32_t sub[2];
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t off = ((h >> 4) * 2 + f) * face + (h & 15) * face_row;
            sub[f] = off & 63u;
            noc_async_read(page + (off & ~63u), chunks + f * 64, 64);
        }
        noc_async_read_page(t, gate, get_write_ptr(cb_g));
        noc_async_read_barrier();
        const uint32_t xb = get_write_ptr(cb_x);
        for (uint32_t f = 0; f < 2; ++f) {
            const volatile tt_l1_ptr uint32_t * src = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(chunks + f * 64 + sub[f]);
            volatile tt_l1_ptr uint32_t * dst = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(xb + f * face);
            for (uint32_t w = 0; w < face_row / 4; ++w) {
                dst[w] = src[w];
            }
        }
        cb_push_back(cb_x, 1);
        cb_push_back(cb_g, 1);
    }
}
