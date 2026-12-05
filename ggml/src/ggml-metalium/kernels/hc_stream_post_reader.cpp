// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the hc_stream_post program (hc_stream_post.cpp). Unit u of this core's run [first, last) is tile row
// a = u / col_tiles, tile column j = u % col_tiles of x; its residual tiles are pages a x hc x col_tiles + s x col_tiles + j.
// A step pushes `block` units: x tile k to cb_x, residual tile (k, s) to cb_res at k x hc + s; a short last step pushes the
// whole block, its unused tiles unread. Where the run enters a tile row (at most once a step), the row's weights tile is
// read to scratch and its hc stream columns are pushed to cb_w as column-broadcast tiles (stream s's column copied to
// column 0 of tile s), ahead of the step's x and residual tiles.
// Named compile args: hc, col_tiles, block, tile_bytes (BFLOAT16 tiles), res_tile_bytes. Compile args: the x, weights and
// residual accessors. Runtime args: their addresses, first, last.

namespace {

constexpr uint32_t face = 16;

// The element index of (row, col) in a 32 x 32 tile of four 16 x 16 faces.
constexpr uint32_t element(uint32_t row, uint32_t col) {
    return ((row / face) * 2 + col / face) * face * face + (row % face) * face + col % face;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t block = get_named_compile_time_arg_val("block");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr uint32_t res_tile_bytes = get_named_compile_time_arg_val("res_tile_bytes");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto res_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), tile_bytes);
    const auto weights = TensorAccessor(w_args, get_arg_val<uint32_t>(1), tile_bytes);
    const auto residual = TensorAccessor(res_args, get_arg_val<uint32_t>(2), res_tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t last = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_x = 0, cb_res = 1, cb_w = 2, cb_scratch = 3;
    const uint32_t scratch = get_write_ptr(cb_scratch);
    volatile tt_l1_ptr uint16_t* source = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);

    uint32_t row = 0xffffffff;
    for (uint32_t i = first; i < last; i += block) {
        const uint32_t n = last - i < block ? last - i : block;
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t a = (i + k) / cols;
            if (a == row) {
                continue;
            }
            row = a;
            noc_async_read_page(a, weights, scratch);
            noc_async_read_barrier();
            cb_reserve_back(cb_w, hc);
            const uint32_t base = get_write_ptr(cb_w);
            for (uint32_t s = 0; s < hc; ++s) {
                volatile tt_l1_ptr uint16_t* column = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + s * tile_bytes);
                for (uint32_t r = 0; r < 2 * face; ++r) {
                    column[element(r, 0)] = source[element(r, s)];
                }
            }
            cb_push_back(cb_w, hc);
        }
        cb_reserve_back(cb_x, block);
        cb_reserve_back(cb_res, block * hc);
        uint32_t to_x = get_write_ptr(cb_x), to_res = get_write_ptr(cb_res);
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t u = i + k, a = u / cols, j = u % cols;
            noc_async_read_page(u, x, to_x);
            to_x += tile_bytes;
            uint32_t page = a * hc * cols + j;
            for (uint32_t s = 0; s < hc; ++s, page += cols) {
                noc_async_read_page(page, residual, to_res);
                to_res += res_tile_bytes;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, block);
        cb_push_back(cb_res, block * hc);
    }
}
