// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the ssm_conv_tiles program (ssm_conv_tiles.cpp). Output tile i of this core's run [first, last) is
// (b, r, c) in column-strip order: i = (b * col_tiles + c) * row_tiles + r. Tap k reads x shifted down by
// s = taps - 1 - k rows: rows [s, 32) are this tile's rows [0, 32 - s), rows [0, s) the last s rows of the tile above it,
// or of the history at r = 0 (its taps - 1 rows staged at the bottom of the tile above). The shifted tiles are built in L1
// by row copies; the last tap is the tile itself. In the last tile row the rows past the tokens are zeroed, so the
// output's are zero. The strip's tap rows tile is pushed where the run enters a strip.
// Named compile args: taps, row_tiles, col_tiles, valid_rows (tokens in a sequence's last tile row), tile_bytes (BFLOAT16
// tiles). Compile args: the x, history and weight accessors. Runtime args: their addresses, first, last.

namespace {

constexpr uint32_t face = 16;
constexpr uint32_t elem_bytes = 2;

// The byte offset of row `row`'s left (f = 0) or right (f = 1) face half in a 32 x 32 tile of four 16 x 16 faces.
constexpr uint32_t row_offset(uint32_t row, uint32_t f) {
    return ((row / face * 2 + f) * face + row % face) * face * elem_bytes;
}

// Copies n rows of the tile at src (from src_row) to the tile at dst (from dst_row), one read per face run.
void copy_rows(uint32_t dst, uint32_t dst_row, uint32_t src, uint32_t src_row, uint32_t n) {
    while (n > 0) {
        uint32_t m = face - dst_row % face;
        m = m < face - src_row % face ? m : face - src_row % face;
        m = m < n ? m : n;
        for (uint32_t f = 0; f < 2; ++f) {
            noc_async_read(get_noc_addr(src + row_offset(src_row, f)), dst + row_offset(dst_row, f), m * face * elem_bytes);
        }
        n -= m;
        dst_row += m;
        src_row += m;
    }
}

// Zeroes rows [row, 32) of the tile at dst from the core's zeros region.
void zero_rows(uint32_t dst, uint32_t row) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    while (row < 2 * face) {
        const uint32_t m = face - row % face;
        for (uint32_t f = 0; f < 2; ++f) {
            noc_async_read(zeros, dst + row_offset(row, f), m * face * elem_bytes);
        }
        row += m;
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t taps = get_named_compile_time_arg_val("taps");
    constexpr uint32_t rows = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t valid_rows = get_named_compile_time_arg_val("valid_rows");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto history_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto weight_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), tile_bytes);
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(1), tile_bytes);
    const auto weights = TensorAccessor(weight_args, get_arg_val<uint32_t>(2), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t last = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_shifted = 0, cb_weights = 1, cb_scratch = 2;
    uint32_t above = get_write_ptr(cb_scratch);
    uint32_t here = above + tile_bytes;
    const uint32_t staged = here + tile_bytes;

    for (uint32_t i = first; i < last; ++i) {
        const uint32_t strip = i / rows, r = i % rows, b = strip / cols, c = strip % cols;
        if (i == first || r == 0) {
            cb_reserve_back(cb_weights, 1);
            noc_async_read_page(c, weights, get_write_ptr(cb_weights));
            if (r == 0) {
                noc_async_read_page(b * cols + c, history, staged);
                noc_async_read_barrier();
                copy_rows(above, 2 * face - (taps - 1), staged, 0, taps - 1);
            } else {
                noc_async_read_page((b * rows + r - 1) * cols + c, x, above);
            }
            noc_async_read_barrier();
            cb_push_back(cb_weights, 1);
        }
        noc_async_read_page((b * rows + r) * cols + c, x, here);
        cb_reserve_back(cb_shifted, taps);
        noc_async_read_barrier();
        const uint32_t out = get_write_ptr(cb_shifted);
        for (uint32_t k = 0; k + 1 < taps; ++k) {
            const uint32_t shift = taps - 1 - k;
            copy_rows(out + k * tile_bytes, 0, above, 2 * face - shift, shift);
            copy_rows(out + k * tile_bytes, shift, here, 0, 2 * face - shift);
        }
        noc_async_read(get_noc_addr(here), out + (taps - 1) * tile_bytes, tile_bytes);
        if (valid_rows < 2 * face && r + 1 == rows) {
            noc_async_read_barrier();
            for (uint32_t k = 0; k < taps; ++k) {
                zero_rows(out + k * tile_bytes, valid_rows);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_shifted, taps);
        const uint32_t swap = above;
        above = here;
        here = swap;
    }
}
