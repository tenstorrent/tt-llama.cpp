// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader and writer of the hc_up_mix program (hc_up_mix.cpp). The core's run [first, last) of output tiles is column-major
// (tile i: column i / rows, tile row i % rows). First the weight of each column the run touches into circular buffer 1,
// [k][s] a column: tile k x hc + s is weight page (s x col_tiles + column) x k_tiles + k (the weight is [hc x n, K]). Then,
// tile row by tile row and column by column (the compute's order), the hc stream tiles of x of each run tile into buffer 2
// (page row x hc x col_tiles + s x col_tiles + column), and the previous tile's result from buffer 16 to output page
// row x col_tiles + column.
// Named compile args: hc, rows, col_tiles, k_tiles, x_bytes, w_bytes, out_bytes. Compile args: the x, weight and output
// accessors. Runtime args: their addresses, first, last.

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t x_bytes = get_named_compile_time_arg_val("x_bytes");
    constexpr uint32_t w_bytes = get_named_compile_time_arg_val("w_bytes");
    constexpr uint32_t out_bytes = get_named_compile_time_arg_val("out_bytes");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_bytes);
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(1), w_bytes);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2), out_bytes);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t last = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_w = 1, cb_x = 2, cb_out = 16;
    if (last <= first) {
        return;
    }
    const uint32_t col0 = first / rows, col1 = (last - 1) / rows;

    for (uint32_t j = col0; j <= col1; ++j) {
        cb_reserve_back(cb_w, k_tiles * hc);
        const uint32_t l1 = get_write_ptr(cb_w);
        for (uint32_t s = 0; s < hc; ++s) {
            const uint32_t page = (s * cols + j) * k_tiles;
            for (uint32_t k = 0; k < k_tiles; ++k) {
                noc_async_read_page(page + k, w, l1 + (k * hc + s) * w_bytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, k_tiles * hc);
    }

    bool pending = false;
    uint32_t pending_page = 0;
    for (uint32_t a = 0; a < rows; ++a) {
        for (uint32_t j = col0; j <= col1; ++j) {
            const uint32_t i = j * rows + a;
            if (i < first || i >= last) {
                continue;
            }
            cb_reserve_back(cb_x, hc);
            uint32_t to = get_write_ptr(cb_x);
            for (uint32_t s = 0; s < hc; ++s, to += x_bytes) {
                noc_async_read_page(a * hc * cols + s * cols + j, x, to);
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, hc);
            if (pending) {
                cb_wait_front(cb_out, 1);
                noc_async_write_page(pending_page, out, get_read_ptr(cb_out));
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
            pending = true;
            pending_page = a * cols + j;
        }
    }
    if (pending) {
        cb_wait_front(cb_out, 1);
        noc_async_write_page(pending_page, out, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
