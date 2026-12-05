// SPDX-License-Identifier: MIT

#include <cstdint>

#include "hc/hc_norm_reduce.h"

// Writer of the hc_stream_norm_split program (hc_stream_norm_split.cpp). First the core's partial tile: per tile row a,
// column 0 of the compute's row-sum tile (the squares of the core's columns summed over them) as row a of a staged FP32
// tile, which goes to slot k of the stream root's gather buffer with one increment of the root's partial semaphore. Then
// the core's output tiles, tile row by tile row, to pages a x hc x cols + s x cols + col0 + j.
// Named compile args: hc, rows, cols, root_x, root_y (the stream root's NoC coordinates are runtime args), partial_sem,
// tile_bytes. Compile args: the output accessor. Runtime args: its address, s, col0, w, k, root_x, root_y.

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t s = get_arg_val<uint32_t>(1);
    const uint32_t col0 = get_arg_val<uint32_t>(2);
    const uint32_t w = get_arg_val<uint32_t>(3);
    const uint32_t k = get_arg_val<uint32_t>(4);
    const uint32_t root_x = get_arg_val<uint32_t>(5);
    const uint32_t root_y = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_partial = 2, cb_gather = 4, cb_stage = 6, cb_out = 16;

    const uint32_t stage = get_write_ptr(cb_stage);
    hc_norm_reduce::zero_tile(stage);
    for (uint32_t a = 0; a < rows; ++a) {
        cb_wait_front(cb_partial, 1);
        hc_norm_reduce::column0_to_row(stage, get_read_ptr(cb_partial), a);
        cb_pop_front(cb_partial, 1);
    }
    const uint32_t slot = get_write_ptr(cb_gather) + k * hc_norm_reduce::tile_bytes_f32;
    hc_norm_reduce::send_tile_then_signal(stage, root_x, root_y, slot,
                                          get_semaphore(get_named_compile_time_arg_val("partial_sem")));

    for (uint32_t a = 0; a < rows; ++a) {
        const uint32_t base = (a * hc + s) * cols + col0;
        for (uint32_t j = 0; j < w; ++j) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(base + j, out, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();
}
