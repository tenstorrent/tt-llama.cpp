// SPDX-License-Identifier: MIT

#include <cstdint>

#include "hc/hc_norm_reduce.h"

// Writer of the hc_post_norm program (hc_post_norm.cpp). First the core's partial sums: column 0 rows 0 to hc - 1 of the
// compute's row-sum tile (stream s's sum of squares over the core's columns) written as hc values into row k % 32, columns
// (k / 32) x hc on, of the root's gather tile, with one increment of the root's partial semaphore. Then the core's r tiles
// and xn tiles to pages col0 + j of the two outputs.
// Named compile args: hc, partial_sem, tile_bytes. Compile args: the r and xn accessors. Runtime args: their addresses, col0,
// w, k, root_x, root_y.

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr auto r_args = TensorAccessorArgs<0>();
    constexpr auto xn_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    const auto r_out = TensorAccessor(r_args, get_arg_val<uint32_t>(0), tile_bytes);
    const auto xn_out = TensorAccessor(xn_args, get_arg_val<uint32_t>(1), tile_bytes);
    const uint32_t col0 = get_arg_val<uint32_t>(2);
    const uint32_t w = get_arg_val<uint32_t>(3);
    const uint32_t k = get_arg_val<uint32_t>(4);
    const uint32_t root_x = get_arg_val<uint32_t>(5);
    const uint32_t root_y = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_partial = 6, cb_gather = 7, cb_stage = 11, cb_r = 16, cb_xn = 17;
    using hc_norm_reduce::element;
    using hc_norm_reduce::face;

    const uint32_t stage = get_write_ptr(cb_stage);
    volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
    cb_wait_front(cb_partial, 1);
    volatile tt_l1_ptr uint32_t* sums = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_partial));
    for (uint32_t s = 0; s < hc; ++s) {
        row[s] = sums[element(s, 0)];
    }
    cb_pop_front(cb_partial, 1);
    const uint32_t cell = get_write_ptr(cb_gather) + element(k % (2 * face), (k / (2 * face)) * hc) * 4;
    noc_async_write(stage, get_noc_addr(root_x, root_y, cell), hc * 4);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(get_named_compile_time_arg_val("partial_sem"))), 1);

    for (uint32_t j = 0; j < w; ++j) {
        cb_wait_front(cb_r, 1);
        noc_async_write_page(col0 + j, r_out, get_read_ptr(cb_r));
        noc_async_writes_flushed();
        cb_pop_front(cb_r, 1);
    }
    for (uint32_t j = 0; j < w; ++j) {
        cb_wait_front(cb_xn, 1);
        noc_async_write_page(col0 + j, xn_out, get_read_ptr(cb_xn));
        noc_async_writes_flushed();
        cb_pop_front(cb_xn, 1);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
