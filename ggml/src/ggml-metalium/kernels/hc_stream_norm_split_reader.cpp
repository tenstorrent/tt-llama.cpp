// SPDX-License-Identifier: MIT

#include <cstdint>

#include "hc/hc_norm_reduce.h"

// Reader of the hc_stream_norm_split program (hc_stream_norm_split.cpp). The core holds stream s's tile columns
// [col0, col0 + w) of every tile row. First gamma's w tiles of those columns, row s of each copied to row 0 (the compute's
// row broadcast); then x one tile row at a time (w pages a x hc x cols + s x cols + col0 + j), pushed as they land so the
// compute's first pass runs behind the reads. The stream's root core (k 0) waits until all `group` cores have sent their
// partial tile (partial semaphore), pushes the gather slots, waits for the compute's scales tile and sends it to every
// core of the group with its scale semaphore. Every core then waits for its scale semaphore and lays row a of the scales
// tile out as column 0 of scale tile a.
// Named compile args: hc, rows, cols, group, x_tile_bytes, gamma_tile_bytes, gamma_elem_bytes, partial_sem, scale_sem.
// Compile args: the x and gamma accessors. Runtime args: x and gamma addresses, s, col0, w, k, then on k 0 the group's
// NoC coordinates (x, y) per core.

namespace {

template <typename T>
void copy_row_to_top(uint32_t to, uint32_t from, uint32_t row) {
    volatile tt_l1_ptr T* dst = reinterpret_cast<volatile tt_l1_ptr T*>(to);
    volatile tt_l1_ptr T* src = reinterpret_cast<volatile tt_l1_ptr T*>(from);
    for (uint32_t c = 0; c < 2 * hc_norm_reduce::face; ++c) {
        dst[hc_norm_reduce::element(0, c)] = src[hc_norm_reduce::element(row, c)];
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t x_tile_bytes = get_named_compile_time_arg_val("x_tile_bytes");
    constexpr uint32_t gamma_tile_bytes = get_named_compile_time_arg_val("gamma_tile_bytes");
    constexpr uint32_t gamma_elem_bytes = get_named_compile_time_arg_val("gamma_elem_bytes");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto gamma_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_tile_bytes);
    const auto gamma = TensorAccessor(gamma_args, get_arg_val<uint32_t>(1), gamma_tile_bytes);
    const uint32_t s = get_arg_val<uint32_t>(2);
    const uint32_t col0 = get_arg_val<uint32_t>(3);
    const uint32_t w = get_arg_val<uint32_t>(4);
    const uint32_t k = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_x = 0, cb_gamma = 1, cb_scale = 3, cb_gather = 4, cb_root = 5, cb_q = 7, cb_scratch = 8;

    volatile tt_l1_ptr uint32_t* partial =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_named_compile_time_arg_val("partial_sem")));
    const uint32_t scale_sem_addr = get_semaphore(get_named_compile_time_arg_val("scale_sem"));
    volatile tt_l1_ptr uint32_t* scale_flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scale_sem_addr);

    const uint32_t scratch = get_write_ptr(cb_scratch);
    for (uint32_t j = 0; j < w; ++j) {
        noc_async_read_page(col0 + j, gamma, scratch + j * gamma_tile_bytes);
    }
    noc_async_read_barrier();
    cb_reserve_back(cb_gamma, w);
    const uint32_t gamma_to = get_write_ptr(cb_gamma);
    for (uint32_t j = 0; j < w; ++j) {
        if constexpr (gamma_elem_bytes == 4) {
            copy_row_to_top<uint32_t>(gamma_to + j * gamma_tile_bytes, scratch + j * gamma_tile_bytes, s);
        } else {
            copy_row_to_top<uint16_t>(gamma_to + j * gamma_tile_bytes, scratch + j * gamma_tile_bytes, s);
        }
    }
    cb_push_back(cb_gamma, w);

    for (uint32_t a = 0; a < rows; ++a) {
        cb_reserve_back(cb_x, w);
        const uint32_t to = get_write_ptr(cb_x);
        const uint32_t base = (a * hc + s) * cols + col0;
        for (uint32_t j = 0; j < w; ++j) {
            noc_async_read_page(base + j, x, to + j * x_tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, w);
    }

    if (k == 0) {
        noc_semaphore_wait(partial, group);
        cb_reserve_back(cb_gather, group);
        cb_push_back(cb_gather, group);
        cb_wait_front(cb_root, 1);
        const uint32_t root_tile = get_read_ptr(cb_root);
        const uint32_t q_addr = get_write_ptr(cb_q);
        for (uint32_t m = 0; m < group; ++m) {
            hc_norm_reduce::send_tile_then_signal(root_tile, get_arg_val<uint32_t>(6 + 2 * m), get_arg_val<uint32_t>(7 + 2 * m),
                                                  q_addr, scale_sem_addr);
        }
        cb_pop_front(cb_root, 1);
    }

    noc_semaphore_wait(scale_flag, 1);
    const uint32_t q = get_write_ptr(cb_q);
    cb_reserve_back(cb_scale, rows);
    const uint32_t scale_to = get_write_ptr(cb_scale);
    for (uint32_t a = 0; a < rows; ++a) {
        hc_norm_reduce::row_to_column0(scale_to + a * hc_norm_reduce::tile_bytes_f32, q, a);
    }
    cb_push_back(cb_scale, rows);
}
