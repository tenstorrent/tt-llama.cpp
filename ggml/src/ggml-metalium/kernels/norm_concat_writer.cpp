// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the norm_concat program (norm_concat.cpp): b's chunks of the core's input tiles j0 .. j0 + w - 1 into cb_b as the
// reader does a's; then the core's partial sum of squares of each row (at (0, 0) of its cb_partial tiles, 16 B) to its slot
// of the root's stage and the root's partial semaphore once; then the core's output tiles: row s, tile j0 + i takes chunks
// 2 i and 2 i + 1 of row s's normed chunk tiles at face 0 and face 1 of its row 0 (64 B each).
// Named compile args: row_tiles, dense, x_bytes, x_elem, o_bytes, rows (1: no b), group, partial_sem. Compile args: b's and
// the output's accessors. Runtime args: their addresses, j0, w, m, the root's NoC coordinates (x, y).

void kernel_main() {
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t dense = get_named_compile_time_arg_val("dense");
    constexpr uint32_t x_bytes = get_named_compile_time_arg_val("x_bytes");
    constexpr uint32_t x_elem = get_named_compile_time_arg_val("x_elem");
    constexpr uint32_t o_bytes = get_named_compile_time_arg_val("o_bytes");
    constexpr uint32_t face = 256 * x_elem;
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr auto b_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    const auto b = TensorAccessor(b_args, get_arg_val<uint32_t>(0), x_bytes);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1), o_bytes);
    const uint32_t j0 = get_arg_val<uint32_t>(2), w = get_arg_val<uint32_t>(3), m = get_arg_val<uint32_t>(4);
    const uint32_t root_x = get_arg_val<uint32_t>(5), root_y = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_b = 5, cb_partial = 11, cb_stage = 9, cb_out = 16;
    constexpr uint32_t f_bytes = 4096;

    if constexpr (rows == 2) {
        cb_reserve_back(cb_b, dense);
        const uint32_t base = get_write_ptr(cb_b);
        for (uint32_t i = 0; i < w; ++i) {
            const uint64_t page = b.get_noc_addr(j0 + i);
            noc_async_read(page, base + i * 128, 64);
            noc_async_read(page + face, base + i * 128 + 64, 64);
        }
        volatile tt_l1_ptr uint32_t * tail = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(base + w * 128);
        for (uint32_t i = 0; i < (dense * x_bytes - w * 128) / 4; ++i) {
            tail[i] = 0;
        }
        noc_async_read_barrier();
        cb_push_back(cb_b, dense);
    }

    // the stage sits at the same L1 address on every core of the program; the root reads it only after every core signalled
    const uint32_t stage = get_write_ptr(cb_stage);
    cb_wait_front(cb_partial, rows);
    for (uint32_t s = 0; s < rows; ++s) {
        noc_async_write(get_read_ptr(cb_partial) + s * f_bytes, get_noc_addr(root_x, root_y, stage + 16 * (s * group + m)), 16);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(get_named_compile_time_arg_val("partial_sem"))), 1);
    cb_pop_front(cb_partial, rows);

    cb_wait_front(cb_out, rows * dense);
    const uint32_t ob = get_read_ptr(cb_out);
    for (uint32_t s = 0; s < rows; ++s) {
        for (uint32_t i = 0; i < w; ++i) {
            const uint32_t src = ob + s * dense * o_bytes + i * 128;
            const uint64_t page = out.get_noc_addr(s * row_tiles + j0 + i);
            noc_async_write(src, page, 64);
            noc_async_write(src + 64, page + face, 64);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, rows * dense);
}
