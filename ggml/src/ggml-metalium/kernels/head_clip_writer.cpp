// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the head_clip program (head_clip.cpp): the col_tiles output tiles to pages 0 .. col_tiles - 1.
// With several head groups (groups > 1) every core holds its col_tiles computed tiles (its rows set, the others zero); the
// first core's are the result: once they are packed it tells the others (packed_sem), each writes its rows' face rows into the
// first core's tiles at the same L1 offsets and counts itself done (done_sem); the first core then writes the tiles.
// Named compile args: col_tiles, tile_bytes, groups, o_elem, packed_sem, done_sem. Compile args: the output accessor.
// Runtime args: its address, this core's rows [h0, h1), its group index, then every core's NOC x, y (the first core first).

void kernel_main() {
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr uint32_t groups = get_named_compile_time_arg_val("groups");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    constexpr uint32_t cb_out = 16;
    if constexpr (groups == 1) {
        for (uint32_t j = 0; j < cols; ++j) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(j, out, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
        noc_async_write_barrier();
        return;
    }
    constexpr uint32_t o_elem = get_named_compile_time_arg_val("o_elem");
    constexpr uint32_t face = 256 * o_elem, row_bytes = 16 * o_elem;
    const uint32_t h0 = get_arg_val<uint32_t>(1), h1 = get_arg_val<uint32_t>(2), g = get_arg_val<uint32_t>(3);
    const uint32_t x0 = get_arg_val<uint32_t>(4), y0 = get_arg_val<uint32_t>(5);
    volatile tt_l1_ptr uint32_t * packed = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(
        get_semaphore(get_named_compile_time_arg_val("packed_sem")));
    volatile tt_l1_ptr uint32_t * done = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(
        get_semaphore(get_named_compile_time_arg_val("done_sem")));
    cb_wait_front(cb_out, cols);
    const uint32_t base = get_read_ptr(cb_out);   // the same L1 address on every core of the program
    if (g == 0) {
        for (uint32_t k = 1; k < groups; ++k) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(4 + 2 * k), get_arg_val<uint32_t>(5 + 2 * k), (uint32_t) packed), 1);
        }
        noc_semaphore_wait(done, groups - 1);
        noc_semaphore_set(done, 0);
        for (uint32_t j = 0; j < cols; ++j) {
            noc_async_write_page(j, out, base + j * tile_bytes);
        }
        noc_async_write_barrier();
    } else {
        noc_semaphore_wait(packed, 1);
        noc_semaphore_set(packed, 0);
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t h = h0; h < h1; ++h) {
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t at = base + j * tile_bytes + ((h >> 4) * 2 + f) * face + (h & 15) * row_bytes;
                    noc_async_write(at, get_noc_addr(x0, y0, at), row_bytes);
                }
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x0, y0, (uint32_t) done), 1);
        noc_async_atomic_barrier();
    }
    cb_pop_front(cb_out, cols);
}
