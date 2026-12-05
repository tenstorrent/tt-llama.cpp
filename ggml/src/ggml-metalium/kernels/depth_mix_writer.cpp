// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the depth_mix program (depth_mix.cpp): the core's partial S and G tiles to its slot of the root's gather buffer,
// then the root's partial semaphore once; then the core's output tiles col0 .. col0 + w - 1.
// Named compile args: o_bytes, partial_sem. Compile args: the output accessor. Runtime args: its address, col0, w, the core's
// index m, the root's NoC coordinates (x, y).

void kernel_main() {
    constexpr uint32_t o_bytes = get_named_compile_time_arg_val("o_bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), o_bytes);
    const uint32_t col0 = get_arg_val<uint32_t>(1), w = get_arg_val<uint32_t>(2), m = get_arg_val<uint32_t>(3);
    const uint32_t root_x = get_arg_val<uint32_t>(4), root_y = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_partial = 14, cb_gather = 15, cb_out = 16;
    constexpr uint32_t f_bytes = 32 * 32 * 4;

    // the gather buffer sits at the same L1 address on every core of the program; the root's is untouched until all arrive
    const uint32_t slot = get_write_ptr(cb_gather) + m * 2 * f_bytes;
    cb_wait_front(cb_partial, 2);
    noc_async_write(get_read_ptr(cb_partial), get_noc_addr(root_x, root_y, slot), 2 * f_bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(get_named_compile_time_arg_val("partial_sem"))), 1);
    cb_pop_front(cb_partial, 2);

    for (uint32_t i = 0; i < w; ++i) {
        cb_wait_front(cb_out, 1);
        noc_async_write_page(col0 + i, out, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
