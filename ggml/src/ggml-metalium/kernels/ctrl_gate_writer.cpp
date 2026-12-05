// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"

// Writer of the ctrl_gate program (ctrl_gate.cpp): row 0 of each of the core's partial tiles (face 0 and face 1, 64 B each)
// into row m of the matching gather tile of the root, then the root's partial semaphore once; on the root, the result
// tiles. Named compile args: n_tiles, o_bytes, parts, partial_sem. Compile args: the output accessor. Runtime args: its
// address, m, the root's NoC coordinates (x, y).

void kernel_main() {
    constexpr uint32_t n_tiles = get_named_compile_time_arg_val("n_tiles");
    constexpr uint32_t o_bytes = get_named_compile_time_arg_val("o_bytes");
    constexpr uint32_t parts = get_named_compile_time_arg_val("parts");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), o_bytes);
    const uint32_t m = get_arg_val<uint32_t>(1), root_x = get_arg_val<uint32_t>(2), root_y = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_part = 4, cb_gather = 5, cb_out = 16;
    constexpr uint32_t f_bytes = 4096, face_bytes = 1024;

    // the gather tiles sit at the same L1 address on every core of the program
    DeviceZoneScopedN("CG-W-all");
    const uint32_t row = ((m >> 4) * 2 * 256 + (m & 15) * 16) * 4;
    const uint32_t gather = get_write_ptr(cb_gather);
    {
        DeviceZoneScopedN("CG-W-wait-part");
        cb_wait_front(cb_part, parts);
    }
    const uint32_t src = get_read_ptr(cb_part);
    for (uint32_t q = 0; q < parts; ++q) {
        noc_async_write(src + q * f_bytes, get_noc_addr(root_x, root_y, gather + q * f_bytes + row), 64);
        noc_async_write(src + q * f_bytes + face_bytes, get_noc_addr(root_x, root_y, gather + q * f_bytes + row + face_bytes), 64);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(get_named_compile_time_arg_val("partial_sem"))), 1);
    cb_pop_front(cb_part, parts);

    if (m == 0) {
        DeviceZoneScopedN("CG-W-out");
        for (uint32_t n = 0; n < n_tiles; ++n) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(n, out, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
        noc_async_write_barrier();
    }
}
