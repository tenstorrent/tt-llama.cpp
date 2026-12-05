// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the hc_pre_rows program (hc_pre_rows.cpp): the core's w output tiles to pages col0 + j. Named compile args:
// tile_bytes. Compile args: the output accessor. Runtime args: its address, col0, w.

void kernel_main() {
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t col0 = get_arg_val<uint32_t>(1);
    const uint32_t w = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16;
    cb_wait_front(cb_out, w);
    for (uint32_t j = 0; j < w; ++j) {
        noc_async_write_page(col0 + j, out, get_read_ptr(cb_out) + j * tile_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, w);
}
