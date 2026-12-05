// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the hc_stream_post program (hc_stream_post.cpp): the hc output tiles of unit u of [first, last) to pages
// (u / col_tiles) x hc x col_tiles + s x col_tiles + u % col_tiles, in the compute's order. Named compile args: hc,
// col_tiles, tile_bytes. Compile args: the output accessor. Runtime args: its address, first, last.

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t last = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16;

    for (uint32_t u = first; u < last; ++u) {
        uint32_t page = u / cols * hc * cols + u % cols;
        for (uint32_t s = 0; s < hc; ++s, page += cols) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(page, out, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();
}
