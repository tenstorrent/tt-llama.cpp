// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the gdn_gated_norm program (gdn_gated_norm.cpp): unit u's col_tiles output tiles to the token rows' pages
// (u / heads x heads + u % heads) x col_tiles + j. Named compile args: col_tiles, tile_bytes. Compile args: the output
// accessor. Runtime args: its address, first, last.

void kernel_main() {
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t last = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16;

    for (uint32_t u = first; u < last; ++u) {
        cb_wait_front(cb_out, cols);
        const uint32_t from = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < cols; ++j) {
            noc_async_write_page(u * cols + j, out, from + j * tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, cols);
    }
    noc_async_write_barrier();
}
