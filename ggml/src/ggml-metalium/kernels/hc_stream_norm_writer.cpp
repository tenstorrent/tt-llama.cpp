// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the hc_stream_norm program (hc_stream_norm.cpp): unit u's col_tiles output tiles, in groups, to pages
// (u / hc x hc + u % hc) x col_tiles + j. Named compile args: hc, col_tiles, group, tile_bytes. Compile args: the output
// accessor. Runtime args: its address, first, last.

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t last = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16;

    for (uint32_t u = first; u < last; ++u) {
        const uint32_t base = (u / hc * hc + u % hc) * cols;
        for (uint32_t j = 0; j < cols; j += group) {
            cb_wait_front(cb_out, group);
            const uint32_t from = get_read_ptr(cb_out);
            for (uint32_t k = 0; k < group; ++k) {
                noc_async_write_page(base + j + k, out, from + k * tile_bytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, group);
        }
    }
    noc_async_write_barrier();
}
