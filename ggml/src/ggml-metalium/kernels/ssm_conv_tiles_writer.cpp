// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the ssm_conv_tiles program (ssm_conv_tiles.cpp): output tile i of [first, last) to its page, in the reader's
// column-strip order. Named compile args: row_tiles, col_tiles, tile_bytes. Compile args: the output accessor. Runtime
// args: its address, first, last.

void kernel_main() {
    constexpr uint32_t rows = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t last = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16;

    for (uint32_t i = first; i < last; ++i) {
        const uint32_t strip = i / rows, r = i % rows, b = strip / cols, c = strip % cols;
        cb_wait_front(cb_out, 1);
        noc_async_write_page((b * rows + r) * cols + c, out, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
