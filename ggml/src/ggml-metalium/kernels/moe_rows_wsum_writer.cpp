// SPDX-License-Identifier: MIT

#include <cstdint>
// The weighted rows sum writer (moe_rows_wsum.hpp): each output tile of this core's units (circular buffer 16) to its
// page of the [1, 1, T, H] TILE output, unit u the tiles [block_tiles (u % blocks a row), + block_tiles) of tile row
// u / blocks a row.
// Named compile args: k, block_tiles, width_tiles, term. Compile args: the TensorAccessorArgs of the output.
// Runtime args: 0 output address, 1 unit_begin, 2 unit_end.
void kernel_main() {
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t width_tiles = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t blocks_a_row = width_tiles / block_tiles;
    const uint32_t dst_address = get_arg_val<uint32_t>(0);
    const uint32_t unit_begin = get_arg_val<uint32_t>(1);
    const uint32_t unit_end = get_arg_val<uint32_t>(2);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    constexpr auto dst_args = TensorAccessorArgs<0>();
    const auto dst = TensorAccessor(dst_args, dst_address, tile_bytes);
    for (uint32_t unit = unit_begin; unit < unit_end; unit++) {
        const uint32_t first_tile = (unit / blocks_a_row) * width_tiles + (unit % blocks_a_row) * block_tiles;
        for (uint32_t j = 0; j < block_tiles; j++) {
            cb_wait_front(cb_out, 1);
            noc_async_write(get_read_ptr(cb_out), dst.get_noc_addr(first_tile + j), tile_bytes);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();
}
