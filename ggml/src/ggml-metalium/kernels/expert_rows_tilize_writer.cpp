// SPDX-License-Identifier: MIT

#include <cstdint>
// The gather-tilize writer (expert_groups.hpp tilize_expert_rows): each block's tiles (circular buffer 16) to their
// pages of the TILE output, item i of this core tile row i / (width_tiles / block_tiles), tiles from column
// (i % (width_tiles / block_tiles)) block_tiles. With flush 1 a block's pages free once its writes have left L1 (one
// barrier at the end), else once they are acknowledged.
// Named compile args: block_tiles, width_tiles, flush. Compile args: the TensorAccessorArgs of the output.
// Runtime args: 0 output address, 1 item_begin, 2 item_end.
void kernel_main() {
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t width_tiles = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t blocks_a_row = width_tiles / block_tiles;
    constexpr uint32_t flush = get_named_compile_time_arg_val("flush");
    const uint32_t dst_address = get_arg_val<uint32_t>(0);
    const uint32_t item_begin = get_arg_val<uint32_t>(1);
    const uint32_t item_end = get_arg_val<uint32_t>(2);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    constexpr auto dst_args = TensorAccessorArgs<0>();
    const auto dst = TensorAccessor(dst_args, dst_address, tile_bytes);
    for (uint32_t item = item_begin; item < item_end; item++) {
        const uint32_t first_tile = (item / blocks_a_row) * width_tiles + (item % blocks_a_row) * block_tiles;
        cb_wait_front(cb_out, block_tiles);
        const uint32_t l1 = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < block_tiles; j++) {
            noc_async_write(l1 + j * tile_bytes, dst.get_noc_addr(first_tile + j), tile_bytes);
        }
        if constexpr (flush) {
            noc_async_writes_flushed();
        } else {
            noc_async_write_barrier();
        }
        cb_pop_front(cb_out, block_tiles);
    }
    if constexpr (flush) {
        noc_async_write_barrier();
    }
}
