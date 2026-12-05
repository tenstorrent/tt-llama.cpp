// SPDX-License-Identifier: MIT

#include <cstdint>

// For every token of this core, streams the width_t canonical tiles of the window that starts at column tile first_t
// in the table's tile row holding table row first_row + id (tile row (first_row + id) / 32, tiles row * table_width_t +
// first_t + [0, width_t)); the compute casts each tile and the writer keeps that row's intra-tile row. The index vector
// (ROW_MAJOR UINT32, one page of n ids) is read once into L1 (c_1).
void kernel_main() {
    uint32_t table_addr = get_arg_val<uint32_t>(0);
    uint32_t index_addr = get_arg_val<uint32_t>(1);
    uint32_t width_t    = get_arg_val<uint32_t>(2);  // window width in tiles
    uint32_t n          = get_arg_val<uint32_t>(3);  // ids in the index vector
    uint32_t first      = get_arg_val<uint32_t>(4);  // first token of this core
    uint32_t count      = get_arg_val<uint32_t>(5);  // tokens of this core
    uint32_t table_width_t = get_arg_val<uint32_t>(6);  // table width in tiles
    uint32_t first_t    = get_arg_val<uint32_t>(7);  // first column tile of the window
    uint32_t first_row  = get_arg_val<uint32_t>(8);  // table row of id 0

    constexpr uint32_t cb_table = tt::CBIndex::c_0;
    constexpr uint32_t cb_index = tt::CBIndex::c_1;

    const uint32_t tile_bytes = get_tile_size(cb_table);
    constexpr auto table_args = TensorAccessorArgs<0>();
    const auto table = TensorAccessor(table_args, table_addr, tile_bytes);
    // Compiled without a page size (RuntimePageSizeAccessorArgs): n * 4 is its page size.
    constexpr auto index_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    const auto index = TensorAccessor(index_args, index_addr, n * 4);

    cb_reserve_back(cb_index, 1);
    const uint32_t index_l1 = get_write_ptr(cb_index);
    noc_async_read_page(0, index, index_l1);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* ids = (volatile tt_l1_ptr uint32_t*)index_l1;

    for (uint32_t r = first; r < first + count; r++) {
        const uint32_t tile_row = (first_row + ids[r]) / 32;
        for (uint32_t ec = 0; ec < width_t; ec++) {
            cb_reserve_back(cb_table, 1);
            noc_async_read_page(tile_row * table_width_t + first_t + ec, table, get_write_ptr(cb_table));
            noc_async_read_barrier();
            cb_push_back(cb_table, 1);
        }
    }
}
