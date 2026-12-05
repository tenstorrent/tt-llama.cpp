// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the moe_situ program (moe_situ.cpp): output tile u of this core's run [first, last) is tile row r = u /
// half_tiles, column j = u % half_tiles; its gate tile is P's page r x 2 half_tiles + j, its up tile the page half_tiles
// further. Named compile args: half_tiles, tile_bytes. Compile args: P's accessor. Runtime args: its address, first, last.

void kernel_main() {
    constexpr uint32_t half = get_named_compile_time_arg_val("half_tiles");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr auto p_args = TensorAccessorArgs<0>();
    const auto p = TensorAccessor(p_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t last = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_gate = 0, cb_up = 1;

    for (uint32_t u = first; u < last; ++u) {
        const uint32_t page = (u / half) * 2 * half + u % half;
        cb_reserve_back(cb_gate, 1);
        cb_reserve_back(cb_up, 1);
        noc_async_read_page(page, p, get_write_ptr(cb_gate));
        noc_async_read_page(page + half, p, get_write_ptr(cb_up));
        noc_async_read_barrier();
        cb_push_back(cb_gate, 1);
        cb_push_back(cb_up, 1);
    }
}
