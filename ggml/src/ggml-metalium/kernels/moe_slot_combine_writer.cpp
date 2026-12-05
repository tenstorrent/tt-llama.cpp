// SPDX-License-Identifier: MIT

#include <cstdint>
// The one-token weighted slot sum writer (moe_slot_combine.hpp): output tiles [tile_begin, tile_end) of this core
// (circular buffer 16) to their pages of the [1, 1, 1, H] TILE output.
// Compile args: the TensorAccessorArgs of the output. Runtime args: 0 output address, 1 tile_begin, 2 tile_end.
void kernel_main() {
    constexpr uint32_t cb_out = 16;
    const uint32_t dst_address = get_arg_val<uint32_t>(0);
    const uint32_t tile_begin = get_arg_val<uint32_t>(1);
    const uint32_t tile_end = get_arg_val<uint32_t>(2);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    constexpr auto dst_args = TensorAccessorArgs<0>();
    const auto dst = TensorAccessor(dst_args, dst_address, tile_bytes);
    for (uint32_t j = tile_begin; j < tile_end; j++) {
        cb_wait_front(cb_out, 1);
        noc_async_write(get_read_ptr(cb_out), dst.get_noc_addr(j), tile_bytes);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
