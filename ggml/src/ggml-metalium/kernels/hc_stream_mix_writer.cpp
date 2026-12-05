// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the hc_stream_mix program (hc_stream_mix.cpp): output tile i of [first, last) to page i. Named compile args:
// tile_bytes. Compile args: the output accessor. Runtime args: its address, first, last.

void kernel_main() {
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t last = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16;

    for (uint32_t i = first; i < last; ++i) {
        cb_wait_front(cb_out, 1);
        noc_async_write_page(i, out, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
