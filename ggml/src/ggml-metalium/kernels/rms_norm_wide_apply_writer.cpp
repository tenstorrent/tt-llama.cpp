// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the rms_norm_wide apply program (rms_norm_wide.cpp): per unit, the output tiles of the chunk to their pages.
// Named compile args: width_tiles, chunks, out_bytes. Compile args: the output accessor. Runtime args: its address,
// first, last.

void kernel_main() {
    constexpr uint32_t width = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
    constexpr uint32_t out_bytes = get_named_compile_time_arg_val("out_bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), out_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t last = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16;

    for (uint32_t u = first; u < last; ++u) {
        const uint32_t row = u / chunks, c = u % chunks;
        const uint32_t c0 = c * width / chunks, c1 = (c + 1) * width / chunks;
        for (uint32_t j = c0; j < c1; ++j) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(row * width + j, out, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();
}
