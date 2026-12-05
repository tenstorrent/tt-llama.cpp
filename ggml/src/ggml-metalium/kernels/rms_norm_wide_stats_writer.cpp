// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the rms_norm_wide statistics program (rms_norm_wide.cpp): per unit, the sum s's tiles of the chunk where the
// program adds a residual, then the unit's partial tile at page row * chunks + chunk of the partials.
// Named compile args: width_tiles, chunks, residual, s_bytes, part_bytes. Compile args: the s and partials accessors.
// Runtime args: s address, partials address, first, last.

void kernel_main() {
    constexpr uint32_t width = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
    constexpr bool residual = get_named_compile_time_arg_val("residual") == 1;
    constexpr uint32_t s_bytes = get_named_compile_time_arg_val("s_bytes");
    constexpr uint32_t part_bytes = get_named_compile_time_arg_val("part_bytes");
    constexpr auto s_args = TensorAccessorArgs<0>();
    constexpr auto part_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const auto s = TensorAccessor(s_args, get_arg_val<uint32_t>(0), s_bytes);
    const auto part = TensorAccessor(part_args, get_arg_val<uint32_t>(1), part_bytes);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t last = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_s = 16, cb_part = 17;

    for (uint32_t u = first; u < last; ++u) {
        const uint32_t row = u / chunks, c = u % chunks;
        if constexpr (residual) {
            const uint32_t c0 = c * width / chunks, c1 = (c + 1) * width / chunks;
            for (uint32_t j = c0; j < c1; ++j) {
                cb_wait_front(cb_s, 1);
                noc_async_write_page(row * width + j, s, get_read_ptr(cb_s));
                noc_async_writes_flushed();
                cb_pop_front(cb_s, 1);
            }
        }
        cb_wait_front(cb_part, 1);
        noc_async_write_page(row * chunks + c, part, get_read_ptr(cb_part));
        noc_async_writes_flushed();
        cb_pop_front(cb_part, 1);
    }
    noc_async_write_barrier();
}
