// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the rms_norm_wide apply program (rms_norm_wide.cpp). Per unit (a tile row's column chunk): the row's
// partial tiles (all chunks), then for each tile of the chunk the weight's tile (where it has one) and x's tile.
// Named compile args: width_tiles, chunks, weighted, x_bytes, part_bytes, w_bytes. Compile args: the x, partials and
// weight accessors. Runtime args: their addresses, first, last.

void kernel_main() {
    constexpr uint32_t width = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
    constexpr bool weighted = get_named_compile_time_arg_val("weighted") == 1;
    constexpr uint32_t x_bytes = get_named_compile_time_arg_val("x_bytes");
    constexpr uint32_t part_bytes = get_named_compile_time_arg_val("part_bytes");
    constexpr uint32_t w_bytes = get_named_compile_time_arg_val("w_bytes");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto part_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<part_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_bytes);
    const auto part = TensorAccessor(part_args, get_arg_val<uint32_t>(1), part_bytes);
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(2), w_bytes);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t last = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_x = 0, cb_part = 1, cb_w = 2;

    for (uint32_t u = first; u < last; ++u) {
        const uint32_t row = u / chunks, c = u % chunks;
        cb_reserve_back(cb_part, chunks);
        const uint32_t base = get_write_ptr(cb_part);
        for (uint32_t k = 0; k < chunks; ++k) {
            noc_async_read_page(row * chunks + k, part, base + k * part_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_part, chunks);
        const uint32_t c0 = c * width / chunks, c1 = (c + 1) * width / chunks;
        for (uint32_t j = c0; j < c1; ++j) {
            if constexpr (weighted) {
                cb_reserve_back(cb_w, 1);
                noc_async_read_page(j, w, get_write_ptr(cb_w));
            }
            cb_reserve_back(cb_x, 1);
            noc_async_read_page(row * width + j, x, get_write_ptr(cb_x));
            noc_async_read_barrier();
            if constexpr (weighted) {
                cb_push_back(cb_w, 1);
            }
            cb_push_back(cb_x, 1);
        }
    }
}
