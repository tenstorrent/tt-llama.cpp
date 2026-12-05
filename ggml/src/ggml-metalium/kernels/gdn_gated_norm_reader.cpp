// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the gdn_gated_norm program (gdn_gated_norm.cpp). gamma's col_tiles tiles (its values in row 0) once, held for
// the run. Then unit u of this core's run [first, last) is head h = u % heads of tile row r = u / heads: x pages
// (h x rows + r) x col_tiles + j and z pages (r x heads + h) x col_tiles + j, j < col_tiles, each pushed at once.
// Named compile args: heads, rows, col_tiles, x_tile_bytes, z_tile_bytes, gamma_tile_bytes. Compile args: the x, z and
// gamma accessors. Runtime args: their addresses, first, last.

void kernel_main() {
    constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t x_tile_bytes = get_named_compile_time_arg_val("x_tile_bytes");
    constexpr uint32_t z_tile_bytes = get_named_compile_time_arg_val("z_tile_bytes");
    constexpr uint32_t gamma_tile_bytes = get_named_compile_time_arg_val("gamma_tile_bytes");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto z_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_tile_bytes);
    const auto z = TensorAccessor(z_args, get_arg_val<uint32_t>(1), z_tile_bytes);
    const auto gamma = TensorAccessor(gamma_args, get_arg_val<uint32_t>(2), gamma_tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t last = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_x = 0, cb_gamma = 1, cb_z = 2;

    cb_reserve_back(cb_gamma, cols);
    uint32_t to = get_write_ptr(cb_gamma);
    for (uint32_t j = 0; j < cols; ++j, to += gamma_tile_bytes) {
        noc_async_read_page(j, gamma, to);
    }
    noc_async_read_barrier();
    cb_push_back(cb_gamma, cols);

    for (uint32_t u = first; u < last; ++u) {
        const uint32_t r = u / heads, h = u % heads;
        cb_reserve_back(cb_x, cols);
        cb_reserve_back(cb_z, cols);
        uint32_t to_x = get_write_ptr(cb_x), to_z = get_write_ptr(cb_z);
        const uint32_t x_base = (h * rows + r) * cols, z_base = (r * heads + h) * cols;
        for (uint32_t j = 0; j < cols; ++j, to_x += x_tile_bytes, to_z += z_tile_bytes) {
            noc_async_read_page(x_base + j, x, to_x);
            noc_async_read_page(z_base + j, z, to_z);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, cols);
        cb_push_back(cb_z, cols);
    }
}
