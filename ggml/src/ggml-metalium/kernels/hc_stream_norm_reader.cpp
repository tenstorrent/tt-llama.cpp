// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the hc_stream_norm program (hc_stream_norm.cpp). Unit u of this core's run [first, last) is stream s = u % hc of
// tile row a = u / hc: x pages a x hc x col_tiles + s x col_tiles + j, j < col_tiles, pushed at once (the compute reads
// them twice). Then gamma's tile columns in groups: each stored tile read to scratch, its row s copied to row 0 of the
// pushed tile (the other rows are not read).
// Named compile args: hc, col_tiles, group, x_tile_bytes, gamma_tile_bytes, gamma_elem_bytes. Compile args: the x and gamma
// accessors. Runtime args: their addresses, first, last.

namespace {

constexpr uint32_t face = 16;

// The element index of (row, col) in a 32 x 32 tile of four 16 x 16 faces.
constexpr uint32_t element(uint32_t row, uint32_t col) {
    return ((row / face) * 2 + col / face) * face * face + (row % face) * face + col % face;
}

template <typename T>
void copy_row_to_top(uint32_t to, uint32_t from, uint32_t row) {
    volatile tt_l1_ptr T* dst = reinterpret_cast<volatile tt_l1_ptr T*>(to);
    volatile tt_l1_ptr T* src = reinterpret_cast<volatile tt_l1_ptr T*>(from);
    for (uint32_t c = 0; c < 2 * face; ++c) {
        dst[element(0, c)] = src[element(row, c)];
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t x_tile_bytes = get_named_compile_time_arg_val("x_tile_bytes");
    constexpr uint32_t gamma_tile_bytes = get_named_compile_time_arg_val("gamma_tile_bytes");
    constexpr uint32_t gamma_elem_bytes = get_named_compile_time_arg_val("gamma_elem_bytes");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto gamma_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_tile_bytes);
    const auto gamma = TensorAccessor(gamma_args, get_arg_val<uint32_t>(1), gamma_tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t last = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_x = 0, cb_gamma = 1, cb_scratch = 2;
    const uint32_t scratch = get_write_ptr(cb_scratch);

    for (uint32_t u = first; u < last; ++u) {
        const uint32_t a = u / hc, s = u % hc;
        cb_reserve_back(cb_x, cols);
        uint32_t to = get_write_ptr(cb_x);
        const uint32_t base = (a * hc + s) * cols;
        for (uint32_t j = 0; j < cols; ++j, to += x_tile_bytes) {
            noc_async_read_page(base + j, x, to);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, cols);
        for (uint32_t j = 0; j < cols; j += group) {
            for (uint32_t k = 0; k < group; ++k) {
                noc_async_read_page(j + k, gamma, scratch + k * gamma_tile_bytes);
            }
            noc_async_read_barrier();
            cb_reserve_back(cb_gamma, group);
            const uint32_t out = get_write_ptr(cb_gamma);
            for (uint32_t k = 0; k < group; ++k) {
                if constexpr (gamma_elem_bytes == 4) {
                    copy_row_to_top<uint32_t>(out + k * gamma_tile_bytes, scratch + k * gamma_tile_bytes, s);
                } else {
                    copy_row_to_top<uint16_t>(out + k * gamma_tile_bytes, scratch + k * gamma_tile_bytes, s);
                }
            }
            cb_push_back(cb_gamma, group);
        }
    }
}
