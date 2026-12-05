// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the rms_norm_wide statistics program (rms_norm_wide.cpp). Unit u of [first, last) is tile row u / chunks,
// column chunk u % chunks: tiles [c * width / chunks, (c + 1) * width / chunks) of the row. Pushes x's tiles of the unit
// (and the residual's, one for one, where the program adds it), and once the reduce scaler: a BFLOAT16 tile of 1.0 in
// the first row of each face.
// Named compile args: width_tiles, chunks, residual, x_bytes, r_bytes. Compile args: the x and residual accessors.
// Runtime args: x address, residual address, first, last.

void kernel_main() {
    constexpr uint32_t width = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
    constexpr bool residual = get_named_compile_time_arg_val("residual") == 1;
    constexpr uint32_t x_bytes = get_named_compile_time_arg_val("x_bytes");
    constexpr uint32_t r_bytes = get_named_compile_time_arg_val("r_bytes");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto r_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_bytes);
    const auto r = TensorAccessor(r_args, get_arg_val<uint32_t>(1), r_bytes);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t last = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_x = 0, cb_r = 1, cb_scaler = 2;

    cb_reserve_back(cb_scaler, 1);
    volatile tt_l1_ptr uint16_t * scaler = reinterpret_cast<volatile tt_l1_ptr uint16_t *>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 1024; ++i) {
        scaler[i] = 0;
    }
    for (uint32_t f = 0; f < 4; ++f) {
        for (uint32_t k = 0; k < 16; ++k) {
            scaler[f * 256 + k] = 0x3f80;
        }
    }
    cb_push_back(cb_scaler, 1);

    for (uint32_t u = first; u < last; ++u) {
        const uint32_t row = u / chunks, c = u % chunks;
        const uint32_t c0 = c * width / chunks, c1 = (c + 1) * width / chunks;
        for (uint32_t j = c0; j < c1; ++j) {
            cb_reserve_back(cb_x, 1);
            noc_async_read_page(row * width + j, x, get_write_ptr(cb_x));
            if constexpr (residual) {
                cb_reserve_back(cb_r, 1);
                noc_async_read_page(row * width + j, r, get_write_ptr(cb_r));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 1);
            if constexpr (residual) {
                cb_push_back(cb_r, 1);
            }
        }
    }
}
