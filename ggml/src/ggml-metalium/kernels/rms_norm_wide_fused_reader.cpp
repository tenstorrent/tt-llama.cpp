// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the one-pass wide RMS norm (rms_norm_wide.cpp, rms_norm_wide_fused): this core's unit (one tile row's column
// chunk) of x and the residual as one batch each, the weight's tiles of the chunk (where weighted), and once the reduce
// scaler: a BFLOAT16 tile of 1.0 in the first row of each face.
// Named compile args: width_tiles, chunks, weighted, x_bytes, w_bytes. Compile args: the x, residual and weight accessors.
// Runtime args: x address, residual address, weight address, unit.

void kernel_main() {
    constexpr uint32_t width = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
    constexpr bool weighted = get_named_compile_time_arg_val("weighted") == 1;
    constexpr uint32_t x_bytes = get_named_compile_time_arg_val("x_bytes");
    constexpr uint32_t w_bytes = get_named_compile_time_arg_val("w_bytes");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto r_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_bytes);
    const auto r = TensorAccessor(r_args, get_arg_val<uint32_t>(1), x_bytes);
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(2), w_bytes);
    const uint32_t u = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_x = 0, cb_r = 1, cb_scaler = 2, cb_w = 5;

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

    const uint32_t row = u / chunks, c = u % chunks;
    const uint32_t c0 = c * width / chunks, c1 = (c + 1) * width / chunks, n = c1 - c0;
    cb_reserve_back(cb_x, n);
    cb_reserve_back(cb_r, n);
    const uint32_t xl1 = get_write_ptr(cb_x), rl1 = get_write_ptr(cb_r);
    for (uint32_t j = c0; j < c1; ++j) {
        noc_async_read_page(row * width + j, x, xl1 + (j - c0) * x_bytes);
        noc_async_read_page(row * width + j, r, rl1 + (j - c0) * x_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, n);
    cb_push_back(cb_r, n);
    if constexpr (weighted) {
        cb_reserve_back(cb_w, n);
        const uint32_t wl1 = get_write_ptr(cb_w);
        for (uint32_t j = c0; j < c1; ++j) {
            noc_async_read_page(j, w, wl1 + (j - c0) * w_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, n);
    }
}
