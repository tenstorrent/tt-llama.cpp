// SPDX-License-Identifier: MIT

#include <cstdint>

// The reader of a row reduction chain (eltwise_chain.cpp, row_reduce_chain): the reduce scaler once (a BFLOAT16 tile of
// 1.0 in the first row of each face), then per unit (a tile row of x) its width tiles, the columns of the last one past
// `valid` zeroed (valid 0: all columns hold x).
// Named compile args: x_bytes, x_f32. Compile args: x's accessor. Runtime args: x address, first, count, width tiles, valid.

void kernel_main() {
    constexpr uint32_t x_bytes = get_named_compile_time_arg_val("x_bytes");
    constexpr bool x_f32 = get_named_compile_time_arg_val("x_f32") == 1;
    constexpr auto x_args = TensorAccessorArgs<0>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t wt = get_arg_val<uint32_t>(3);
    const uint32_t valid = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_x = 0, cb_scaler = 1;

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

    for (uint32_t u = first; u < first + count; ++u) {
        for (uint32_t j = 0; j < wt; ++j) {
            cb_reserve_back(cb_x, 1);
            const uint32_t l1 = get_write_ptr(cb_x);
            noc_async_read_page(u * wt + j, x, l1);
            noc_async_read_barrier();
            if (valid != 0 && j + 1 == wt) {
                // tile layout: four 16 x 16 faces (rows 0-15 cols 0-15, rows 0-15 cols 16-31, rows 16-31 ..., ...)
                for (uint32_t r = 0; r < 32; ++r) {
                    for (uint32_t c = valid; c < 32; ++c) {
                        const uint32_t e = (r / 16) * 512 + (c / 16) * 256 + (r % 16) * 16 + (c % 16);
                        if constexpr (x_f32) {
                            reinterpret_cast<volatile tt_l1_ptr uint32_t *>(l1)[e] = 0;
                        } else {
                            reinterpret_cast<volatile tt_l1_ptr uint16_t *>(l1)[e] = 0;
                        }
                    }
                }
            }
            cb_push_back(cb_x, 1);
        }
    }
}
