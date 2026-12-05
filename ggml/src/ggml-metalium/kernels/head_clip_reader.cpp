// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the head_clip program (head_clip.cpp): the col_tiles x tiles of the one tile row (rows = heads), with the rows
// past `heads` and the columns past `width` zeroed (they enter the row sums), and the scale's tiles (values in row 0).
// With row_heads, x is one row of the heads side by side: each head's 16-value face rows are read (64 B from the face's
// row 0) and copied into its row of the zeroed x tiles. scaled: 0 none, 1 a row of D values, 2 an [H, D] plane.
// With has_tau, tau's (0, 0) value is relayed down column 0 of an FLOAT32 tile. Named compile args: col_tiles, heads, width,
// scaled, x_bytes, s_bytes, x_elem, row_heads, has_tau, t_bytes, t_elem. Compile args: the x, scale and tau accessors.
// Runtime args: their addresses, then this core's head rows [h0, h1) (the other rows are zero).

void kernel_main() {
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
    constexpr uint32_t width = get_named_compile_time_arg_val("width");
    constexpr bool scaled = get_named_compile_time_arg_val("scaled") != 0;
    constexpr uint32_t row_heads = get_named_compile_time_arg_val("row_heads");
    constexpr uint32_t x_bytes = get_named_compile_time_arg_val("x_bytes");
    constexpr uint32_t s_bytes = get_named_compile_time_arg_val("s_bytes");
    constexpr uint32_t x_elem = get_named_compile_time_arg_val("x_elem");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto s_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_bytes);
    const auto s = TensorAccessor(s_args, get_arg_val<uint32_t>(1), s_bytes);
    constexpr bool has_tau = get_named_compile_time_arg_val("has_tau") == 1;
    constexpr uint32_t t_bytes = get_named_compile_time_arg_val("t_bytes");
    constexpr uint32_t t_elem = get_named_compile_time_arg_val("t_elem");
    const auto t = TensorAccessor(t_args, get_arg_val<uint32_t>(2), t_bytes);
    const uint32_t h0 = get_arg_val<uint32_t>(3), h1 = get_arg_val<uint32_t>(4);
    // tau's one value down column 0 of an FLOAT32 tile (cb 5), for the compute's factor
    const auto relay_tau = [&] {
        if constexpr (has_tau) {
            constexpr uint32_t cb_t = 4, cb_col = 5;
            cb_reserve_back(cb_t, 1);
            noc_async_read_page(0, t, get_write_ptr(cb_t));
            noc_async_read_barrier();
            const uint32_t word = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_t))[0];
            const uint32_t bits = t_elem == 4 ? word : (word & 0xffffu) << 16;
            cb_reserve_back(cb_col, 1);
            volatile tt_l1_ptr uint32_t * col = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_col));
            for (uint32_t r = 0; r < 32; ++r) {
                col[(r >> 4) * 512 + (r & 15) * 16] = bits;
            }
            cb_push_back(cb_col, 1);
        }
    };
    constexpr uint32_t cb_x = 0, cb_s = 1;

    cb_reserve_back(cb_x, cols);
    const uint32_t xb = get_write_ptr(cb_x);
    if constexpr (row_heads != 0) {
        constexpr uint32_t cb_rows = 3;
        constexpr uint32_t chunks = width / 16;             // face rows a head
        constexpr uint32_t face = 256 * x_elem;
        constexpr uint32_t face_row = 16 * x_elem;
        const uint32_t staged = (get_write_ptr(cb_rows) + 63) & ~63u;
        for (uint32_t h = h0; h < h1; ++h) {
            for (uint32_t c = 0; c < chunks; ++c) {
                const uint32_t e = h * width + c * 16;
                noc_async_read(x.get_noc_addr(e / 32) + ((e / 16) & 1) * face, staged + (h * chunks + c) * 64, 64);
            }
        }
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t off = 0; off < cols * x_bytes; off += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, xb + off, MEM_ZEROS_SIZE);
        }
        if constexpr (scaled) {
            cb_reserve_back(cb_s, cols);
            const uint32_t sb = get_write_ptr(cb_s);
            for (uint32_t j = 0; j < cols; ++j) {
                noc_async_read_page(j, s, sb + j * s_bytes);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t h = h0; h < h1; ++h) {
            for (uint32_t c = 0; c < chunks; ++c) {
                const volatile tt_l1_ptr uint32_t * src =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(staged + (h * chunks + c) * 64);
                volatile tt_l1_ptr uint32_t * dst = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(
                    xb + (c / 2) * x_bytes + ((h >> 4) * 2 + (c & 1)) * face + (h & 15) * face_row);
                for (uint32_t w = 0; w < face_row / 4; ++w) {
                    dst[w] = src[w];
                }
            }
        }
        cb_push_back(cb_x, cols);
        if constexpr (scaled) {
            cb_push_back(cb_s, cols);
        }
        relay_tau();
        return;
    }
    for (uint32_t j = 0; j < cols; ++j) {
        noc_async_read_page(j, x, xb + j * x_bytes);
    }
    if constexpr (scaled) {
        cb_reserve_back(cb_s, cols);
        const uint32_t sb = get_write_ptr(cb_s);
        for (uint32_t j = 0; j < cols; ++j) {
            noc_async_read_page(j, s, sb + j * s_bytes);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    // zero (r, c) outside this core's rows [h0, h1) or for c >= width
    for (uint32_t j = 0; j < cols; ++j) {
        const uint32_t tile = xb + j * x_bytes;
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t c = 0; c < 32; ++c) {
                if (r >= h0 && r < h1 && j * 32 + c < width) {
                    continue;
                }
                const uint32_t e = ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
                if constexpr (x_elem == 4) {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t *>(tile)[e] = 0;
                } else {
                    reinterpret_cast<volatile tt_l1_ptr uint16_t *>(tile)[e] = 0;
                }
            }
        }
    }
    cb_push_back(cb_x, cols);
    if constexpr (scaled) {
        cb_push_back(cb_s, cols);
    }
    relay_tau();
}
