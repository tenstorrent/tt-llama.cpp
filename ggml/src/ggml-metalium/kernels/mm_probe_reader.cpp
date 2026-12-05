// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the mm_probe program (mm_probe.cpp): x's K tiles to cb 0, w's to cb 1 (with variant bit 0 clear, each w tile
// transposed in L1 by element); a zero FLOAT32 tile to cb 2. Named compile args: k_tiles, x_bytes, w_bytes, w_elem, variant.

namespace {
inline uint32_t at(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t x_bytes = get_named_compile_time_arg_val("x_bytes");
    constexpr uint32_t w_bytes = get_named_compile_time_arg_val("w_bytes");
    constexpr uint32_t w_elem = get_named_compile_time_arg_val("w_elem");
    constexpr uint32_t variant = get_named_compile_time_arg_val("variant");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_bytes);
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(1), w_bytes);

    cb_reserve_back(0, k_tiles);
    cb_reserve_back(1, k_tiles);
    for (uint32_t k = 0; k < k_tiles; ++k) {
        noc_async_read_page(k, x, get_write_ptr(0) + k * x_bytes);
        noc_async_read_page(k, w, get_write_ptr(1) + k * w_bytes);
    }
    noc_async_read_barrier();
    if constexpr ((variant & 1u) == 0) {
        for (uint32_t k = 0; k < k_tiles; ++k) {
            const uint32_t base = get_write_ptr(1) + k * w_bytes;
            for (uint32_t r = 0; r < 32; ++r) {
                for (uint32_t c = r + 1; c < 32; ++c) {
                    if constexpr (w_elem == 2) {
                        volatile tt_l1_ptr uint16_t * p = reinterpret_cast<volatile tt_l1_ptr uint16_t *>(base);
                        const uint16_t v = p[at(r, c)];
                        p[at(r, c)] = p[at(c, r)];
                        p[at(c, r)] = v;
                    } else {
                        volatile tt_l1_ptr uint32_t * p = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(base);
                        const uint32_t v = p[at(r, c)];
                        p[at(r, c)] = p[at(c, r)];
                        p[at(c, r)] = v;
                    }
                }
            }
        }
    }
    cb_push_back(0, k_tiles);
    cb_push_back(1, k_tiles);
    cb_reserve_back(2, 1);
    volatile tt_l1_ptr uint32_t * z = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(2));
    for (uint32_t i = 0; i < 1024; ++i) {
        z[i] = 0;
    }
    cb_push_back(2, 1);
    cb_reserve_back(3, 1);
    volatile tt_l1_ptr uint32_t * zb = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(3));
    for (uint32_t i = 0; i < 512; ++i) {
        zb[i] = 0;
    }
    cb_push_back(3, 1);
}
