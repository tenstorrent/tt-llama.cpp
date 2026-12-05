// SPDX-License-Identifier: MIT

#include <cstdint>

// Phase zones for the device profiler where REL_BIAS_ZONES is defined (kernel_profiler.hpp's DeviceZoneScopedN).
#if defined(REL_BIAS_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define RB_ZONE(name) DeviceZoneScopedN(name)
#else
#define RB_ZONE(name)
#endif

// Writer of the rel_bias_mask program (rel_bias_mask.cpp): per block b of this core's run [first, last), head h's row of
// the computed tile (rows = heads) as row 0 of a scratch tile whose other rows stay zero, stored to page h x blocks + b
// of the [1, H, 1, n] output. Named compile args: heads, blocks, tile_bytes, value_bytes. Compile args: the output
// accessor. Runtime args: its address, first, last. In the decode form (decode_form) the computed tile (rows = heads) is
// page b of the [1, 1, H, n] output as it is.

void kernel_main() {
    RB_ZONE("RB-W-all");
    constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
    constexpr uint32_t blocks = get_named_compile_time_arg_val("blocks");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr uint32_t value_bytes = get_named_compile_time_arg_val("value_bytes");
    constexpr bool decode_form = get_named_compile_time_arg_val("decode_form") == 1;
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t last = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16, cb_scratch = 17;
    constexpr uint32_t face_row_words = 16 * value_bytes / 4, face_words = 256 * value_bytes / 4;

    if constexpr (decode_form) {
        for (uint32_t b = first; b < last; ++b) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(b, out, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
        noc_async_write_barrier();
        return;
    }
    volatile tt_l1_ptr uint32_t * scratch = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_scratch));
    for (uint32_t i = 0; i < tile_bytes / 4; ++i) {
        scratch[i] = 0;
    }
    for (uint32_t b = first; b < last; ++b) {
        cb_wait_front(cb_out, 1);
        volatile tt_l1_ptr uint32_t * from = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_read_ptr(cb_out));
        for (uint32_t h = 0; h < heads; ++h) {
            // row h sits in faces 2 (h / 16) and 2 (h / 16) + 1 at row h % 16; row 0 in faces 0 and 1
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t src = ((h >> 4) * 2 + f) * face_words + (h & 15) * face_row_words, dst = f * face_words;
                for (uint32_t w = 0; w < face_row_words; ++w) {
                    scratch[dst + w] = from[src + w];
                }
            }
            noc_async_write_page(h * blocks + b, out, reinterpret_cast<uint32_t>(scratch));
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
