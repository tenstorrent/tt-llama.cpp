// SPDX-License-Identifier: MIT

#include <cstdint>

// Data movement of the conv_state_rows program (gdn_prefill_glue.cpp): the K = taps - 1 history rows of a token-major conv
// window between a recurrent store's row fold (FLOAT32, the [K, C] window of a sequence in ggml order, k fastest, in rows
// of 32) and tiles. Unit u of [first, last) is (sequence b, channel tile c) = (u / ct, u % ct); its 32 K values are fold
// rows base + b K ct + K c + m, m < K.
// Named compile args: mode (0 fold_to_history, 1 tokens_to_fold), k (rows), ct (channel tiles). Compile args: the source
// accessor, then the destination's. Runtime args: source address, destination address, fold base row (mode 0: of the
// source; mode 1: of the destination), first, last, then for mode 1 the token tiles of x and the tokens T.
//   fold_to_history  -> [1, B, K, C] BFLOAT16 TILE (one tile row a sequence, rows past K zero), round to nearest even
//   tokens_to_fold   the last K token rows of x [1, B, T, C] BFLOAT16 TILE -> the fold rows (exact), written in place

namespace {
constexpr uint32_t fold_tile_bytes = 4096;
constexpr uint32_t half_row_bytes = 64;
inline uint32_t row_offset32(uint32_t r) { return ((r >> 4) * 2 * 256 + (r & 15) * 16) * 4; }
// element (r, c) of a 32 x 32 tile in face order
inline uint32_t tile_index(uint32_t r, uint32_t c) { return (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15); }
inline uint16_t to_bf16(uint32_t u) {
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x40);   // quiet NaN
    }
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
    constexpr uint32_t K = get_named_compile_time_arg_val("k");
    constexpr uint32_t ct = get_named_compile_time_arg_val("ct");
    constexpr uint32_t src_bytes = mode == 0 ? fold_tile_bytes : 2048;
    constexpr uint32_t dst_bytes = mode == 0 ? 2048 : fold_tile_bytes;
    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(0), src_bytes);
    const auto dst = TensorAccessor(dst_args, get_arg_val<uint32_t>(1), dst_bytes);
    const uint32_t base = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t last = get_arg_val<uint32_t>(4);
    const uint32_t tt = get_arg_val<uint32_t>(5);
    const uint32_t T = get_arg_val<uint32_t>(6);
    // circular buffer 0: [0, 8 KB) staging of source tiles or fold rows, [8 KB, 12 KB) the tile or rows built
    const uint32_t stage = get_write_ptr(0);
    const uint32_t built = stage + 8192;

    for (uint32_t u = first; u < last; ++u) {
        const uint32_t b = u / ct, c = u % ct;
        if constexpr (mode == 0) {
            // the K fold rows, 32 FLOAT32 each, back to back
            for (uint32_t m = 0; m < K; ++m) {
                const uint32_t row = base + b * K * ct + K * c + m;
                const uint32_t from = row_offset32(row % 32);
                noc_async_read(src.get_noc_addr(row / 32, from), stage + m * 128, half_row_bytes);
                noc_async_read(src.get_noc_addr(row / 32, from + 1024), stage + m * 128 + 64, half_row_bytes);
            }
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
            volatile tt_l1_ptr uint32_t* out32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(built);
            for (uint32_t i = 0; i < 512; ++i) {
                out32[i] = 0;
            }
            volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(built);
            for (uint32_t j = 0; j < 32; ++j) {
                for (uint32_t k = 0; k < K; ++k) {
                    out[tile_index(k, j)] = to_bf16(in[K * j + k]);
                }
            }
            noc_async_write(built, dst.get_noc_addr(b * ct + c, 0), 2048);
            noc_async_write_barrier();
        } else {
            // the token tile rows holding tokens T - K .. T - 1 (one or two)
            const uint32_t t0 = T - K, r0 = t0 / 32, r1 = (T - 1) / 32;
            for (uint32_t r = r0; r <= r1; ++r) {
                noc_async_read(src.get_noc_addr((b * tt + r) * ct + c, 0), stage + (r - r0) * 2048, 2048);
            }
            noc_async_read_barrier();
            volatile tt_l1_ptr uint16_t* in = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage);
            volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(built);
            for (uint32_t j = 0; j < 32; ++j) {
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t t = t0 + k;
                    out[K * j + k] = static_cast<uint32_t>(in[(t / 32 - r0) * 1024 + tile_index(t % 32, j)]) << 16;
                }
            }
            for (uint32_t m = 0; m < K; ++m) {
                const uint32_t row = base + b * K * ct + K * c + m;
                const uint32_t to = row_offset32(row % 32);
                noc_async_write(built + m * 128, dst.get_noc_addr(row / 32, to), half_row_bytes);
                noc_async_write(built + m * 128 + 64, dst.get_noc_addr(row / 32, to + 1024), half_row_bytes);
            }
            noc_async_write_barrier();
        }
    }
}
