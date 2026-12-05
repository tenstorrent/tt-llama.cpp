// SPDX-License-Identifier: MIT

#include <cstdint>
// The rows of a one-tile-row TILE tensor into its ROW_MAJOR copy (ttggml::tile_row_readback): tiles [t0, t1), BATCH at a
// time. Row r of tile t is 16 values in face r / 16 * 2 and 16 in the face after it; each is read as the 64-byte aligned
// chunk that holds it (a pair of BFLOAT16 rows, one FLOAT32 row), copied into the row's 32 values, and written at
// value 32 t of row r.
// Compile args: 0 R, 1 element bytes (2 or 4), 2 BATCH, 3 tile page bytes, 4 row page bytes, then the source's and the
// destination's TensorAccessorArgs. Runtime args: 0 source address, 1 destination address, 2 t0, 3 t1.

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2);
    const uint32_t t1 = get_arg_val<uint32_t>(3);
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t E = get_compile_time_arg_val(1);
    constexpr uint32_t BATCH = get_compile_time_arg_val(2);
    constexpr uint32_t tile_page = get_compile_time_arg_val(3);
    constexpr uint32_t row_page = get_compile_time_arg_val(4);
    constexpr auto src_args = TensorAccessorArgs<5>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr, tile_page);
    const auto dst = TensorAccessor(dst_args, dst_addr, row_page);

    // a chunk is 64 bytes: two BFLOAT16 face rows or one FLOAT32 face row
    constexpr uint32_t rows_a_chunk = E == 2 ? 2 : 1;
    constexpr uint32_t chunks = 2 * ((R + rows_a_chunk - 1) / rows_a_chunk);
    const uint32_t base = get_write_ptr(0);
    const uint32_t assembled = base + BATCH * chunks * 64;
    constexpr uint32_t row_bytes = 32 * E;
    for (uint32_t first = t0; first < t1; first += BATCH) {
        const uint32_t count = t1 - first < BATCH ? t1 - first : BATCH;
        for (uint32_t i = 0; i < count; i++) {
            for (uint32_t k = 0; k < chunks / 2; k++) {
                const uint32_t r = k * rows_a_chunk;
                for (uint32_t half = 0; half < 2; half++) {
                    const uint32_t face = (r / 16) * 2 + half;
                    const uint32_t at = (face * 256 + (r % 16) * 16) * E;
                    noc_async_read(src.get_noc_addr(first + i, at), base + (i * chunks + 2 * k + half) * 64, 64);
                }
            }
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < count; i++) {
            for (uint32_t r = 0; r < R; r++) {
                const uint32_t k = r / rows_a_chunk, within = (r % rows_a_chunk) * 16 * E;
                auto* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(assembled + (i * R + r) * row_bytes);
                for (uint32_t half = 0; half < 2; half++) {
                    const auto* from =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + (i * chunks + 2 * k + half) * 64 + within);
                    for (uint32_t w = 0; w < 16 * E / 4; w++) {
                        to[half * 16 * E / 4 + w] = from[w];
                    }
                }
                noc_async_write(assembled + (i * R + r) * row_bytes, dst.get_noc_addr(r, (first + i) * row_bytes), row_bytes);
            }
        }
        noc_async_write_barrier();
    }
}
