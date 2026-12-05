// SPDX-License-Identifier: MIT

#include <cstdint>
#include "kvq/kvq_block.h"
// Quantizes token rows into a Q8_0 / Q4_0 KV cache held as GGUF decoder records, in place. Record (T, kt) holds cache
// rows 32 T .. 32 T + 31, channels 32 kt .. 32 kt + 31. Source token t is row t of a [1, 1, tokens, width] TILE tensor
// (BFLOAT16 or FLOAT32); it lands at cache row index[t] (negative or past n_rows: skipped). Item i = g * KT + kt takes
// channel tile kt of every token whose record row T has T % G == g, so no two items touch one record. A record is
// read once, patched for each of its tokens in a row, and written back.
//
// Both data movement cores of a Tensix core run it, each on its own items and L1 scratch (circular buffers CB .. CB + 2).
// Compile args: 0 type (ggml_type), 1 esize (2 or 4), 2 KT, 3 G, 4 record bytes, 5 CB, then the rows', the index's and the
// records' TensorAccessorArgs.
// Runtime args: 0 rows_addr, 1 index_addr, 2 records_addr, 3 tokens, 4 n_rows, 5 index page bytes, 6 first item,
// 7 last item.

namespace {
constexpr uint32_t index_chunk = 256;
}

void kernel_main() {
    const uint32_t rows_addr = get_arg_val<uint32_t>(0);
    const uint32_t index_addr = get_arg_val<uint32_t>(1);
    const uint32_t records_addr = get_arg_val<uint32_t>(2);
    const uint32_t tokens = get_arg_val<uint32_t>(3);
    const uint32_t n_rows = get_arg_val<uint32_t>(4);
    const uint32_t index_bytes = get_arg_val<uint32_t>(5);
    const uint32_t first = get_arg_val<uint32_t>(6);
    const uint32_t last = get_arg_val<uint32_t>(7);

    constexpr uint32_t type = get_compile_time_arg_val(0);
    constexpr uint32_t esize = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr uint32_t G = get_compile_time_arg_val(3);
    constexpr uint32_t record_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t CB = get_compile_time_arg_val(5);
    constexpr auto rows_args = TensorAccessorArgs<6>();
    constexpr uint32_t ROWS_NA = TensorAccessorArgs<6>::num_compile_time_args();
    constexpr auto index_args = TensorAccessorArgs<6 + ROWS_NA>();
    constexpr uint32_t INDEX_NA = TensorAccessorArgs<6 + ROWS_NA>::num_compile_time_args();
    constexpr auto records_args = TensorAccessorArgs<6 + ROWS_NA + INDEX_NA>();
    constexpr uint32_t tile_bytes = 1024 * esize;
    const auto rows_acc = TensorAccessor(rows_args, rows_addr, tile_bytes);
    const auto index_acc = TensorAccessor(index_args, index_addr, index_bytes);
    const auto records_acc = TensorAccessor(records_args, records_addr, record_bytes);

    const uint32_t l1_tile = get_write_ptr(CB);
    const uint32_t l1_index = get_write_ptr(CB + 1);
    uint8_t* record = reinterpret_cast<uint8_t*>(get_write_ptr(CB + 2));
    volatile tt_l1_ptr int32_t* index = reinterpret_cast<volatile tt_l1_ptr int32_t*>(l1_index);

    for (uint32_t item = first; item < last; item++) {
        const uint32_t kt = item % KT;
        const uint32_t g = item / KT;
        uint32_t held = ~0u;      // the record row in L1
        uint32_t tile_row = ~0u;  // the source tile row in L1
        uint32_t index_begin = 0, index_count = 0;
        for (uint32_t t = 0; t < tokens; t++) {
            if (t >= index_begin + index_count) {
                index_begin = t;
                index_count = tokens - t < index_chunk ? tokens - t : index_chunk;
                noc_async_read(index_acc.get_noc_addr(0, t * 4), l1_index, index_count * 4);
                noc_async_read_barrier();
            }
            const int32_t r = index[t - index_begin];
            if (r < 0 || uint32_t(r) >= n_rows || (uint32_t(r) / 32) % G != g) {
                continue;
            }
            const uint32_t T = uint32_t(r) / 32;
            bool reading = false;
            if (T != held) {
                if (held != ~0u) {
                    noc_async_write(get_write_ptr(CB + 2), records_acc.get_noc_addr(held * KT + kt), record_bytes);
                    noc_async_write_barrier();
                }
                noc_async_read(records_acc.get_noc_addr(T * KT + kt), get_write_ptr(CB + 2), record_bytes);
                held = T;
                reading = true;
            }
            if (t / 32 != tile_row) {
                tile_row = t / 32;
                noc_async_read(rows_acc.get_noc_addr(tile_row * KT + kt), l1_tile, tile_bytes);
                reading = true;
            }
            if (reading) {
                noc_async_read_barrier();
            }

            // Row t % 32 of the tile: 16 values in face 2 (t % 32 / 16), 16 in the face after it, read a word at a time.
            const uint32_t rr = t % 32;
            const uint32_t at = (rr / 16) * 2 * 256 + (rr % 16) * 16;
            float x[32];
            for (uint32_t half = 0; half < 2; half++) {
                const uint32_t e = at + half * 256;
                if constexpr (esize == 2) {
                    const uint32_t* w = reinterpret_cast<const uint32_t*>(l1_tile) + e / 2;
                    for (uint32_t c = 0; c < 8; c++) {
                        const uint32_t pair = w[c];
                        x[16 * half + 2 * c] = kvq::float_of(pair << 16);
                        x[16 * half + 2 * c + 1] = kvq::float_of(pair & 0xFFFF0000u);
                    }
                } else {
                    const uint32_t* w = reinterpret_cast<const uint32_t*>(l1_tile) + e;
                    for (uint32_t c = 0; c < 16; c++) {
                        x[16 * half + c] = kvq::float_of(w[c]);
                    }
                }
            }
            uint16_t d;
            uint8_t q[32];
            if constexpr (type == kvq::TYPE_Q8_0) {
                kvq::quantize_q8_0<esize == 2>(x, &d, q);
            } else {
                kvq::quantize_q4_0<esize == 2>(x, &d, q);
            }
            if constexpr (type == kvq::TYPE_Q8_0) {
                kvq::place_q8_0(record, uint32_t(r) % 32, d, q);
            } else {
                kvq::place_q4_0(record, uint32_t(r) % 32, d, q);
            }
        }
        if (held != ~0u) {
            noc_async_write(get_write_ptr(CB + 2), records_acc.get_noc_addr(held * KT + kt), record_bytes);
            noc_async_write_barrier();
        }
    }
}
