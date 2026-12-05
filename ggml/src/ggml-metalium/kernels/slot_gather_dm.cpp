// SPDX-License-Identifier: MIT

#include <cstdint>
// One token's k picks of a one-column table: out[q] = table[index[q]], q < k, written as a [1, 1, k, 1] TILE (element q
// at row q, column 0; every other element zero). The table is a TILE vector, [1, 1, W, 1] (element e at row e of tile
// row e / 32) or [1, 1, 1, W] (element e at column e of tile e / 32), read whole into L1 with the index's first page,
// so a replayed trace picks the entries the current index names. An entry is copied as bytes: the values are exact.
// An index past the table is clamped to its last entry (the host cannot check a device value; the CPU gather asserts).
//
// Compile args: 0 esize (2 or 4 bytes an element), 1 column (1 for the [W, 1] table), 2 index_tile (1: the index is a
//               UINT32 TILE, element q at row 0 column q; 0: ROW_MAJOR, element q of its first page), 3 index_bytes
//               (its first page), 4 table_pages, 5 tile_bytes, then the table's, the index's and the result's
//               TensorAccessorArgs.
// Runtime args: 0 table_addr, 1 index_addr, 2 dst_addr, 3 k, 4 entries (W).

namespace {
inline uint32_t tile_element(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}
}  // namespace

void kernel_main() {
    const uint32_t table_addr = get_arg_val<uint32_t>(0);
    const uint32_t index_addr = get_arg_val<uint32_t>(1);
    const uint32_t dst_addr   = get_arg_val<uint32_t>(2);
    const uint32_t k          = get_arg_val<uint32_t>(3);
    const uint32_t entries    = get_arg_val<uint32_t>(4);

    constexpr uint32_t esize       = get_compile_time_arg_val(0);
    constexpr bool column          = get_compile_time_arg_val(1) != 0;
    constexpr bool index_tile      = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t index_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t table_pages = get_compile_time_arg_val(4);
    constexpr uint32_t tile_bytes  = get_compile_time_arg_val(5);
    constexpr auto table_args = TensorAccessorArgs<6>();
    constexpr uint32_t TA = TensorAccessorArgs<6>::num_compile_time_args();
    constexpr auto index_args = TensorAccessorArgs<6 + TA>();
    constexpr uint32_t IA = TensorAccessorArgs<6 + TA>::num_compile_time_args();
    constexpr auto dst_args = TensorAccessorArgs<6 + TA + IA>();
    const auto table_acc = TensorAccessor(table_args, table_addr, tile_bytes);
    const auto index_acc = TensorAccessor(index_args, index_addr, index_bytes);
    const auto dst_acc = TensorAccessor(dst_args, dst_addr, tile_bytes);

    const uint32_t l1_table = get_write_ptr(0);
    const uint32_t l1_index = get_write_ptr(1);
    const uint32_t l1_out = get_write_ptr(2);
    noc_async_read(index_acc.get_noc_addr(0, 0), l1_index, index_bytes);
    for (uint32_t p = 0; p < table_pages; p++) {
        noc_async_read(table_acc.get_noc_addr(p, 0), l1_table + p * tile_bytes, tile_bytes);
    }
    volatile tt_l1_ptr uint32_t* out_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_out);
    for (uint32_t w = 0; w < tile_bytes / 4; w++) {
        out_words[w] = 0;
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* index = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_index);
    for (uint32_t q = 0; q < k; q++) {
        uint32_t id = index[index_tile ? tile_element(0, q) : q];
        if (id >= entries) {
            id = entries - 1;
        }
        const uint32_t page = id >> 5;
        const uint32_t at = column ? tile_element(id & 31, 0) : tile_element(0, id & 31);
        const uint32_t to = tile_element(q, 0);
        if constexpr (esize == 4) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_out)[to] =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_table + page * tile_bytes)[at];
        } else {
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_out)[to] =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_table + page * tile_bytes)[at];
        }
    }
    noc_async_write(l1_out, dst_acc.get_noc_addr(0, 0), tile_bytes);
    noc_async_write_barrier();
}
