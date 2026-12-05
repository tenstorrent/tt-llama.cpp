// SPDX-License-Identifier: MIT

#include <cstdint>
// The expert-groups row copy (expert_groups.hpp) over the pairs [pair_begin, pair_end) of this core: a pair whose row
// r = pair_rows[p] lies in [first, first + count) copies one whole row page, dst p <- src r - first. A page is copied
// as bytes, so the dtype does not enter. The reads of one half of the relay overlap the writes of the other.
//
// Compile args: 0 rows a relay half, then the TensorAccessorArgs of the source rows, the pair rows (one UINT32
//               ROW_MAJOR page) and the destination rows.
// Runtime args: 0 source address, 1 pair rows address, 2 destination address, 3 the row page bytes (aligned, the same
//               for both), 4 first, 5 count, 6 pair_begin (a multiple of 16), 7 pair_end, 8 the pair rows' aligned
//               page bytes.
// Circular buffers (scratch, never pushed): 0 the relay (two halves), 1 this core's pair rows.

namespace {

constexpr uint32_t RELAY = get_compile_time_arg_val(0);

inline uint32_t align64(uint32_t address) { return (address + 63) & ~63u; }

} // namespace

void kernel_main() {
    const uint32_t src_address = get_arg_val<uint32_t>(0);
    const uint32_t rows_address = get_arg_val<uint32_t>(1);
    const uint32_t dst_address = get_arg_val<uint32_t>(2);
    const uint32_t row_bytes = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t count = get_arg_val<uint32_t>(5);
    const uint32_t pair_begin = get_arg_val<uint32_t>(6);
    const uint32_t pair_end = get_arg_val<uint32_t>(7);
    const uint32_t rows_page_bytes = get_arg_val<uint32_t>(8);
    if (pair_begin >= pair_end) {
        return;
    }

    constexpr auto src_args = TensorAccessorArgs<1>();
    constexpr auto rows_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_address, row_bytes);
    const auto pair_rows = TensorAccessor(rows_args, rows_address, rows_page_bytes);
    const auto dst = TensorAccessor(dst_args, dst_address, row_bytes);

    const uint32_t relay = align64(get_write_ptr(0));
    const uint32_t rows_l1 = align64(get_write_ptr(1));
    {
        // the last core's chunk ends inside the page's alignment padding
        const uint32_t offset = pair_begin * 4;
        const uint32_t bytes = align64((pair_end - pair_begin) * 4);
        noc_async_read(pair_rows.get_noc_addr(0, offset), rows_l1, bytes < rows_page_bytes - offset ? bytes : rows_page_bytes - offset);
        noc_async_read_barrier();
    }
    const volatile tt_l1_ptr uint32_t * rows = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(rows_l1);

    uint32_t dst_rows[2][RELAY];
    uint32_t half = 0, filled = 0;
    bool writing = false;
    // the filled half's reads land, the other half's writes drain, then the filled half is written
    const auto flush = [&] {
        if (filled == 0) {
            return;
        }
        noc_async_read_barrier();
        if (writing) {
            noc_async_write_barrier();
        }
        for (uint32_t i = 0; i < filled; i++) {
            noc_async_write(relay + (half * RELAY + i) * row_bytes, dst.get_noc_addr(dst_rows[half][i]), row_bytes);
        }
        writing = true;
        half ^= 1;
        filled = 0;
    };
    for (uint32_t p = pair_begin; p < pair_end; p++) {
        const uint32_t r = rows[p - pair_begin];
        if (r < first || r - first >= count) {
            continue;
        }
        dst_rows[half][filled] = p;
        noc_async_read(src.get_noc_addr(r - first), relay + (half * RELAY + filled) * row_bytes, row_bytes);
        if (++filled == RELAY) {
            flush();
        }
    }
    flush();
    noc_async_write_barrier();
}
