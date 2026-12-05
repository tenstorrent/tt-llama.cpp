// SPDX-License-Identifier: MIT

#include <cstdint>
#include "kvq/kvq_block.h"
// Writer of the one-token rotated K/V write (ttggml::kvq_rotate_write): channel tile c's 32 rotated values (row 0 of
// c_16, or row b of it for a [1, 1, H, D] source) quantized into row r % 32 of record (r / 32, c), r the token's cache
// row (index page; negative or past n_rows: nothing written). Record (T, kt) holds cache rows 32 T .. 32 T + 31,
// channels 32 kt .. 32 kt + 31.
// Compile args: 0 type (ggml_type), 1 esize (2 or 4), 2 NT, 3 KT, 4 heads, 5 n_rows, 6 record bytes, then the index's and
// the records' TensorAccessorArgs. Runtime args: 0 index address, 1 records address, 2 c.

void kernel_main() {
    const uint32_t index_addr = get_arg_val<uint32_t>(0);
    const uint32_t records_addr = get_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(2);
    constexpr uint32_t type = get_compile_time_arg_val(0);
    constexpr uint32_t esize = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t KT = get_compile_time_arg_val(3);
    constexpr bool heads = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t n_rows = get_compile_time_arg_val(5);
    constexpr uint32_t record = get_compile_time_arg_val(6);
    constexpr auto index_args = TensorAccessorArgs<7>();
    constexpr auto records_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
    const auto index = TensorAccessor(index_args, index_addr, 64);
    const auto records = TensorAccessor(records_args, records_addr, record);

    const uint32_t l1_index = get_write_ptr(tt::CBIndex::c_25), rec = get_write_ptr(tt::CBIndex::c_24);
    noc_async_read(index.get_noc_addr(0), l1_index, 4);
    noc_async_read_barrier();
    const int32_t r = *reinterpret_cast<volatile tt_l1_ptr int32_t*>(l1_index);
    const bool write = r >= 0 && uint32_t(r) < n_rows;
    const uint32_t page = (uint32_t(r) / 32) * KT + c;
    if (write) {
        noc_async_read(records.get_noc_addr(page), rec, record);
    }
    cb_wait_front(tt::CBIndex::c_16, 1);
    if (write) {
        // row rr of the tile: 16 values in face 2 (rr / 16), 16 in the face after it
        const uint32_t rr = heads ? c / NT : 0;
        const uint32_t at = (rr / 16) * 2 * 256 + (rr % 16) * 16;
        const uint32_t l1_tile = get_read_ptr(tt::CBIndex::c_16);
        float x[32];
        for (uint32_t half = 0; half < 2; half++) {
            const uint32_t e0 = at + half * 256;
            if constexpr (esize == 2) {
                const auto* v = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_tile) + e0;
                for (uint32_t k = 0; k < 16; k++) {
                    x[16 * half + k] = kvq::float_of(uint32_t(v[k]) << 16);
                }
            } else {
                const auto* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_tile) + e0;
                for (uint32_t k = 0; k < 16; k++) {
                    x[16 * half + k] = kvq::float_of(v[k]);
                }
            }
        }
        std::uint16_t dq;
        std::uint8_t q[32];
        noc_async_read_barrier();
        auto* bytes = reinterpret_cast<std::uint8_t*>(rec);
        if constexpr (type == kvq::TYPE_Q8_0) {
            kvq::quantize_q8_0<esize == 2>(x, &dq, q);
            kvq::place_q8_0(bytes, uint32_t(r) % 32, dq, q);
        } else {
            kvq::quantize_q4_0<esize == 2>(x, &dq, q);
            kvq::place_q4_0(bytes, uint32_t(r) % 32, dq, q);
        }
        noc_async_write(rec, records.get_noc_addr(page), record);
        noc_async_write_barrier();
    }
    cb_pop_front(tt::CBIndex::c_16, 1);
}
