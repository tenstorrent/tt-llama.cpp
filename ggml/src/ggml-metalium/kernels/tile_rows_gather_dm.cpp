// SPDX-License-Identifier: MIT

#include <cstdint>
// Gathers whole rows of a row-folded store: destination row i (pages [i * P, (i + 1) * P)) takes source row
// index[index_first + i] (pages [r * P, (r + 1) * P)), P tile pages per row, for the destination pages in
// [first, last) of this core, through an L1 relay of `batch` pages (circular buffer 0). The index is read from the
// device (circular buffer 1 holds its one ROW_MAJOR page), so a replayed trace picks the rows the current index
// names. A page is copied as bytes, so the dtype does not enter. A row index past the source is clamped to its last
// row (the host cannot check a device value; the CPU gather asserts).
//
// Compile args: 0 batch (pages the relay holds), 1 P (pages per row), 2 index_bytes (the index page read into L1),
//               then the source TensorAccessorArgs, the index's, the destination's.
// Runtime args:
//   0 src_addr     DRAM base of the source store
//   1 index_addr   DRAM base of the index (one ROW_MAJOR page of 32-bit rows)
//   2 dst_addr     DRAM base of the destination
//   3 page_bytes   the tile page size of the source and the destination
//   4 index_first  first index element of this gather
//   5 src_rows     rows of the source (the clamp bound)
//   6 first        first destination page handled by this core (inclusive)
//   7 last         one past the last destination page handled by this core

void kernel_main() {
    const uint32_t src_addr    = get_arg_val<uint32_t>(0);
    const uint32_t index_addr  = get_arg_val<uint32_t>(1);
    const uint32_t dst_addr    = get_arg_val<uint32_t>(2);
    const uint32_t page_bytes  = get_arg_val<uint32_t>(3);
    const uint32_t index_first = get_arg_val<uint32_t>(4);
    const uint32_t src_rows    = get_arg_val<uint32_t>(5);
    const uint32_t first       = get_arg_val<uint32_t>(6);
    const uint32_t last        = get_arg_val<uint32_t>(7);

    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr uint32_t P = get_compile_time_arg_val(1);
    constexpr uint32_t index_bytes = get_compile_time_arg_val(2);
    constexpr auto src_args = TensorAccessorArgs<3>();
    constexpr uint32_t SRC_NA = TensorAccessorArgs<3>::num_compile_time_args();
    constexpr auto index_args = TensorAccessorArgs<3 + SRC_NA>();
    constexpr uint32_t IDX_NA = TensorAccessorArgs<3 + SRC_NA>::num_compile_time_args();
    constexpr auto dst_args = TensorAccessorArgs<3 + SRC_NA + IDX_NA>();
    const auto src_acc = TensorAccessor(src_args, src_addr, page_bytes);
    const auto index_acc = TensorAccessor(index_args, index_addr, index_bytes);
    const auto dst_acc = TensorAccessor(dst_args, dst_addr, page_bytes);

    const uint32_t l1 = get_write_ptr(0);
    const uint32_t l1_index = get_write_ptr(1);
    noc_async_read(index_acc.get_noc_addr(0, 0), l1_index, index_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* index = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_index);

    for (uint32_t i = first; i < last; i += batch) {
        const uint32_t n = (last - i < batch) ? (last - i) : batch;
        for (uint32_t j = 0; j < n; j++) {
            const uint32_t page = i + j;
            const uint32_t row = page / P;
            uint32_t r = index[index_first + row];
            if (r >= src_rows) {
                r = src_rows - 1;
            }
            noc_async_read(src_acc.get_noc_addr(r * P + (page - row * P), 0), l1 + j * page_bytes, page_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < n; j++) {
            noc_async_write(l1 + j * page_bytes, dst_acc.get_noc_addr(i + j, 0), page_bytes);
        }
        noc_async_write_barrier();
    }
}
