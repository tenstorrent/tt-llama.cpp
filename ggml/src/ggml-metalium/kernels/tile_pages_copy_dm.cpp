// SPDX-License-Identifier: MIT

#include <cstdint>
// Copies whole pages between two interleaved tensors of one page size: page src_page + i of the source to page dst_page + i
// of the destination for i in [first, last), through an L1 relay of `batch` pages (CB 0). Pages are copied as bytes.
// Compile args: 0 batch, then the source TensorAccessorArgs, then the destination's.
// Runtime args:
//   0 src_addr, 1 dst_addr (DRAM bases), 2 page_bytes, 3 src_page, 4 dst_page (first pages of the copy),
//   5 first, 6 last (page index range of this core),
//   7 grid_rows, 8 grid_cols, 9 block_pages: grid_rows 0 = page i goes to dst_page + i; else page i (offset o = i %
//     block_pages in run q = i / block_pages, at row q / grid_cols, column q % grid_cols) goes to the transposed position
//     ((q % grid_cols) * grid_rows + q / grid_cols) * block_pages + o,
//   10 inner_runs, 11 outer_stride, 12 inner_stride: gather (grid_rows 0), inner_runs nonzero: page i is read from source
//     page src_page + (q / inner_runs) * outer_stride + (q % inner_runs) * inner_stride + o and written to dst_page + i.

void kernel_main() {
    const uint32_t src_addr   = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr   = get_arg_val<uint32_t>(1);
    const uint32_t page_bytes = get_arg_val<uint32_t>(2);
    const uint32_t src_page   = get_arg_val<uint32_t>(3);
    const uint32_t dst_page   = get_arg_val<uint32_t>(4);
    const uint32_t first      = get_arg_val<uint32_t>(5);
    const uint32_t last       = get_arg_val<uint32_t>(6);
    const uint32_t grid_rows  = get_arg_val<uint32_t>(7);
    const uint32_t grid_cols  = get_arg_val<uint32_t>(8);
    const uint32_t block      = get_arg_val<uint32_t>(9);
    const uint32_t inner_runs   = get_arg_val<uint32_t>(10);
    const uint32_t outer_stride = get_arg_val<uint32_t>(11);
    const uint32_t inner_stride = get_arg_val<uint32_t>(12);

    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr auto src_args = TensorAccessorArgs<1>();
    constexpr uint32_t SRC_NA = TensorAccessorArgs<1>::num_compile_time_args();
    constexpr auto dst_args = TensorAccessorArgs<1 + SRC_NA>();
    const auto src_acc = TensorAccessor(src_args, src_addr, page_bytes);
    const auto dst_acc = TensorAccessor(dst_args, dst_addr, page_bytes);

    const uint32_t l1 = get_write_ptr(0);
    for (uint32_t i = first; i < last; i += batch) {
        const uint32_t n = (last - i < batch) ? (last - i) : batch;
        for (uint32_t j = 0; j < n; j++) {
            const uint32_t q = (i + j) / block;
            const uint32_t page = inner_runs == 0 ? src_page + i + j
                                                  : src_page + (q / inner_runs) * outer_stride + (q % inner_runs) * inner_stride + (i + j) % block;
            noc_async_read(src_acc.get_noc_addr(page, 0), l1 + j * page_bytes, page_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < n; j++) {
            const uint32_t q = (i + j) / block;
            const uint32_t page = grid_rows == 0 ? dst_page + i + j
                                                 : ((q % grid_cols) * grid_rows + q / grid_cols) * block + (i + j) % block;
            noc_async_write(l1 + j * page_bytes, dst_acc.get_noc_addr(page, 0), page_bytes);
        }
        noc_async_write_barrier();
    }
}
