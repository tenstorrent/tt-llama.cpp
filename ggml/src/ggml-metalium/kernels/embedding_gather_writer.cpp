// SPDX-License-Identifier: MIT

#include <cstdint>

// Byte offset of intra-tile row r, columns [0, 16), in a 32x32 BFLOAT16 tile: four 16x16 faces at 512-byte steps in
// row-major face order (columns [16, 32) sit one face, 512 bytes, further). Must match the packer's face order.
inline uint32_t tile_row_offset(uint32_t r) { return (r / 16) * 2 * 512 + (r % 16) * 32; }

// Writes intra-tile row (first_row + id) % 32 of every cast tile to result row r: result tile (r / 32, ec), intra-tile
// row r % 32, two 32-byte bursts per tile. The core holding the last token zeroes the padding rows of the last result
// tile row so every result tile is defined, in at most three contiguous bursts per column tile (rows [k, 16) are one
// run in each of faces 0 and 1; rows [16, 32) one 1024-byte run over faces 2 and 3 when both are whole, else one run
// in each), never a 32-byte write per row and face.
void kernel_main() {
    uint32_t result_addr = get_arg_val<uint32_t>(0);
    uint32_t index_addr  = get_arg_val<uint32_t>(1);
    uint32_t width_t     = get_arg_val<uint32_t>(2);  // result (= table) width in tiles
    uint32_t n           = get_arg_val<uint32_t>(3);  // ids in the index vector = result rows
    uint32_t first       = get_arg_val<uint32_t>(4);  // first token of this core
    uint32_t count       = get_arg_val<uint32_t>(5);  // tokens of this core
    uint32_t first_row   = get_arg_val<uint32_t>(6);  // table row of id 0

    constexpr uint32_t cb_out   = tt::CBIndex::c_16;
    constexpr uint32_t cb_index = tt::CBIndex::c_2;
    constexpr uint32_t cb_zero  = tt::CBIndex::c_3;

    const uint32_t tile_bytes = get_tile_size(cb_out);
    constexpr auto result_args = TensorAccessorArgs<0>();
    const auto result = TensorAccessor(result_args, result_addr, tile_bytes);
    // Compiled without a page size (RuntimePageSizeAccessorArgs): n * 4 is its page size.
    constexpr auto index_args = TensorAccessorArgs<result_args.next_compile_time_args_offset()>();
    const auto index = TensorAccessor(index_args, index_addr, n * 4);

    cb_reserve_back(cb_index, 1);
    const uint32_t index_l1 = get_write_ptr(cb_index);
    noc_async_read_page(0, index, index_l1);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* ids = (volatile tt_l1_ptr uint32_t*)index_l1;

    for (uint32_t r = first; r < first + count; r++) {
        const uint32_t src_off = tile_row_offset((first_row + ids[r]) % 32);
        const uint32_t dst_off = tile_row_offset(r % 32);
        for (uint32_t ec = 0; ec < width_t; ec++) {
            cb_wait_front(cb_out, 1);
            const uint32_t tile_l1 = get_read_ptr(cb_out);
            const uint32_t page = (r / 32) * width_t + ec;
            for (uint32_t fc = 0; fc < 2; fc++) {
                noc_async_write(tile_l1 + src_off + fc * 512, result.get_noc_addr(page, dst_off + fc * 512), 32);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, 1);
        }
    }

    if (count > 0 && first + count == n && n % 32 != 0) {
        cb_reserve_back(cb_zero, 1);
        const uint32_t zero_l1 = get_write_ptr(cb_zero);
        volatile tt_l1_ptr uint32_t* zero = (volatile tt_l1_ptr uint32_t*)zero_l1;
        for (uint32_t i = 0; i < 1024 / 4; i++) {
            zero[i] = 0;
        }
        const uint32_t k = n % 32;              // first padding row
        const uint32_t k_lo = k < 16 ? 16 : k;  // first padding row of faces 2 and 3
        for (uint32_t ec = 0; ec < width_t; ec++) {
            const uint32_t page = (n / 32) * width_t + ec;
            if (k < 16) {
                const uint32_t bytes = (16 - k) * 32;
                noc_async_write(zero_l1, result.get_noc_addr(page, k * 32), bytes);
                noc_async_write(zero_l1, result.get_noc_addr(page, 512 + k * 32), bytes);
            }
            if (k_lo == 16) {
                noc_async_write(zero_l1, result.get_noc_addr(page, 1024), 1024);
            } else {
                const uint32_t bytes = (32 - k_lo) * 32;
                noc_async_write(zero_l1, result.get_noc_addr(page, 1024 + (k_lo - 16) * 32), bytes);
                noc_async_write(zero_l1, result.get_noc_addr(page, 1536 + (k_lo - 16) * 32), bytes);
            }
        }
        noc_async_write_barrier();
    }
}
