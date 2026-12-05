// SPDX-License-Identifier: MIT

#include <cstdint>

// Slab writer of the moe_situ program (moe_situ.cpp): the output is [1, k, 1, half] in slab form, slot q's tile at page
// q half + column. Unit u of this core's run [first, last) is tile column u: row q of the computed tile becomes row 0 of
// slot q's tile, the rest of which is zero (a scratch tile zeroed once; only its row 0 is rewritten). Named compile args:
// half_tiles, tile_bytes, slots (k <= 32), esize (2 or 4). Compile args: the output accessor. Runtime args: its address,
// first, last.

void kernel_main() {
    constexpr uint32_t half = get_named_compile_time_arg_val("half_tiles");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
    constexpr uint32_t esize = get_named_compile_time_arg_val("esize");
    constexpr uint32_t face_bytes = 256 * esize;
    constexpr uint32_t row_words = 16 * esize / 4;
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t last = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16, cb_tile = 3;
    if (first >= last) {
        return;
    }

    const uint32_t tile = get_write_ptr(cb_tile);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t offset = 0; offset < tile_bytes; offset += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, tile + offset, tile_bytes - offset < MEM_ZEROS_SIZE ? tile_bytes - offset : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    for (uint32_t u = first; u < last; ++u) {
        cb_wait_front(cb_out, 1);
        const uint32_t computed = get_read_ptr(cb_out);
        invalidate_l1_cache();   // the packer wrote the page; the core's data cache may hold an earlier one
        for (uint32_t q = 0; q < slots; ++q) {
            const uint32_t row = (q / 16) * 2 * face_bytes + (q % 16) * 16 * esize;
            noc_async_writes_flushed();   // the previous slot's tile has left the scratch
            for (uint32_t f = 0; f < 2; ++f) {
                volatile tt_l1_ptr uint32_t* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(computed + row + f * face_bytes);
                volatile tt_l1_ptr uint32_t* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + f * face_bytes);
                for (uint32_t w = 0; w < row_words; ++w) {
                    to[w] = from[w];
                }
            }
            noc_async_write_page(q * half + u, out, tile);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
