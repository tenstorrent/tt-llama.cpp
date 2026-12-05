// SPDX-License-Identifier: MIT

#include <cstdint>

// Slab reader of the moe_situ program (moe_situ.cpp): P is [1, k, 1, 2 half] as the sparse matmul writes it, slot q's
// tile row q (page q 2 half + column), only its row 0 valid. Unit u of this core's run [first, last) is tile column u:
// row 0 of each slot's gate tile (column u) and up tile (column half + u) goes to row q of one gate and one up tile. A
// face row is read as its 64-byte aligned window and copied into place; the circular buffers' pages start zeroed, so
// rows k..31 stay zero. Named compile args: half_tiles, tile_bytes, slots (k <= 32), esize (2 or 4). Compile args: P's
// accessor. Runtime args: its address, first, last.

namespace {

inline void zero_bytes(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t offset = 0; offset < bytes; offset += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, dst + offset, bytes - offset < MEM_ZEROS_SIZE ? bytes - offset : MEM_ZEROS_SIZE);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t half = get_named_compile_time_arg_val("half_tiles");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
    constexpr uint32_t esize = get_named_compile_time_arg_val("esize");
    constexpr uint32_t face_bytes = 256 * esize;
    constexpr uint32_t row_words = 16 * esize / 4;   // one face row, in 32-bit words
    constexpr auto p_args = TensorAccessorArgs<0>();
    const auto p = TensorAccessor(p_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t last = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_gate = 0, cb_up = 1, cb_windows = 2;
    if (first >= last) {
        return;
    }

    zero_bytes(get_write_ptr(cb_gate), 2 * tile_bytes);
    zero_bytes(get_write_ptr(cb_up), 2 * tile_bytes);
    const uint32_t windows = get_write_ptr(cb_windows);   // [slot][gate, up][face 0, 1] x 64 B
    noc_async_read_barrier();

    for (uint32_t u = first; u < last; ++u) {
        for (uint32_t q = 0; q < slots; ++q) {
            const uint32_t page = q * 2 * half + u;
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(p.get_noc_addr(page, f * face_bytes), windows + ((q * 2 + 0) * 2 + f) * 64, 64);
                noc_async_read(p.get_noc_addr(page + half, f * face_bytes), windows + ((q * 2 + 1) * 2 + f) * 64, 64);
            }
        }
        cb_reserve_back(cb_gate, 1);
        cb_reserve_back(cb_up, 1);
        noc_async_read_barrier();
        invalidate_l1_cache();   // the core's data cache may hold the previous column's windows
        const uint32_t dst[2] = {get_write_ptr(cb_gate), get_write_ptr(cb_up)};
        for (uint32_t q = 0; q < slots; ++q) {
            // row q: faces 0 / 1 for q < 16, faces 2 / 3 past
            const uint32_t row = (q / 16) * 2 * face_bytes + (q % 16) * 16 * esize;
            for (uint32_t h = 0; h < 2; ++h) {
                for (uint32_t f = 0; f < 2; ++f) {
                    volatile tt_l1_ptr uint32_t* from =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(windows + ((q * 2 + h) * 2 + f) * 64);
                    volatile tt_l1_ptr uint32_t* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst[h] + row + f * face_bytes);
                    for (uint32_t w = 0; w < row_words; ++w) {
                        to[w] = from[w];
                    }
                }
            }
        }
        cb_push_back(cb_gate, 1);
        cb_push_back(cb_up, 1);
    }
}
