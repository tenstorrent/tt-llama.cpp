// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the gdn_state_tiles program (gdn_prefill_io.cpp): output tiles [first, last) as FLOAT32 tiles in CB 0, in
// groups of `group` tiles. Named compile args: mode (0 fold_to_kv, 1 kv_to_rows, 2 rows_to_fold), kt, vt (the state's key
// and value tiles), wt (row width in tiles, rows_to_fold), group (output tiles a group). Compile args: the source accessor.
// Runtime args: source address, source page offset, first, last (whole groups).
//   fold_to_kv   group (bh, v) reads fold pages ((bh vt + v) kt + j), j < kt: the value rows of head bh in rows of 32;
//                output k of the group takes row r from fold row r kt + k of those pages
//   kv_to_rows   tile i = (bh vt + v, k) of the [BH V, K] rows is the [BH, K, V] state's tile (bh, k, v), whole
//   rows_to_fold group g reads the wt tiles of tile row g of the rows; output j of the group (fold tile g wt + j) takes row
//                r from row (32 j + r) / wt, column tile (32 j + r) % wt
// A group's source tiles land in CB 1 with whole-tile reads; the rows are gathered from there in L1.

namespace {
constexpr uint32_t tile_bytes = 4096;
constexpr uint32_t half_row_bytes = 64;

// Byte offset of row r's first 16 values in a 32 x 32 FLOAT32 tile (faces 0, 1 for rows 0-15; 2, 3 for 16-31).
inline uint32_t row_offset(uint32_t r) { return ((r >> 4) * 2 * 256 + (r & 15) * 16) * 4; }
}  // namespace

void kernel_main() {
    constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
    constexpr uint32_t kt = get_named_compile_time_arg_val("kt");
    constexpr uint32_t vt = get_named_compile_time_arg_val("vt");
    constexpr uint32_t wt = get_named_compile_time_arg_val("wt");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr auto src_args = TensorAccessorArgs<0>();
    const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t src_page = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t last = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_in = 0, cb_stage = 1;

    if constexpr (mode == 1) {
        for (uint32_t i = first; i < last; ++i) {
            cb_reserve_back(cb_in, 1);
            const uint32_t row = i / kt, k = i % kt, bh = row / vt, v = row % vt;
            noc_async_read(src.get_noc_addr(src_page + (bh * kt + k) * vt + v, 0), get_write_ptr(cb_in), tile_bytes);
            noc_async_read_barrier();
            cb_push_back(cb_in, 1);
        }
        return;
    }
    const uint32_t stage = get_write_ptr(cb_stage);
    for (uint32_t g = first / group; g < last / group; ++g) {
        // the group's source tiles, whole: fold_to_kv's kt fold pages, rows_to_fold's tile row of wt tiles
        for (uint32_t j = 0; j < group; ++j) {
            noc_async_read(src.get_noc_addr(src_page + g * group + j, 0), stage + j * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t o = 0; o < group; ++o) {
            cb_reserve_back(cb_in, 1);
            const uint32_t l1 = get_write_ptr(cb_in);
            for (uint32_t r = 0; r < 32; ++r) {
                // the row's position in the group's source rows, then its source tile and row there
                const uint32_t q = mode == 0 ? r * kt + o : (o * 32 + r) % wt * 32 + (o * 32 + r) / wt;
                const uint32_t from = stage + (q / 32) * tile_bytes + row_offset(q % 32), to = l1 + row_offset(r);
                noc_async_read(get_noc_addr(from), to, half_row_bytes);
                noc_async_read(get_noc_addr(from + 1024), to + 1024, half_row_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb_in, 1);
        }
    }
}
