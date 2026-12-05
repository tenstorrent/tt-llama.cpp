// SPDX-License-Identifier: MIT

#include <cstdint>
// Moves rows between the token-major and the per-head tile layouts of an activation with fewer tokens than a tile's
// rows. Split: [1, 1, S, W] -> [1, S, H, Dv], destination row h of token t's head block is the Dv columns at
// tile col0 + h * head_tiles of source row t. Join: [1, S, H, D] -> [1, 1, S, H * D], destination row t is the heads
// of token t laid end to end. Each destination tile is assembled in L1 from 64-byte reads of its rows' face halves and
// written whole; rows past the result's logical rows are zero.
//
// Compile args: 0 mode (0 split, 1 join), 1 element bytes (2 or 4), then the source TensorAccessorArgs, the destination's.
// Runtime args:
//   0 src_addr, 1 dst_addr, 2 page_bytes
//   3 S (tokens), 4 H (heads), 5 src_row_tiles (split: source tiles a tile row; join: D / 32)
//   6 head_tiles (split: source tiles between heads), 7 col0 (split: first source tile column), 8 out_tiles (split: Dv / 32)
//   9 first, 10 last: the destination pages of this core

constexpr uint32_t TILE = 32;
constexpr uint32_t FACE = 16;
constexpr uint32_t GRANULE = 64;

void kernel_main() {
    const uint32_t src_addr   = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr   = get_arg_val<uint32_t>(1);
    const uint32_t page_bytes = get_arg_val<uint32_t>(2);
    const uint32_t S          = get_arg_val<uint32_t>(3);
    const uint32_t H          = get_arg_val<uint32_t>(4);
    const uint32_t row_tiles  = get_arg_val<uint32_t>(5);
    const uint32_t head_tiles = get_arg_val<uint32_t>(6);
    const uint32_t col0       = get_arg_val<uint32_t>(7);
    const uint32_t out_tiles  = get_arg_val<uint32_t>(8);
    const uint32_t first      = get_arg_val<uint32_t>(9);
    const uint32_t last       = get_arg_val<uint32_t>(10);

    constexpr uint32_t mode = get_compile_time_arg_val(0);
    constexpr uint32_t elem = get_compile_time_arg_val(1);
    constexpr auto src_args = TensorAccessorArgs<2>();
    constexpr uint32_t SRC_NA = TensorAccessorArgs<2>::num_compile_time_args();
    constexpr auto dst_args = TensorAccessorArgs<2 + SRC_NA>();
    const auto src_acc = TensorAccessor(src_args, src_addr, page_bytes);
    const auto dst_acc = TensorAccessor(dst_args, dst_addr, page_bytes);

    constexpr uint32_t row_bytes  = FACE * elem;
    constexpr uint32_t face_bytes = FACE * FACE * elem;
    const uint32_t head_blocks = (H + TILE - 1) / TILE;

    const uint32_t tile_l1 = get_write_ptr(0);
    // one granule per half-row of the tile, 64-byte aligned
    const uint32_t granules = (get_write_ptr(1) + GRANULE - 1) / GRANULE * GRANULE;

    for (uint32_t page = first; page < last; page++) {
        uint32_t src_page[TILE];
        uint32_t src_row[TILE];
        uint32_t rows = 0;
        if constexpr (mode == 0) {
            const uint32_t j = page % out_tiles;
            const uint32_t hb = (page / out_tiles) % head_blocks;
            const uint32_t t = page / (out_tiles * head_blocks);
            for (uint32_t r = 0; r < TILE && hb * TILE + r < H; r++) {
                src_page[r] = (t / TILE) * row_tiles + (hb * TILE + r) * head_tiles + col0 + j;
                src_row[r] = t % TILE;
                rows = r + 1;
            }
        } else {
            const uint32_t width_tiles = H * row_tiles;
            const uint32_t c = page % width_tiles;
            const uint32_t tb = page / width_tiles;
            const uint32_t h = c / row_tiles;
            const uint32_t j = c % row_tiles;
            for (uint32_t r = 0; r < TILE && tb * TILE + r < S; r++) {
                src_page[r] = ((tb * TILE + r) * head_blocks + h / TILE) * row_tiles + j;
                src_row[r] = h % TILE;
                rows = r + 1;
            }
        }

        for (uint32_t r = 0; r < rows; r++) {
            const uint32_t q = src_row[r];
            for (uint32_t k = 0; k < 2; k++) {
                const uint32_t off = ((q / FACE) * 2 + k) * face_bytes + (q % FACE) * row_bytes;
                noc_async_read(src_acc.get_noc_addr(src_page[r], off & ~(GRANULE - 1)),
                               granules + (r * 2 + k) * GRANULE, GRANULE);
            }
        }

        volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1);
        for (uint32_t w = 0; w < page_bytes / 4; w++) {
            tile[w] = 0;
        }
        noc_async_read_barrier();

        for (uint32_t r = 0; r < rows; r++) {
            const uint32_t q = src_row[r];
            for (uint32_t k = 0; k < 2; k++) {
                const uint32_t src_off = ((q / FACE) * 2 + k) * face_bytes + (q % FACE) * row_bytes;
                const uint32_t dst_off = ((r / FACE) * 2 + k) * face_bytes + (r % FACE) * row_bytes;
                volatile tt_l1_ptr uint32_t* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    granules + (r * 2 + k) * GRANULE + (src_off & (GRANULE - 1)));
                volatile tt_l1_ptr uint32_t* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1 + dst_off);
                for (uint32_t w = 0; w < row_bytes / 4; w++) {
                    to[w] = from[w];
                }
            }
        }

        noc_async_write(tile_l1, dst_acc.get_noc_addr(page, 0), page_bytes);
        noc_async_write_barrier();
    }
}
