// SPDX-License-Identifier: MIT

#include <cstdint>
// The gather-tilize reader (expert_groups.hpp tilize_expert_rows): for each item of this core (one tile row's block of
// `block_tiles` tiles), the 32 rows of that tile row gathered into the input buffer in row-major order, the layout the
// tilize LLK reads. Output row r (of the tile rows this program writes, row 0 the global row `first`) takes:
//   gather (mode 0): source row p / divisor of the pair p whose row is first + r (the pair rows, one UINT32 page of
//                    `pairs` entries), or zeros where no pair names it;
//   identity (mode 1): source row first + r where it is below `valid`, else zeros.
// A core first builds the inverse of the rows its items touch in L1 (from the pair rows, read in chunks). With map 1, a
// gather's pair rows are the plan's map instead (the pair of global row r at entry r, 0xFFFFFFFF for none): the core reads
// its rows' entries once; and a zero row, in either mode, is reads of the core's zeros region (MEM_ZEROS_BASE).
//
// Named compile args: mode, divisor, block_tiles, width_tiles, row_unit (bytes of 32 elements: one tile's row), map.
// Compile args: the TensorAccessorArgs of the source rows (ROW_MAJOR, a page a row) and of the pair rows.
// Runtime args: 0 source address, 1 pair rows address, 2 item_begin, 3 item_end, 4 first, 5 pairs (gather) or valid
//               (identity), 6 the source's aligned page bytes, 7 the pair rows' aligned page bytes.
// Circular buffers: 0 the gathered rows (pushed block_tiles pages a block), 2 the inverse (scratch), 3 a chunk of the pair
// rows (scratch; not with map).

namespace {

constexpr uint32_t MODE = get_named_compile_time_arg_val("mode");
constexpr uint32_t DIVISOR = get_named_compile_time_arg_val("divisor");
constexpr uint32_t BLOCK_TILES = get_named_compile_time_arg_val("block_tiles");
constexpr uint32_t WIDTH_TILES = get_named_compile_time_arg_val("width_tiles");
constexpr uint32_t ROW_UNIT = get_named_compile_time_arg_val("row_unit");
constexpr uint32_t MAP = get_named_compile_time_arg_val("map");
constexpr uint32_t BLOCKS_A_ROW = WIDTH_TILES / BLOCK_TILES;
constexpr uint32_t SEGMENT = BLOCK_TILES * ROW_UNIT;   // one gathered row of a block, bytes
constexpr uint32_t SIDE = 32;
constexpr uint32_t NONE = 0xFFFFFFFFu;
constexpr uint32_t CHUNK = 1024;

inline uint32_t align64(uint32_t address) { return (address + 63) & ~63u; }

// SEGMENT bytes of zeros at `dst`: stores (map 0) or reads of the core's zeros region (map 1).
inline void zero_segment(uint32_t dst) {
    if constexpr (MAP) {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t offset = 0; offset < SEGMENT; offset += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, dst + offset, SEGMENT - offset < MEM_ZEROS_SIZE ? SEGMENT - offset : MEM_ZEROS_SIZE);
        }
    } else {
        volatile tt_l1_ptr uint32_t * zero = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(dst);
        for (uint32_t w = 0; w < SEGMENT / 4; w++) {
            zero[w] = 0;
        }
    }
}

} // namespace

void kernel_main() {
    const uint32_t src_address = get_arg_val<uint32_t>(0);
    const uint32_t pairs_address = get_arg_val<uint32_t>(1);
    const uint32_t item_begin = get_arg_val<uint32_t>(2);
    const uint32_t item_end = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);
    [[maybe_unused]] const uint32_t bound = get_arg_val<uint32_t>(5);
    const uint32_t src_page_bytes = get_arg_val<uint32_t>(6);
    const uint32_t pairs_page_bytes = get_arg_val<uint32_t>(7);
    if (item_begin >= item_end) {
        return;
    }

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto pairs_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_address, src_page_bytes);
    const auto pairs = TensorAccessor(pairs_args, pairs_address, pairs_page_bytes);

    // the tile rows the items touch, and the inverse of their rows
    const uint32_t row_begin = item_begin / BLOCKS_A_ROW;
    const uint32_t row_end = (item_end - 1) / BLOCKS_A_ROW + 1;
    const uint32_t lo = row_begin * SIDE, hi = row_end * SIDE;
    const uint32_t inverse_l1 = align64(get_write_ptr(2));
    uint32_t * inverse = reinterpret_cast<uint32_t *>(inverse_l1);
    if constexpr (MODE == 0 && MAP) {
        // the map's entries of rows [first + lo, first + hi): first and lo are tile rows, so the read is 128 B aligned
        noc_async_read(pairs.get_noc_addr(0, (first + lo) * 4), inverse_l1, (hi - lo) * 4);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t * entries = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(inverse_l1);
        for (uint32_t r = 0; r < hi - lo; r++) {
            const uint32_t pair = entries[r];
            inverse[r] = pair == NONE ? NONE : pair / DIVISOR;
        }
    } else if constexpr (MODE == 0) {
        for (uint32_t r = 0; r < hi - lo; r++) {
            inverse[r] = NONE;
        }
        const uint32_t chunk_l1 = align64(get_write_ptr(3));
        const volatile tt_l1_ptr uint32_t * chunk = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(chunk_l1);
        for (uint32_t base = 0; base < bound; base += CHUNK / 4) {
            const uint32_t offset = base * 4;
            const uint32_t bytes = pairs_page_bytes - offset < CHUNK ? pairs_page_bytes - offset : CHUNK;
            noc_async_read(pairs.get_noc_addr(0, offset), chunk_l1, bytes);
            noc_async_read_barrier();
            const uint32_t count = bound - base < CHUNK / 4 ? bound - base : CHUNK / 4;
            for (uint32_t j = 0; j < count; j++) {
                const uint32_t row = chunk[j] - first;   // a row below first wraps past hi
                if (row >= lo && row < hi) {
                    inverse[row - lo] = (base + j) / DIVISOR;
                }
            }
        }
    } else {
        for (uint32_t r = 0; r < hi - lo; r++) {
            const uint32_t row = first + lo + r;
            inverse[r] = row < bound ? row : NONE;
        }
    }

    for (uint32_t item = item_begin; item < item_end; item++) {
        const uint32_t tile_row = item / BLOCKS_A_ROW;
        const uint32_t column = (item % BLOCKS_A_ROW) * SEGMENT;
        cb_reserve_back(0, BLOCK_TILES);
        const uint32_t l1 = get_write_ptr(0);
        for (uint32_t i = 0; i < SIDE; i++) {
            const uint32_t from = inverse[tile_row * SIDE - lo + i];
            const uint32_t dst = l1 + i * SEGMENT;
            if (from != NONE) {
                noc_async_read(src.get_noc_addr(from, column), dst, SEGMENT);
            } else {
                zero_segment(dst);
            }
        }
        noc_async_read_barrier();
        cb_push_back(0, BLOCK_TILES);
    }
}
