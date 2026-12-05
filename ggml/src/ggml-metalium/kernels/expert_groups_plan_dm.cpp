// SPDX-License-Identifier: MIT

#include <cstdint>
// The expert-groups plan (expert_groups.hpp): every core counts the experts of all T k pairs of the ids ([1, 1, T, k]
// UINT16 TILE, an id at or past E read as E - 1), so each knows every expert's first group (the groups of the experts
// below it first, h ceil(count / 32 h) each at height h), then writes the rows of its pairs [pair_begin, pair_end):
// expert e's pairs in pair order (p = t k + q) take rows 32 first_e, 32 first_e + 1, ... One core also writes the expert
// of every A batch of h groups, a batch past the ids' groups the last expert with a pair, as one stick of per_call / h
// UINT16 ids a call. With the map (named arg
// map 1), the count pass also keeps each pair's expert and rank among its expert's pairs, one pass over those in L1 gives
// every pair its row (no second read of the ids), and each core writes the map's rows [row_begin, row_end): row r's pair,
// or 0xFFFFFFFF where no pair takes it.
//
// Named compile args: map. Compile args: 0 k, 1 E, 2 id tiles a tile row, then the TensorAccessorArgs of the ids, the pair
//               rows (one UINT32 ROW_MAJOR page), the expert sticks (one UINT16 ROW_MAJOR page a call) and the map (one UINT32
//               ROW_MAJOR page; without the map the pair rows' again, never read).
// Runtime args: 0 ids address, 1 pair rows address, 2 expert sticks address, 3 pair_begin (a multiple of 16), 4 pair_end,
//               5 1 on the core that writes the sticks, 6 the pair rows' aligned page bytes, 7 a stick's aligned page bytes,
//               8 T, 9 calls, 10 per_call (a multiple of h), 11 map address, 12 row_begin (a multiple of 16), 13 row_end,
//               14 the map's aligned page bytes, 15 h (groups an A batch).
// Circular buffers (scratch, never pushed): 0 one tile row of ids, 1 the counts and the next rows (E each), 2 this core's
// pair rows, 3 the sticks (one 64 B aligned slot a call); with the map 4 every pair's expert << 16 | rank, 5 this core's
// rows of the map.

namespace {

constexpr uint32_t K = get_compile_time_arg_val(0);
constexpr uint32_t E = get_compile_time_arg_val(1);
constexpr uint32_t ROW_TILES = get_compile_time_arg_val(2);
constexpr uint32_t MAP = get_named_compile_time_arg_val("map");
constexpr uint32_t IDS_TILE_BYTES = 2048;
[[maybe_unused]] constexpr uint32_t NONE = 0xFFFFFFFFu;

inline uint32_t align64(uint32_t address) { return (address + 63) & ~63u; }

// The element offset of (row, col) in a 32x32 tile of four 16x16 faces.
inline uint32_t tile_offset(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

// visit(p, e) for the pairs p in [begin, end) in order, e the pair's expert.
template <typename Ids, typename Visit>
void for_each_pair(const Ids & ids, uint32_t tiles, uint32_t begin, uint32_t end, Visit visit) {
    uint32_t loaded = 0xFFFFFFFFu;
    for (uint32_t t = begin / K; t < (end + K - 1) / K; t++) {
        const uint32_t tile_row = t >> 5;
        if (tile_row != loaded) {
            for (uint32_t c = 0; c < ROW_TILES; c++) {
                noc_async_read(ids.get_noc_addr(tile_row * ROW_TILES + c), tiles + c * IDS_TILE_BYTES, IDS_TILE_BYTES);
            }
            noc_async_read_barrier();
            loaded = tile_row;
        }
        for (uint32_t q = 0; q < K; q++) {
            const uint32_t p = t * K + q;
            if (p < begin || p >= end) {
                continue;
            }
            const volatile tt_l1_ptr uint16_t * tile =
                reinterpret_cast<volatile tt_l1_ptr uint16_t *>(tiles + (q >> 5) * IDS_TILE_BYTES);
            const uint32_t id = tile[tile_offset(t & 31, q & 31)];
            visit(p, id < E ? id : E - 1);
        }
    }
}

} // namespace

void kernel_main() {
    const uint32_t ids_address = get_arg_val<uint32_t>(0);
    const uint32_t rows_address = get_arg_val<uint32_t>(1);
    const uint32_t sticks_address = get_arg_val<uint32_t>(2);
    const uint32_t pair_begin = get_arg_val<uint32_t>(3);
    const uint32_t pair_end = get_arg_val<uint32_t>(4);
    const bool writes_sticks = get_arg_val<uint32_t>(5) == 1;
    const uint32_t rows_page_bytes = get_arg_val<uint32_t>(6);
    const uint32_t stick_page_bytes = get_arg_val<uint32_t>(7);
    const uint32_t tokens = get_arg_val<uint32_t>(8);
    const uint32_t calls = get_arg_val<uint32_t>(9);
    const uint32_t per_call = get_arg_val<uint32_t>(10);
    [[maybe_unused]] const uint32_t map_address = get_arg_val<uint32_t>(11);
    [[maybe_unused]] const uint32_t row_begin = get_arg_val<uint32_t>(12);
    [[maybe_unused]] const uint32_t row_end = get_arg_val<uint32_t>(13);
    [[maybe_unused]] const uint32_t map_page_bytes = get_arg_val<uint32_t>(14);
    const uint32_t height = get_arg_val<uint32_t>(15);
    const uint32_t groups_planned = calls * per_call;
    const uint32_t batches_per_call = per_call / height;
    const uint32_t stick_bytes = align64(batches_per_call * 2);

    constexpr auto ids_args = TensorAccessorArgs<3>();
    constexpr auto rows_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto sticks_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    const auto ids = TensorAccessor(ids_args, ids_address, IDS_TILE_BYTES);
    const auto rows_out = TensorAccessor(rows_args, rows_address, rows_page_bytes);
    const auto sticks_out = TensorAccessor(sticks_args, sticks_address, stick_page_bytes);

    const uint32_t tiles = align64(get_write_ptr(0));
    uint32_t * count = reinterpret_cast<uint32_t *>(align64(get_write_ptr(1)));
    uint32_t * next = count + E;
    const uint32_t rows_l1 = align64(get_write_ptr(2));
    uint32_t * rows = reinterpret_cast<uint32_t *>(rows_l1);
    const uint32_t sticks = align64(get_write_ptr(3));

    for (uint32_t e = 0; e < E; e++) {
        count[e] = 0;
        next[e] = 0;
    }
    if constexpr (MAP) {
        // ranks[p]: pair p's expert and its rank among that expert's pairs; next[e] then just expert e's first row
        uint32_t * ranks = reinterpret_cast<uint32_t *>(align64(get_write_ptr(4)));
        for_each_pair(ids, tiles, 0, tokens * K, [&](uint32_t p, uint32_t e) { ranks[p] = (e << 16) | count[e]++; });
    } else {
        // next[e]: expert e's pairs before this core's
        for_each_pair(ids, tiles, 0, tokens * K, [&](uint32_t p, uint32_t e) {
            count[e]++;
            if (p < pair_begin) {
                next[e]++;
            }
        });
    }
    uint32_t groups = 0, last = 0;
    for (uint32_t e = 0; e < E; e++) {
        next[e] += groups * 32;
        const uint32_t own = (count[e] + 32 * height - 1) / (32 * height) * height;
        if (writes_sticks) {
            for (uint32_t g = groups; g < groups + own && g < groups_planned; g += height) {
                const uint32_t b = g / height;
                reinterpret_cast<uint16_t *>(sticks + (b / batches_per_call) * stick_bytes)[b % batches_per_call] = static_cast<uint16_t>(e);
            }
        }
        groups += own;
        last = count[e] > 0 ? e : last;
    }
    if (writes_sticks) {
        for (uint32_t g = groups < groups_planned ? groups : groups_planned; g < groups_planned; g += height) {
            const uint32_t b = g / height;
            reinterpret_cast<uint16_t *>(sticks + (b / batches_per_call) * stick_bytes)[b % batches_per_call] = static_cast<uint16_t>(last);
        }
    }
    if constexpr (MAP) {
        const uint32_t * ranks = reinterpret_cast<const uint32_t *>(align64(get_write_ptr(4)));
        uint32_t * slice = reinterpret_cast<uint32_t *>(align64(get_write_ptr(5)));
        for (uint32_t r = row_begin; r < row_end; r++) {
            slice[r - row_begin] = NONE;
        }
        for (uint32_t p = 0; p < tokens * K; p++) {
            const uint32_t row = next[ranks[p] >> 16] + (ranks[p] & 0xFFFFu);
            if (p >= pair_begin && p < pair_end) {
                rows[p - pair_begin] = row;
            }
            if (row >= row_begin && row < row_end) {
                slice[row - row_begin] = p;
            }
        }
    } else {
        for_each_pair(ids, tiles, pair_begin, pair_end, [&](uint32_t p, uint32_t e) { rows[p - pair_begin] = next[e]++; });
    }

    if (pair_begin < pair_end) {
        // the last core's chunk ends inside the page's alignment padding
        const uint32_t offset = pair_begin * 4;
        const uint32_t bytes = align64((pair_end - pair_begin) * 4);
        noc_async_write(rows_l1, rows_out.get_noc_addr(0, offset), bytes < rows_page_bytes - offset ? bytes : rows_page_bytes - offset);
    }
    if (writes_sticks) {
        for (uint32_t c = 0; c < calls; c++) {
            noc_async_write(sticks + c * stick_bytes, sticks_out.get_noc_addr(c), stick_page_bytes);
        }
    }
    if constexpr (MAP) {
        if (row_begin < row_end) {
            constexpr auto map_args = TensorAccessorArgs<sticks_args.next_compile_time_args_offset()>();
            const auto map_out = TensorAccessor(map_args, map_address, map_page_bytes);
            noc_async_write(align64(get_write_ptr(5)), map_out.get_noc_addr(0, row_begin * 4), (row_end - row_begin) * 4);
        }
    }
    noc_async_write_barrier();
}
