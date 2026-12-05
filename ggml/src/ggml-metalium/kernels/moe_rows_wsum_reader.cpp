// SPDX-License-Identifier: MIT

#include <cstdint>
// The weighted rows sum reader (moe_rows_wsum.hpp): for each unit of this core (token tile row b, column block c of
// block_tiles tiles), in order:
//   - where b starts: the k diagonal coefficient tiles of b (circular buffer 2, FLOAT32): tile q holds c[32 b + i, q] at
//     (i, i), zero for a token past T and off the diagonal (the buffer is exactly k tiles, so its pages come back at the
//     same addresses: zeroed once, then only the diagonals written);
//   - per slot q the 32 token rows of the block, row-major (circular buffer 0, block_tiles pages): row i the columns
//     [32 block_tiles c, 32 block_tiles (c + 1)) of rows page q T + 32 b + i, zeros past T;
//   - with a term, its block_tiles tiles of the unit (circular buffer 4), one at a time.
// With batch, a unit's coefficient, row and term reads go out together under one barrier (circular buffer 0 then holds
// all k slots' blocks of two units, circular buffer 4 the term tiles of two units).
// With routed, the rows are the expert rows program's row buffer (one row per routed (token, slot), in (expert, token)
// order) and the routing table names each row's token and slot: the reader first loads the table's row tokens and row
// slots, and per token tile row builds the row of each (token, slot) (0xFFFF: none, read as zeros).
// Named compile args: k, block_tiles, width_tiles, term, batch, routed. Compile args: the TensorAccessorArgs of the rows (ROW_MAJOR, a
// page a row), the coefficients (TILE FLOAT32) and the term (the coefficients' without one).
// Runtime args: 0 rows, 1 coefficients, 2 term (addresses), 3 unit_begin, 4 unit_end, 5 T.

namespace {

constexpr uint32_t K = get_named_compile_time_arg_val("k");
constexpr uint32_t BLOCK_TILES = get_named_compile_time_arg_val("block_tiles");
constexpr uint32_t WIDTH_TILES = get_named_compile_time_arg_val("width_tiles");
constexpr uint32_t TERM = get_named_compile_time_arg_val("term");
constexpr uint32_t BATCH = get_named_compile_time_arg_val("batch");
constexpr uint32_t ROUTED = get_named_compile_time_arg_val("routed");
constexpr uint32_t cb_routed = 5;
constexpr uint16_t NO_ROW = 0xFFFF;
constexpr uint32_t BLOCKS_A_ROW = WIDTH_TILES / BLOCK_TILES;
constexpr uint32_t SIDE = 32;
constexpr uint32_t SEGMENT = BLOCK_TILES * SIDE * 2;   // one token row of a block, BFLOAT16 bytes
constexpr uint32_t COEF_TILE = 4096;
constexpr uint32_t cb_rows = 0;
constexpr uint32_t cb_diag = 2;
constexpr uint32_t cb_coef = 3;
constexpr uint32_t cb_term = 4;

// `bytes` of zeros at `dst`, read from the core's zeros region.
inline void zero_bytes(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t offset = 0; offset < bytes; offset += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, dst + offset, bytes - offset < MEM_ZEROS_SIZE ? bytes - offset : MEM_ZEROS_SIZE);
    }
}

// The index of element (r, c) of a 32 x 32 tile in its four 16 x 16 faces.
inline uint32_t tile_index(uint32_t r, uint32_t c) {
    return ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + (c % 16);
}

// The coefficients of token rows [0, valid) of token tile row b into the L1 copy of its coefficient tile, at their tile
// offsets: per row one 64 B read of its face row (slots 0..15) and one for slots 16..31, not the whole 4 KiB tile (every
// core reads the same tile: whole-tile reads from 64 cores queue on one DRAM bank).
template <typename Accessor>
inline void read_coef_rows(const Accessor & coef, uint32_t tile, uint32_t coef_l1, uint32_t valid) {
    for (uint32_t i = 0; i < valid; i++) {
        for (uint32_t c = 0; c < K; c += 16) {
            const uint32_t offset = tile_index(i, c) * 4;
            noc_async_read(coef.get_noc_addr(tile, offset), coef_l1 + offset, 64);
        }
    }
}

// The rows of one token tile row's (token, slot) pairs: from the routing table's row tokens and row slots (routed), or the
// k-major rows [k, T, H] (row q T + t).
struct RowIndex {
    uint32_t tokens = 0, routed_rows = 0;
    const volatile tt_l1_ptr uint16_t * row_tokens = nullptr;
    const volatile tt_l1_ptr uint16_t * row_slots = nullptr;
    volatile tt_l1_ptr uint16_t * rows_of = nullptr;  // [SIDE][K]
    uint32_t built = 0xFFFFFFFFu;

    void build(uint32_t b, uint32_t valid) {
        if (b == built) {
            return;
        }
        for (uint32_t i = 0; i < valid * K; i++) {
            rows_of[i] = NO_ROW;
        }
        const uint32_t first_token = b * SIDE;
        for (uint32_t r = 0; r < routed_rows; r++) {
            const uint32_t t = static_cast<uint32_t>(row_tokens[r]) - first_token;
            if (t < SIDE) {
                rows_of[t * K + row_slots[r]] = static_cast<uint16_t>(r);
            }
        }
        built = b;
    }

    // the row of token 32 b + i, slot q (NO_ROW: none)
    uint32_t row(uint32_t q, uint32_t b, uint32_t i) const {
        if constexpr (ROUTED) {
            return rows_of[i * K + q];
        } else {
            return q * tokens + b * SIDE + i;
        }
    }
};

} // namespace

void kernel_main() {
    const uint32_t rows_address = get_arg_val<uint32_t>(0);
    const uint32_t coef_address = get_arg_val<uint32_t>(1);
    const uint32_t term_address = get_arg_val<uint32_t>(2);
    const uint32_t unit_begin = get_arg_val<uint32_t>(3);
    const uint32_t unit_end = get_arg_val<uint32_t>(4);
    const uint32_t tokens = get_arg_val<uint32_t>(5);
    // routed: the routing table, its row tokens' and row slots' byte offsets, the routed rows
    const uint32_t table_address = get_arg_val<uint32_t>(6);
    const uint32_t table_tokens = get_arg_val<uint32_t>(7);
    const uint32_t table_slots = get_arg_val<uint32_t>(8);
    const uint32_t routed_rows = get_arg_val<uint32_t>(9);
    if (unit_begin >= unit_end) {
        return;
    }
    constexpr auto rows_args = TensorAccessorArgs<0>();
    constexpr auto coef_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    constexpr auto term_args = TensorAccessorArgs<coef_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<term_args.next_compile_time_args_offset()>();
    const auto rows = TensorAccessor(rows_args, rows_address);
    const auto coef = TensorAccessor(coef_args, coef_address, COEF_TILE);
    const auto term = TensorAccessor(term_args, term_address, get_tile_size(TERM ? cb_term : cb_coef));
    RowIndex index;
    index.tokens = tokens;
    if constexpr (ROUTED) {
        // [row tokens][row slots][rows of a token tile row], each part at a 64 B boundary
        const uint32_t part = ((routed_rows * 2 + 63) & ~63u) + 64;
        const uint32_t base = (get_write_ptr(cb_routed) + 63) & ~63u;
        const auto table = TensorAccessor(table_args, table_address);
        const uint32_t tokens_lo = table_tokens & ~63u, slots_lo = table_slots & ~63u;
        noc_async_read(table.get_noc_addr(0, tokens_lo), base, part);
        noc_async_read(table.get_noc_addr(0, slots_lo), base + part, part);
        if constexpr (!BATCH) {
            noc_async_read_barrier();
        }
        index.routed_rows = routed_rows;
        index.row_tokens = reinterpret_cast<const volatile tt_l1_ptr uint16_t *>(base + (table_tokens - tokens_lo));
        index.row_slots = reinterpret_cast<const volatile tt_l1_ptr uint16_t *>(base + part + (table_slots - slots_lo));
        index.rows_of = reinterpret_cast<volatile tt_l1_ptr uint16_t *>(base + 2 * part);
    }
    const uint32_t coef_l1 = (get_write_ptr(cb_coef) + 63) & ~63u;
    const uint32_t k_tiles = (K + SIDE - 1) / SIDE;

    if constexpr (BATCH) {
        // per unit every read in flight under one barrier: the k slots' rows (circular buffer 0 holds two units), the term
        // tiles (circular buffer 4 holds two units') and, where the token tile row changes, the coefficient tile; the
        // rows and term go out before the diagonal tiles are reserved, so they overlap the compute's previous unit
        bool zeroed = false;
        uint32_t current = 0xFFFFFFFFu;
        for (uint32_t unit = unit_begin; unit < unit_end; unit++) {
            const uint32_t b = unit / BLOCKS_A_ROW;
            const uint32_t column = (unit % BLOCKS_A_ROW) * SEGMENT;
            const uint32_t valid = tokens - b * SIDE < SIDE ? tokens - b * SIDE : SIDE;
            // first wave: the term tiles and, at a new token tile row, its coefficients (and the routing table, still in
            // flight from the setup); second wave: the rows, which need the table's index
            if constexpr (TERM) {
                const uint32_t first_tile = b * WIDTH_TILES + (unit % BLOCKS_A_ROW) * BLOCK_TILES;
                const uint32_t term_tile = get_tile_size(cb_term);
                cb_reserve_back(cb_term, BLOCK_TILES);
                const uint32_t term_l1 = get_write_ptr(cb_term);
                for (uint32_t j = 0; j < BLOCK_TILES; j++) {
                    noc_async_read(term.get_noc_addr(first_tile + j), term_l1 + j * term_tile, term_tile);
                }
            }
            const bool new_row = b != current;
            uint32_t diag_l1 = 0;
            bool fresh = false;
            if (new_row) {
                cb_reserve_back(cb_diag, K);
                diag_l1 = get_write_ptr(cb_diag);
                read_coef_rows(coef, b * k_tiles, coef_l1, valid);
                fresh = !zeroed;
                if (!zeroed) {
                    zero_bytes(diag_l1, K * COEF_TILE);
                    zeroed = true;
                }
            }
            if constexpr (ROUTED) {
                noc_async_read_barrier();
                index.build(b, valid);
            }
            cb_reserve_back(cb_rows, K * BLOCK_TILES);
            const uint32_t l1 = get_write_ptr(cb_rows);
            for (uint32_t q = 0; q < K; q++) {
                const uint32_t slot = l1 + q * SIDE * SEGMENT;
                for (uint32_t i = 0; i < valid; i++) {
                    const uint32_t row = index.row(q, b, i);
                    if (ROUTED && row == NO_ROW) {
                        zero_bytes(slot + i * SEGMENT, SEGMENT);
                    } else {
                        noc_async_read(rows.get_noc_addr(row, column), slot + i * SEGMENT, SEGMENT);
                    }
                }
                if (valid < SIDE) {
                    zero_bytes(slot + valid * SEGMENT, (SIDE - valid) * SEGMENT);
                }
            }
            noc_async_read_barrier();
            if (new_row) {
                const volatile tt_l1_ptr uint32_t * c = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(coef_l1);
                for (uint32_t q = 0; q < K; q++) {
                    volatile tt_l1_ptr uint32_t * d = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(diag_l1 + q * COEF_TILE);
                    // freshly zeroed tiles: only the valid rows' diagonal; reused ones: every row (a previous row's values)
                    for (uint32_t i = 0, upto = fresh ? valid : SIDE; i < upto; i++) {
                        d[tile_index(i, i)] = i < valid ? c[tile_index(i, q)] : 0u;
                    }
                }
                cb_push_back(cb_diag, K);
                current = b;
            }
            cb_push_back(cb_rows, K * BLOCK_TILES);
            if constexpr (TERM) {
                cb_push_back(cb_term, BLOCK_TILES);
            }
        }
        return;
    }
    bool zeroed = false;
    uint32_t current = 0xFFFFFFFFu;
    for (uint32_t unit = unit_begin; unit < unit_end; unit++) {
        const uint32_t b = unit / BLOCKS_A_ROW;
        const uint32_t column = (unit % BLOCKS_A_ROW) * SEGMENT;
        const uint32_t valid = tokens - b * SIDE < SIDE ? tokens - b * SIDE : SIDE;
        if constexpr (ROUTED) {
            index.build(b, valid);
        }
        if (b != current) {
            read_coef_rows(coef, b * k_tiles, coef_l1, valid);
            cb_reserve_back(cb_diag, K);
            const uint32_t diag_l1 = get_write_ptr(cb_diag);
            if (!zeroed) {
                zero_bytes(diag_l1, K * COEF_TILE);
                zeroed = true;
            }
            noc_async_read_barrier();
            const volatile tt_l1_ptr uint32_t * c = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(coef_l1);
            for (uint32_t q = 0; q < K; q++) {
                volatile tt_l1_ptr uint32_t * d = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(diag_l1 + q * COEF_TILE);
                for (uint32_t i = 0; i < SIDE; i++) {
                    d[tile_index(i, i)] = i < valid ? c[tile_index(i, q)] : 0u;
                }
            }
            cb_push_back(cb_diag, K);
            current = b;
        }
        for (uint32_t q = 0; q < K; q++) {
            cb_reserve_back(cb_rows, BLOCK_TILES);
            const uint32_t l1 = get_write_ptr(cb_rows);
            for (uint32_t i = 0; i < valid; i++) {
                const uint32_t row = index.row(q, b, i);
                if (ROUTED && row == NO_ROW) {
                    zero_bytes(l1 + i * SEGMENT, SEGMENT);
                } else {
                    noc_async_read(rows.get_noc_addr(row, column), l1 + i * SEGMENT, SEGMENT);
                }
            }
            if (valid < SIDE) {
                zero_bytes(l1 + valid * SEGMENT, (SIDE - valid) * SEGMENT);
            }
            noc_async_read_barrier();
            cb_push_back(cb_rows, BLOCK_TILES);
        }
        if constexpr (TERM) {
            const uint32_t first_tile = b * WIDTH_TILES + (unit % BLOCKS_A_ROW) * BLOCK_TILES;
            const uint32_t term_tile = get_tile_size(cb_term);
            for (uint32_t j = 0; j < BLOCK_TILES; j++) {
                cb_reserve_back(cb_term, 1);
                noc_async_read(term.get_noc_addr(first_tile + j), get_write_ptr(cb_term), term_tile);
                noc_async_read_barrier();
                cb_push_back(cb_term, 1);
            }
        }
    }
}
