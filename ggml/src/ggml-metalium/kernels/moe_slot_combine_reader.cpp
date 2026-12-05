// SPDX-License-Identifier: MIT

#include <cstdint>
// The one-token weighted slot sum reader (moe_slot_combine.hpp), per core:
//   - circular buffer 1: the coefficient row tile, FLOAT32, w[q] at (0, q), zero elsewhere;
//   - with a factor, circular buffer 2: the factor's diagonal tile, FLOAT32, table[index[q]] at (q, q), zero elsewhere
//     (the compute multiplies the two into the coefficients);
//   - circular buffer 0: for each output tile j of this core, rows tile j with only its first k rows read; the buffer's
//     pages are zeroed once, so the rows past k stay zero (the expert products leave their tile padding unwritten).
// Weights, table and index are read whole into circular buffer 4 (scratch). BFLOAT16 values widen to FLOAT32 by bits.
// Named compile args: k, rows_esize, w_esize, w_column, factor, t_esize, t_column, t_pages, idx_tile, idx_bytes.
// Compile args: the TensorAccessorArgs of the rows, the weights, the table and the index (the weights' without a factor).
// Runtime args: 0 rows, 1 weights, 2 table, 3 index (addresses), 4 tile_begin, 5 tile_end, 6 entries.

namespace {

constexpr uint32_t K = get_named_compile_time_arg_val("k");
constexpr uint32_t ROWS_ESIZE = get_named_compile_time_arg_val("rows_esize");
constexpr uint32_t W_ESIZE = get_named_compile_time_arg_val("w_esize");
constexpr bool W_COLUMN = get_named_compile_time_arg_val("w_column") != 0;
constexpr bool FACTOR = get_named_compile_time_arg_val("factor") != 0;
constexpr uint32_t T_ESIZE = get_named_compile_time_arg_val("t_esize");
constexpr bool T_COLUMN = get_named_compile_time_arg_val("t_column") != 0;
constexpr uint32_t T_PAGES = get_named_compile_time_arg_val("t_pages");
constexpr bool IDX_TILE = get_named_compile_time_arg_val("idx_tile") != 0;
constexpr uint32_t IDX_BYTES = get_named_compile_time_arg_val("idx_bytes");
constexpr bool ROWS_SLAB = get_named_compile_time_arg_val("rows_slab") != 0;
constexpr uint32_t ROWS_TILES = get_named_compile_time_arg_val("rows_tiles");
constexpr uint32_t cb_rows = 0;
constexpr uint32_t cb_w = 1;
constexpr uint32_t cb_s = 2;
constexpr uint32_t cb_scratch = 4;
constexpr uint32_t ROWS_TILE = 1024 * ROWS_ESIZE;
constexpr uint32_t W_TILE = 1024 * W_ESIZE;
constexpr uint32_t T_TILE = 1024 * T_ESIZE;
constexpr uint32_t F32_TILE = 4096;
constexpr uint32_t ROWS_PAGES = 2;

inline uint32_t tile_index(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
}

inline void zero_bytes(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t offset = 0; offset < bytes; offset += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, dst + offset, bytes - offset < MEM_ZEROS_SIZE ? bytes - offset : MEM_ZEROS_SIZE);
    }
}

// element e of a FLOAT32 or BFLOAT16 tile at `base`, as FLOAT32 bits
template <uint32_t ESIZE>
inline uint32_t f32_bits(uint32_t base, uint32_t e) {
    if constexpr (ESIZE == 4) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base)[e];
    } else {
        return static_cast<uint32_t>(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base)[e]) << 16;
    }
}

}  // namespace

void kernel_main() {
    const uint32_t rows_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t t_addr = get_arg_val<uint32_t>(2);
    const uint32_t i_addr = get_arg_val<uint32_t>(3);
    const uint32_t tile_begin = get_arg_val<uint32_t>(4);
    const uint32_t tile_end = get_arg_val<uint32_t>(5);
    const uint32_t entries = get_arg_val<uint32_t>(6);
    if (tile_begin >= tile_end) {
        return;
    }

    constexpr auto rows_args = TensorAccessorArgs<0>();
    constexpr uint32_t RA = TensorAccessorArgs<0>::num_compile_time_args();
    constexpr auto w_args = TensorAccessorArgs<RA>();
    constexpr uint32_t WA = TensorAccessorArgs<RA>::num_compile_time_args();
    constexpr auto t_args = TensorAccessorArgs<RA + WA>();
    constexpr uint32_t TA = TensorAccessorArgs<RA + WA>::num_compile_time_args();
    constexpr auto i_args = TensorAccessorArgs<RA + WA + TA>();
    const auto rows_acc = TensorAccessor(rows_args, rows_addr, ROWS_TILE);
    const auto w_acc = TensorAccessor(w_args, w_addr, W_TILE);

    // scratch: [weights tile][index page][table pages], 64 B aligned
    const uint32_t scratch = (get_write_ptr(cb_scratch) + 63) & ~63u;
    const uint32_t l1_w = scratch;
    const uint32_t l1_idx = l1_w + W_TILE;
    const uint32_t l1_t = l1_idx + ((IDX_BYTES + 63) & ~63u);
    noc_async_read(w_acc.get_noc_addr(0, 0), l1_w, W_TILE);
    if constexpr (FACTOR) {
        const auto t_acc = TensorAccessor(t_args, t_addr, T_TILE);
        const auto i_acc = TensorAccessor(i_args, i_addr, IDX_BYTES);
        noc_async_read(i_acc.get_noc_addr(0, 0), l1_idx, IDX_BYTES);
        for (uint32_t p = 0; p < T_PAGES; p++) {
            noc_async_read(t_acc.get_noc_addr(p, 0), l1_t + p * T_TILE, T_TILE);
        }
    }
    // the rows buffer's pages, the coefficient row and the diagonal start zeroed
    const uint32_t rows_base = get_write_ptr(cb_rows);
    zero_bytes(rows_base, ROWS_PAGES * ROWS_TILE);
    cb_reserve_back(cb_w, 1);
    const uint32_t l1_cw = get_write_ptr(cb_w);
    zero_bytes(l1_cw, F32_TILE);
    uint32_t l1_cs = 0;
    if constexpr (FACTOR) {
        cb_reserve_back(cb_s, 1);
        l1_cs = get_write_ptr(cb_s);
        zero_bytes(l1_cs, F32_TILE);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_cw);
    for (uint32_t q = 0; q < K; q++) {
        cw[tile_index(0, q)] = f32_bits<W_ESIZE>(l1_w, W_COLUMN ? tile_index(q, 0) : tile_index(0, q));
    }
    cb_push_back(cb_w, 1);
    if constexpr (FACTOR) {
        volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_idx);
        volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_cs);
        for (uint32_t q = 0; q < K; q++) {
            uint32_t id = idx[IDX_TILE ? tile_index(0, q) : q];
            if (id >= entries) {
                id = entries - 1;
            }
            const uint32_t at = T_COLUMN ? tile_index(id & 31, 0) : tile_index(0, id & 31);
            cs[tile_index(q, q)] = f32_bits<T_ESIZE>(l1_t + (id >> 5) * T_TILE, at);
        }
        cb_push_back(cb_s, 1);
    }

    if constexpr (ROWS_SLAB) {
        // slab rows: row 0 of slot q's tile j (page q ROWS_TILES + j), its two face rows read as 64-byte windows, into row q
        const uint32_t l1_win = l1_t + T_PAGES * T_TILE;
        constexpr uint32_t FACE = 256 * ROWS_ESIZE;
        constexpr uint32_t ROW_WORDS = 16 * ROWS_ESIZE / 4;
        for (uint32_t j = tile_begin; j < tile_end; j++) {
            for (uint32_t q = 0; q < K; q++) {
                const uint32_t page = q * ROWS_TILES + j;
                noc_async_read(rows_acc.get_noc_addr(page, 0), l1_win + q * 128, 64);
                noc_async_read(rows_acc.get_noc_addr(page, FACE), l1_win + q * 128 + 64, 64);
            }
            cb_reserve_back(cb_rows, 1);
            const uint32_t wp = get_write_ptr(cb_rows);
            noc_async_read_barrier();
            invalidate_l1_cache();   // the core's data cache may hold the previous tile's windows
            for (uint32_t q = 0; q < K; q++) {
                const uint32_t row = (q >> 4) * 2 * FACE + (q & 15) * 16 * ROWS_ESIZE;
                for (uint32_t f = 0; f < 2; f++) {
                    volatile tt_l1_ptr uint32_t* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_win + q * 128 + f * 64);
                    volatile tt_l1_ptr uint32_t* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wp + row + f * FACE);
                    for (uint32_t w = 0; w < ROW_WORDS; w++) {
                        to[w] = from[w];
                    }
                }
            }
            cb_push_back(cb_rows, 1);
        }
        return;
    }
    // the first K rows of each rows tile: face f holds rows [16 (f / 2), 16 (f / 2) + 16)
    for (uint32_t j = tile_begin; j < tile_end; j++) {
        cb_reserve_back(cb_rows, 1);
        const uint32_t wp = get_write_ptr(cb_rows);
        const uint64_t src = rows_acc.get_noc_addr(j, 0);
        for (uint32_t f = 0; f < 4; f++) {
            const uint32_t first = (f >> 1) * 16;
            if (K <= first) {
                continue;
            }
            const uint32_t n = K - first < 16 ? K - first : 16;
            noc_async_read(src + f * 256 * ROWS_ESIZE, wp + f * 256 * ROWS_ESIZE, n * 16 * ROWS_ESIZE);
        }
        noc_async_read_barrier();
        cb_push_back(cb_rows, 1);
    }
}
