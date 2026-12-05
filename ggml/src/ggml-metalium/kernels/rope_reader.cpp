// SPDX-License-Identifier: MIT

#include <cstdint>

// Tile layout (must match rope-lowering.hpp): element (r, c) of a 32 x 32 tile sits in face (r / 16) * 2 + c / 16
// at (r % 16) * 16 + c % 16.
inline uint32_t tile_element(uint32_t r, uint32_t c) { return ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16; }

// Copies `count` elements of row r from column src_col of the tile at src_addr to column dst_col of the tile at
// dst_addr, one face segment at a time.
template <typename T>
inline void copy_row_span(uint32_t dst_addr, uint32_t dst_col, uint32_t src_addr, uint32_t src_col, uint32_t r, uint32_t count) {
    while (count > 0) {
        uint32_t n = count;
        if (16 - dst_col % 16 < n) {
            n = 16 - dst_col % 16;
        }
        if (16 - src_col % 16 < n) {
            n = 16 - src_col % 16;
        }
        volatile tt_l1_ptr T* dst = reinterpret_cast<volatile tt_l1_ptr T*>(dst_addr) + tile_element(r, dst_col);
        const volatile tt_l1_ptr T* src = reinterpret_cast<const volatile tt_l1_ptr T*>(src_addr) + tile_element(r, src_col);
        for (uint32_t i = 0; i < n; i++) {
            dst[i] = src[i];
        }
        dst_col += n;
        src_col += n;
        count -= n;
    }
}

#ifdef GATHER_HEADS
// Row r of a 32x32 BF16 tile: faces (r/16)*2 and (r/16)*2+1 hold its two 16-element halves, 32 B each.
inline uint32_t tile_row_offset(uint32_t r) { return (r / 16) * 2 * 512 + (r % 16) * 32; }

// Assemble the tile of token t, head block hb, dim tile w from the flat row block [T, n_heads * D]: row r
// is row t%32 of source tile (t/32, (hb*32 + r) * n_tiles_width + w); rows past the last head are zero. Each head row
// is read as the two 64-byte granules holding its face halves (32 B each), not as its whole source tile.
template <typename Accessor>
inline void gather_head_tile(const Accessor& src, uint32_t scratch_addr, uint32_t dst_addr, uint32_t t, uint32_t hb,
                             uint32_t w, uint32_t n_heads, uint32_t n_tiles_width, uint32_t tile_size_bytes) {
    constexpr uint32_t granule = 64;
    const uint32_t first_head = hb * 32;
    const uint32_t heads = n_heads > first_head ? (n_heads - first_head < 32 ? n_heads - first_head : 32) : 0;
    const uint32_t granules = (scratch_addr + granule - 1) / granule * granule;
    const uint32_t src_row = tile_row_offset(t % 32);
    for (uint32_t r = 0; r < heads; r++) {
        const uint32_t page = (t / 32) * n_heads * n_tiles_width + (first_head + r) * n_tiles_width + w;
        for (uint32_t k = 0; k < 2; k++) {
            const uint32_t off = src_row + k * 512;
            noc_async_read(src.get_noc_addr(page, off & ~(granule - 1)), granules + (r * 2 + k) * granule, granule);
        }
    }
    noc_async_read_barrier();
    for (uint32_t r = 0; r < 32; r++) {
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr + tile_row_offset(r));
        if (r < heads) {
            for (uint32_t k = 0; k < 2; k++) {
                const volatile tt_l1_ptr uint32_t* row = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
                    granules + (r * 2 + k) * granule + ((src_row + k * 512) & (granule - 1)));
                for (uint32_t i = 0; i < 8; i++) {
                    dst[k * 128 + i] = row[i];
                }
            }
        } else {
            for (uint32_t i = 0; i < 8; i++) {
                dst[i] = 0;
                dst[i + 128] = 0;
            }
        }
    }
}
#endif

#ifdef ROWS_NORM
// rope_rows_norm (must match rope.cpp and rope_compute / rope_writer's ROWS_NORM): the weight tiles (row 0 holds w), this
// core's cos and sin tiles of the one-token tables, then the head tiles of its heads: head first_head + j of the flat row
// [1, 1, 1, H x D] (its tile t is page h x Dt + t, the token in row 0) lands in row j x row_step of tile t. Each face half of
// a head row is one 64-byte read aligned at the page and at the row (row_step 2 for BFLOAT16, whose 64 bytes are two face
// rows: the odd rows hold the source's next row, unused); the other rows are not written.
void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t table_addr = get_arg_val<uint32_t>(1);
    const uint32_t weight_addr = get_arg_val<uint32_t>(2);
    const uint32_t n_tiles_width = get_arg_val<uint32_t>(3);
    const uint32_t active_tiles = get_arg_val<uint32_t>(4);
    const uint32_t first_head = get_arg_val<uint32_t>(5);
    const uint32_t heads = get_arg_val<uint32_t>(6);
    const uint32_t tile_begin = get_arg_val<uint32_t>(7);
    const uint32_t tile_end = get_arg_val<uint32_t>(8);
    const uint32_t row_step = get_arg_val<uint32_t>(9);

    constexpr uint32_t cb_cos = tt::CBIndex::c_7;
    constexpr uint32_t cb_sin = tt::CBIndex::c_8;
    constexpr uint32_t cb_raw = tt::CBIndex::c_9;
    constexpr uint32_t cb_weight = tt::CBIndex::c_11;
    const uint32_t raw_bytes = get_tile_size(cb_raw);
    const uint32_t table_bytes = get_tile_size(cb_cos);
    const uint32_t weight_bytes = get_tile_size(cb_weight);
    constexpr auto src_args = TensorAccessorArgs<0>();
    const auto src = TensorAccessor(src_args, src_addr, raw_bytes);
    constexpr auto table_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto table = TensorAccessor(table_args, table_addr, table_bytes);
    constexpr auto weight_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    const auto weight = TensorAccessor(weight_args, weight_addr, weight_bytes);

    const uint32_t n = tile_end - tile_begin;
    cb_reserve_back(cb_weight, n_tiles_width);
    cb_reserve_back(cb_cos, n);
    cb_reserve_back(cb_sin, n);
    const uint32_t weight_l1 = get_write_ptr(cb_weight);
    const uint32_t cos_l1 = get_write_ptr(cb_cos);
    const uint32_t sin_l1 = get_write_ptr(cb_sin);
    for (uint32_t t = 0; t < n_tiles_width; t++) {
        noc_async_read_tile(t, weight, weight_l1 + t * weight_bytes);
    }
    for (uint32_t i = 0; i < n; i++) {
        noc_async_read_tile(tile_begin + i, table, cos_l1 + i * table_bytes);
        noc_async_read_tile(active_tiles + tile_begin + i, table, sin_l1 + i * table_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_weight, n_tiles_width);
    cb_push_back(cb_cos, n);
    cb_push_back(cb_sin, n);

    const uint32_t face_bytes = raw_bytes / 4;
    const uint32_t face_row_bytes = face_bytes / 16;
    cb_reserve_back(cb_raw, n_tiles_width);
    const uint32_t raw_l1 = get_write_ptr(cb_raw);
    for (uint32_t t = 0; t < n_tiles_width; t++) {
        for (uint32_t j = 0; j < heads; j++) {
            const uint32_t page = (first_head + j) * n_tiles_width + t;
            const uint32_t r = j * row_step;
            const uint32_t dst = raw_l1 + t * raw_bytes + (r / 16) * 2 * face_bytes + (r % 16) * face_row_bytes;
            noc_async_read(src.get_noc_addr(page, 0), dst, 64);
            noc_async_read(src.get_noc_addr(page, face_bytes), dst + face_bytes, 64);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_raw, n_tiles_width);
}
#else
void kernel_main() {
    uint32_t src_addr = get_arg_val<uint32_t>(0);
    uint32_t table_addr = get_arg_val<uint32_t>(1);
    uint32_t plan_addr = get_arg_val<uint32_t>(2);
    uint32_t positions_addr = get_arg_val<uint32_t>(3);
    uint32_t n_tiles_width = get_arg_val<uint32_t>(4);
    uint32_t n_tiles_height = get_arg_val<uint32_t>(5);
    uint32_t n_tokens = get_arg_val<uint32_t>(6);
    uint32_t first_active_tile = get_arg_val<uint32_t>(7);
    uint32_t active_tiles = get_arg_val<uint32_t>(8);
    uint32_t active_begin = get_arg_val<uint32_t>(9);
    uint32_t active_end = get_arg_val<uint32_t>(10);
    uint32_t passive_begin = get_arg_val<uint32_t>(11);
    uint32_t passive_end = get_arg_val<uint32_t>(12);
    uint32_t n_heads = get_arg_val<uint32_t>(13);
    uint32_t position_rows = get_arg_val<uint32_t>(14);
    // HEAD_TABLES: the token tiles of a head; the source is [1, H, T, D] and its row blocks are (head, token tile).
    uint32_t n_token_tiles = get_arg_val<uint32_t>(15);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_positions = tt::CBIndex::c_1;
    constexpr uint32_t cb_table = tt::CBIndex::c_2;
    constexpr uint32_t cb_gather_scratch = tt::CBIndex::c_3;
    constexpr uint32_t cb_run_scratch = tt::CBIndex::c_4;
    constexpr uint32_t cb_plan = tt::CBIndex::c_5;
    constexpr uint32_t cb_partner = tt::CBIndex::c_6;
    constexpr uint32_t cb_cos = tt::CBIndex::c_7;
    constexpr uint32_t cb_sin = tt::CBIndex::c_8;
    constexpr uint32_t cb_bypass = tt::CBIndex::c_17;
#ifdef TABLE_ONLY
    const uint32_t tile_size_bytes = 0;
#else
    const uint32_t tile_size_bytes = get_tile_size(cb_in0);
#endif
#ifdef HEAD_TABLES
    // `table` reads the cos / sin tables: [1, 2, T, window] FLOAT32 tiles, cos then sin
    const uint32_t table_tile_bytes = get_tile_size(cb_cos);
#else
    const uint32_t table_tile_bytes = get_tile_size(cb_table);
#endif
    const uint32_t positions_bytes = position_rows * n_tokens * sizeof(int32_t);
    // The plan words per tile (must match rope-lowering.hpp): the run count, then six (dst_col, count, src_tile,
    // src_col) runs.
    constexpr uint32_t plan_stride = 1 + 6 * 4;
    const uint32_t plan_bytes = n_tiles_width * plan_stride * sizeof(uint32_t);

    constexpr auto src_args = TensorAccessorArgs<0>();
    const auto src = TensorAccessor(src_args, src_addr, tile_size_bytes);
    constexpr auto table_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto table = TensorAccessor(table_args, table_addr, table_tile_bytes);
    constexpr auto plan_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    const auto plan = TensorAccessor(plan_args, plan_addr, plan_bytes);
    // Compiled without a page size (RuntimePageSizeAccessorArgs): positions_bytes is its page size.
    constexpr auto positions_args = TensorAccessorArgs<plan_args.next_compile_time_args_offset()>();
    const auto positions = TensorAccessor(positions_args, positions_addr, positions_bytes);
#ifdef NORM
    // The norm (must match rope_compute): the weight's first-row tiles, each with its row 0 copied to all 32 rows, resident in
    // cb_weight; per tile the row block's raw tiles into cb_raw, and the weight under the partner's columns into
    // cb_weight_partner (PARTNER_TILE).
    constexpr uint32_t cb_raw = tt::CBIndex::c_9;
    constexpr uint32_t cb_weight = tt::CBIndex::c_11;
    constexpr uint32_t cb_weight_partner = tt::CBIndex::c_12;
    const uint32_t weight_addr = get_arg_val<uint32_t>(16);
    const uint32_t weight_tile_bytes = get_tile_size(cb_weight);
    constexpr auto weight_args = TensorAccessorArgs<positions_args.next_compile_time_args_offset()>();
    const auto weight = TensorAccessor(weight_args, weight_addr, weight_tile_bytes);
    cb_reserve_back(cb_weight, n_tiles_width);
    const uint32_t weight_l1 = get_write_ptr(cb_weight);
    for (uint32_t t = 0; t < n_tiles_width; t++) {
        noc_async_read_tile(t, weight, weight_l1 + t * weight_tile_bytes);
    }
    noc_async_read_barrier();
#ifdef HEADS_NORM
    // row 0 to every row by local NoC copies that double the filled rows of faces 0 and 1 (1, 2, 4, 8 face rows), then faces
    // 0 and 1 whole into faces 2 and 3: ten DMA copies a tile, not a word loop on this core.
    {
        const uint32_t row_bytes = weight_tile_bytes / 64;   // a face row: 16 values
        const uint32_t face_bytes = row_bytes * 16;
        for (uint32_t rows = 1; rows < 16; rows *= 2) {
            for (uint32_t t = 0; t < n_tiles_width; t++) {
                for (uint32_t face = 0; face < 2; face++) {
                    const uint32_t base = weight_l1 + t * weight_tile_bytes + face * face_bytes;
                    noc_async_read(get_noc_addr(base), base + rows * row_bytes, rows * row_bytes);
                }
            }
            noc_async_read_barrier();
        }
        for (uint32_t t = 0; t < n_tiles_width; t++) {
            const uint32_t base = weight_l1 + t * weight_tile_bytes;
            noc_async_read(get_noc_addr(base), base + 2 * face_bytes, 2 * face_bytes);
        }
        noc_async_read_barrier();
    }
#else
    // row 0 (faces 0 and 1, the first face row of each) to every row: words of a face row, 16 values
    const uint32_t row_words = weight_tile_bytes / 256;   // 8 for BFLOAT16, 16 for FLOAT32
    for (uint32_t t = 0; t < n_tiles_width; t++) {
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(weight_l1 + t * weight_tile_bytes);
        const uint32_t face_words = row_words * 16;
        for (uint32_t face = 0; face < 4; face++) {
            for (uint32_t r = 0; r < 16; r++) {
                if (face < 2 && r == 0) {
                    continue;
                }
                for (uint32_t i = 0; i < row_words; i++) {
                    w[face * face_words + r * row_words + i] = w[(face % 2) * face_words + i];
                }
            }
        }
    }
#endif
    cb_push_back(cb_weight, n_tiles_width);
#endif

#ifndef HEAD_TABLES
    cb_reserve_back(cb_positions, 1);
    noc_async_read(positions.get_noc_addr(0, 0), get_write_ptr(cb_positions), positions_bytes);
    noc_async_read_barrier();
    cb_push_back(cb_positions, 1);
#endif

#ifdef PARTNER_TILE
    const uint32_t plan_l1 = get_write_ptr(cb_plan);
    noc_async_read(plan.get_noc_addr(0, 0), plan_l1, plan_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* plan_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_l1);
    const uint32_t run_scratch = get_write_ptr(cb_run_scratch);
#endif

    // Tile (row_block, tile) of the source into L1; GATHER_HEADS assembles it from the head rows of the flat row
    // block and waits for its reads itself, the plain read is asynchronous.
    auto fetch_tile = [&](uint32_t row_block, uint32_t tile, uint32_t l1_addr) {
#ifdef GATHER_HEADS
        gather_head_tile(src, get_write_ptr(cb_gather_scratch), l1_addr, row_block / n_tiles_height,
                         row_block % n_tiles_height, tile, n_heads, n_tiles_width, tile_size_bytes);
#else
        noc_async_read_tile(row_block * n_tiles_width + tile, src, l1_addr);
#endif
    };

#ifdef TABLE_RESIDENT
    // The coefficient tiles of the window, read once: the compute kernel indexes them per tile (must match rope_compute).
    if (active_begin < active_end) {
        cb_reserve_back(cb_table, active_tiles);
        const uint32_t table_l1 = get_write_ptr(cb_table);
        for (uint32_t t = 0; t < active_tiles; t++) {
            noc_async_read_tile(first_active_tile + t, table, table_l1 + t * table_tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_table, active_tiles);
    }
#endif

#ifdef HEAD_TABLES_RESIDENT
    // The work runs token tile by token tile (head, then window tile, inside one): the token tile's cos and sin tiles are read
    // once into L1 for all of its heads (must match rope_compute and rope_writer). n_tokens is the head count here.
    uint32_t table_token_tile = 0xFFFFFFFFu;
#endif
    for (uint32_t active_id = active_begin; active_id < active_end; active_id++) {
#ifdef HEAD_TABLES_RESIDENT
        const uint32_t token_tile = active_id / active_tiles / n_tokens;
        const uint32_t row_block = (active_id / active_tiles % n_tokens) * n_token_tiles + token_tile;
        if (token_tile != table_token_tile) {
            cb_reserve_back(cb_cos, active_tiles);
            cb_reserve_back(cb_sin, active_tiles);
            const uint32_t cos_l1 = get_write_ptr(cb_cos);
            const uint32_t sin_l1 = get_write_ptr(cb_sin);
            for (uint32_t w = 0; w < active_tiles; w++) {
                noc_async_read_tile(token_tile * active_tiles + w, table, cos_l1 + w * table_tile_bytes);
                noc_async_read_tile((n_token_tiles + token_tile) * active_tiles + w, table, sin_l1 + w * table_tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb_cos, active_tiles);
            cb_push_back(cb_sin, active_tiles);
            table_token_tile = token_tile;
        }
#else
        const uint32_t row_block = active_id / active_tiles;
#endif
        const uint32_t tile = first_active_tile + active_id % active_tiles;
#ifdef HEADS_NORM
        // A row block's tiles once, at its first tile on this core, from the flat source [1, 1, T, H x D]: head h's tile (token tile,
        // c) is page token_tile x H x Dt + h x Dt + c. rope_compute normalizes and rotates every tile of the block from them.
        if (active_id % active_tiles == 0 || active_id == active_begin) {
            const uint32_t head = active_id / active_tiles % n_tokens;
            cb_reserve_back(cb_raw, n_tiles_width);
            const uint32_t raw_l1 = get_write_ptr(cb_raw);
            for (uint32_t t = 0; t < n_tiles_width; t++) {
                noc_async_read_tile((token_tile * n_tokens + head) * n_tiles_width + t, src, raw_l1 + t * tile_size_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb_raw, n_tiles_width);
        }
        continue;
#endif
#ifdef TABLE_ONLY
        // the coefficient tiles are resident (TABLE_RESIDENT) or read per tile; no data tile
#ifndef TABLE_RESIDENT
        cb_reserve_back(cb_table, 1);
        noc_async_read_tile(tile, table, get_write_ptr(cb_table));
        noc_async_read_barrier();
        cb_push_back(cb_table, 1);
#endif
        continue;
#endif
#if defined(HEAD_TABLES) && !defined(HEAD_TABLES_RESIDENT)
        // the cos and sin tiles of this token tile and window tile, pushed with the data tile
        {
            const uint32_t table_page = (row_block % n_token_tiles) * active_tiles + active_id % active_tiles;
            cb_reserve_back(cb_cos, 1);
            noc_async_read_tile(table_page, table, get_write_ptr(cb_cos));
            cb_reserve_back(cb_sin, 1);
            noc_async_read_tile(n_token_tiles * active_tiles + table_page, table, get_write_ptr(cb_sin));
        }
        auto push_tables = [&]() {
            cb_push_back(cb_cos, 1);
            cb_push_back(cb_sin, 1);
        };
#else
        auto push_tables = [&]() {};
#endif

#ifdef NORM
        cb_reserve_back(cb_raw, n_tiles_width);
        {
            const uint32_t raw_l1 = get_write_ptr(cb_raw);
            for (uint32_t t = 0; t < n_tiles_width; t++) {
                fetch_tile(row_block, t, raw_l1 + t * tile_size_bytes);
            }
            noc_async_read_barrier();
        }
        cb_push_back(cb_raw, n_tiles_width);
#endif
        cb_reserve_back(cb_in0, 1);
        const uint32_t tile_l1 = get_write_ptr(cb_in0);
        fetch_tile(row_block, tile, tile_l1);
#if !defined(TABLE_RESIDENT) && !defined(HEAD_TABLES)
        cb_reserve_back(cb_table, 1);
        noc_async_read_tile(tile, table, get_write_ptr(cb_table));
#endif
#ifdef PARTNER_TILE
        // The partner tile: every run copies the partner columns of a column range from their source tile, the
        // tile itself for a pass-through range.
        cb_reserve_back(cb_partner, 1);
        const uint32_t partner_l1 = get_write_ptr(cb_partner);
        volatile tt_l1_ptr uint32_t* runs = plan_words + tile * plan_stride;
        const uint32_t n_runs = runs[0];
#ifdef NORM
        // the weight under the partner's columns, by the same runs from the resident weight tiles
        cb_reserve_back(cb_weight_partner, 1);
        {
            const uint32_t wp_l1 = get_write_ptr(cb_weight_partner);
            for (uint32_t r = 0; r < n_runs; r++) {
                const uint32_t dst_col = runs[1 + r * 4];
                const uint32_t count = runs[1 + r * 4 + 1];
                const uint32_t src_l1 = weight_l1 + runs[1 + r * 4 + 2] * weight_tile_bytes;
                const uint32_t src_col = runs[1 + r * 4 + 3];
                for (uint32_t row = 0; row < 32; row++) {
                    if (weight_tile_bytes == 4096) {
                        copy_row_span<uint32_t>(wp_l1, dst_col, src_l1, src_col, row, count);
                    } else {
                        copy_row_span<uint16_t>(wp_l1, dst_col, src_l1, src_col, row, count);
                    }
                }
            }
        }
        cb_push_back(cb_weight_partner, 1);
#endif
#ifdef PARTNER_WHOLE
        // One run of all 32 columns from column 0 of another tile (a window of whole tiles whose half is whole tiles):
        // the partner tile is that tile, read as it is.
        if (n_runs == 1 && runs[1] == 0 && runs[2] == 32 && runs[4] == 0 && runs[3] != tile) {
            fetch_tile(row_block, runs[3], partner_l1);
            noc_async_read_barrier();
            cb_push_back(cb_partner, 1);
            cb_push_back(cb_in0, 1);
            push_tables();
#if !defined(TABLE_RESIDENT) && !defined(HEAD_TABLES)
            cb_push_back(cb_table, 1);
#endif
            continue;
        }
#endif
        for (uint32_t r = 0; r < n_runs; r++) {
            const uint32_t src_tile = runs[1 + r * 4 + 2];
            if (src_tile != tile) {
                fetch_tile(row_block, src_tile, run_scratch + r * tile_size_bytes);
            }
        }
        noc_async_read_barrier();
        for (uint32_t r = 0; r < n_runs; r++) {
            const uint32_t dst_col = runs[1 + r * 4];
            const uint32_t count = runs[1 + r * 4 + 1];
            const uint32_t src_tile = runs[1 + r * 4 + 2];
            const uint32_t src_col = runs[1 + r * 4 + 3];
            const uint32_t src_l1 = src_tile == tile ? tile_l1 : run_scratch + r * tile_size_bytes;
            for (uint32_t row = 0; row < 32; row++) {
                if (tile_size_bytes == 4096) {
                    copy_row_span<uint32_t>(partner_l1, dst_col, src_l1, src_col, row, count);
                } else {
                    copy_row_span<uint16_t>(partner_l1, dst_col, src_l1, src_col, row, count);
                }
            }
        }
        cb_push_back(cb_partner, 1);
#else
        noc_async_read_barrier();
#endif
        cb_push_back(cb_in0, 1);
        push_tables();
#if !defined(TABLE_RESIDENT) && !defined(HEAD_TABLES)
        cb_push_back(cb_table, 1);
#endif
    }

    // The tiles outside the rotated window, before and after it (must match rope_writer).
    const uint32_t passive_tiles = n_tiles_width - active_tiles;
    for (uint32_t passive_id = passive_begin; passive_id < passive_end; passive_id++) {
        const uint32_t row_block = passive_id / passive_tiles;
        const uint32_t p = passive_id % passive_tiles;
        const uint32_t tile = p < first_active_tile ? p : p + active_tiles;
        cb_reserve_back(cb_bypass, 1);
        fetch_tile(row_block, tile, get_write_ptr(cb_bypass));
        noc_async_read_barrier();
        cb_push_back(cb_bypass, 1);
    }
}
#endif
