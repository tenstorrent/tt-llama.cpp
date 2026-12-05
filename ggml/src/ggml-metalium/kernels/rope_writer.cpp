// SPDX-License-Identifier: MIT

#include <cstdint>

#ifdef ROWS_NORM
// rope_rows_norm (must match rope.cpp and rope_reader's ROWS_NORM): row j x row_step of each of this core's head tiles is head
// first_head + j, written as its two face rows: into [1, 1, H, D] at row h of row block h / 32, or with CACHE_ROWS into the
// cache [1, H, capacity, D] at row slots[0] (a slot at or past capacity writes nothing). zero_rows: the rows of [1, 1, H, D]
// past head H - 1 written zero.
void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t n_tiles_width = get_arg_val<uint32_t>(1);
    const uint32_t first_head = get_arg_val<uint32_t>(2);
    const uint32_t heads = get_arg_val<uint32_t>(3);
    const uint32_t tile_begin = get_arg_val<uint32_t>(4);
    const uint32_t tile_end = get_arg_val<uint32_t>(5);
    const uint32_t n_heads = get_arg_val<uint32_t>(6);
    const uint32_t zero_rows = get_arg_val<uint32_t>(7);
    const uint32_t row_step = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_out0 = tt::CBIndex::c_16;
    const uint32_t tile_bytes = get_tile_size(cb_out0);
    const uint32_t face_bytes = tile_bytes / 4;
    const uint32_t face_row_bytes = face_bytes / 16;
    constexpr auto dst_args = TensorAccessorArgs<0>();
    const auto dst = TensorAccessor(dst_args, dst_addr, tile_bytes);
    auto row_offset = [&](uint32_t r) { return (r / 16) * 2 * face_bytes + (r % 16) * face_row_bytes; };
#ifdef CACHE_ROWS
    const uint32_t slots_addr = get_arg_val<uint32_t>(9);
    const uint32_t slots_bytes = get_arg_val<uint32_t>(10);
    const uint32_t capacity = get_arg_val<uint32_t>(11);
    const uint32_t capacity_tiles = get_arg_val<uint32_t>(12);
    constexpr auto slots_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
    const auto slots = TensorAccessor(slots_args, slots_addr, slots_bytes);
    constexpr uint32_t cb_slots = tt::CBIndex::c_18;
    const uint32_t slots_l1 = get_write_ptr(cb_slots);
    noc_async_read(slots.get_noc_addr(0, 0), slots_l1, slots_bytes);
    noc_async_read_barrier();
    const uint32_t slot = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots_l1);
    const bool write = slot < capacity;
    const uint32_t dst_row = row_offset(slot % 32);
#else
    constexpr bool write = true;
#endif
    for (uint32_t c = tile_begin; c < tile_end; c++) {
        cb_wait_front(cb_out0, 1);
        const uint32_t l1 = get_read_ptr(cb_out0);
        for (uint32_t j = 0; j < heads && write; j++) {
            const uint32_t h = first_head + j;
            const uint32_t src = l1 + row_offset(j * row_step);
#ifdef CACHE_ROWS
            const uint32_t page = (h * capacity_tiles + slot / 32) * n_tiles_width + c;
            const uint32_t off = dst_row;
#else
            const uint32_t page = (h / 32) * n_tiles_width + c;
            const uint32_t off = row_offset(h % 32);
#endif
            noc_async_write(src, dst.get_noc_addr(page, off), face_row_bytes);
            noc_async_write(src + face_bytes, dst.get_noc_addr(page, off + face_bytes), face_row_bytes);
        }
        if (zero_rows) {
            const uint32_t zeros = MEM_ZEROS_BASE;
            for (uint32_t h = n_heads; h % 32 != 0; h++) {
                const uint32_t page = (h / 32) * n_tiles_width + c;
                noc_async_write(zeros, dst.get_noc_addr(page, row_offset(h % 32)), face_row_bytes);
                noc_async_write(zeros, dst.get_noc_addr(page, row_offset(h % 32) + face_bytes), face_row_bytes);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out0, 1);
    }
    noc_async_write_barrier();
}
#else
void kernel_main() {
    uint32_t dst_addr = get_arg_val<uint32_t>(0);
    uint32_t n_tiles_width = get_arg_val<uint32_t>(1);
    uint32_t first_active_tile = get_arg_val<uint32_t>(2);
    uint32_t active_tiles = get_arg_val<uint32_t>(3);
    uint32_t active_begin = get_arg_val<uint32_t>(4);
    uint32_t active_end = get_arg_val<uint32_t>(5);
    uint32_t passive_begin = get_arg_val<uint32_t>(6);
    uint32_t passive_end = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_out0 = tt::CBIndex::c_16;
    constexpr uint32_t cb_bypass = tt::CBIndex::c_17;
    const uint32_t tile_size_bytes = get_tile_size(cb_out0);
    constexpr auto dst_args = TensorAccessorArgs<0>();
    const auto dst = TensorAccessor(dst_args, dst_addr, tile_size_bytes);

#ifdef CACHE_ROWS
    // Each BFLOAT16 tile of token t (rows = heads first_head .., 32 columns of dim tile `tile`) lands as row slots[t] of
    // those heads' cache tiles [1, H, capacity, D]: per head two 32-byte face rows, which a NoC write takes at the same
    // offset mod 16 on both sides. A slot at or past capacity writes nothing.
    const uint32_t slots_addr = get_arg_val<uint32_t>(9);
    const uint32_t slots_bytes = get_arg_val<uint32_t>(10);
    const uint32_t n_heads = get_arg_val<uint32_t>(11);
    const uint32_t n_tiles_height = get_arg_val<uint32_t>(12);
    const uint32_t capacity = get_arg_val<uint32_t>(13);
    const uint32_t capacity_tiles = get_arg_val<uint32_t>(14);
    constexpr auto slots_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
    const auto slots = TensorAccessor(slots_args, slots_addr, slots_bytes);
    constexpr uint32_t cb_slots = tt::CBIndex::c_18;
    const uint32_t slots_l1 = get_write_ptr(cb_slots);
    noc_async_read(slots.get_noc_addr(0, 0), slots_l1, slots_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* slot_of = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots_l1);
    auto write_tile = [&](uint32_t row_block, uint32_t tile, uint32_t l1) {
        const uint32_t slot = slot_of[row_block / n_tiles_height];
        if (slot >= capacity) {
            return;
        }
        const uint32_t first_head = (row_block % n_tiles_height) * 32;
        const uint32_t heads = n_heads - first_head < 32 ? n_heads - first_head : 32;
        const uint32_t row = slot % 32;
        const uint32_t dst_offset = (row / 16) * 2 * 512 + (row % 16) * 32;
        for (uint32_t r = 0; r < heads; r++) {
            const uint32_t page = ((first_head + r) * capacity_tiles + slot / 32) * n_tiles_width + tile;
            const uint32_t src = l1 + (r / 16) * 2 * 512 + (r % 16) * 32;
            noc_async_write(src, dst.get_noc_addr(page, dst_offset), 32);
            noc_async_write(src + 512, dst.get_noc_addr(page, dst_offset + 512), 32);
        }
        noc_async_writes_flushed();
    };
#else
    [[maybe_unused]] auto write_tile = [&](uint32_t row_block, uint32_t tile, uint32_t l1) {
        noc_async_write_tile(row_block * n_tiles_width + tile, dst, l1);
    };
#endif

#if defined(TABLE_ONLY) && defined(TABLE_REPLICATE)
    // one token: its cos and sin tiles whole (the token's values in every row), pages w and active_tiles + w
    for (uint32_t active_id = active_begin; active_id < active_end; active_id++) {
        const uint32_t w = active_id % active_tiles;
        cb_wait_front(cb_out0, 2);
        const uint32_t l1 = get_read_ptr(cb_out0);
        noc_async_write_tile(w, dst, l1);
        noc_async_write_tile(active_tiles + w, dst, l1 + tile_size_bytes);
        noc_async_writes_flushed();
        cb_pop_front(cb_out0, 2);
    }
    noc_async_write_barrier();
    return;
#endif
#ifdef TABLE_ONLY
    // Row 0 of each token's cos and sin tiles (FLOAT32: a face row is 16 values, 64 bytes) into row t % 32 of the token
    // tile t / 32 of the tables [1, 2, T, window], cos then sin.
    const uint32_t n_token_tiles = get_arg_val<uint32_t>(8);
    for (uint32_t active_id = active_begin; active_id < active_end; active_id++) {
        const uint32_t token = active_id / active_tiles;
        const uint32_t w = active_id % active_tiles;
        const uint32_t r = token % 32;
        cb_wait_front(cb_out0, 2);
        const uint32_t l1 = get_read_ptr(cb_out0);
        for (uint32_t k = 0; k < 2; k++) {
            const uint32_t page = (k * n_token_tiles + token / 32) * active_tiles + w;
            for (uint32_t half = 0; half < 2; half++) {
                noc_async_write(l1 + k * tile_size_bytes + half * 1024,
                                dst.get_noc_addr(page, ((r / 16) * 2 + half) * 1024 + (r % 16) * 64), 64);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out0, 2);
    }
    noc_async_write_barrier();
    return;
#endif
#ifdef HEAD_TABLES_RESIDENT
    // rope_reader's work order: token tile, then head, then window tile
    const uint32_t n_token_tiles = get_arg_val<uint32_t>(8);
    const uint32_t n_heads = get_arg_val<uint32_t>(9);
#endif
    for (uint32_t active_id = active_begin; active_id < active_end; active_id++) {
#ifdef HEAD_TABLES_RESIDENT
        const uint32_t row_block = (active_id / active_tiles % n_heads) * n_token_tiles + active_id / active_tiles / n_heads;
#else
        const uint32_t row_block = active_id / active_tiles;
#endif
        const uint32_t tile = first_active_tile + active_id % active_tiles;
        cb_wait_front(cb_out0, 1);
        write_tile(row_block, tile, get_read_ptr(cb_out0));
#ifdef WRITES_FLUSHED
        noc_async_writes_flushed();   // the tile has left L1; the barrier at the end waits for the acks
#else
        noc_async_write_barrier();
#endif
        cb_pop_front(cb_out0, 1);
    }

    // The tiles outside the rotated window, before and after it (must match rope_reader).
    const uint32_t passive_tiles = n_tiles_width - active_tiles;
    for (uint32_t passive_id = passive_begin; passive_id < passive_end; passive_id++) {
        const uint32_t row_block = passive_id / passive_tiles;
        const uint32_t p = passive_id % passive_tiles;
        const uint32_t tile = p < first_active_tile ? p : p + active_tiles;
        cb_wait_front(cb_bypass, 1);
        write_tile(row_block, tile, get_read_ptr(cb_bypass));
#ifdef WRITES_FLUSHED
        noc_async_writes_flushed();   // the tile has left L1; the barrier at the end waits for the acks
#else
        noc_async_write_barrier();
#endif
        cb_pop_front(cb_bypass, 1);
    }
#if defined(WRITES_FLUSHED) || defined(CACHE_ROWS)
    noc_async_write_barrier();
#endif
}
#endif
