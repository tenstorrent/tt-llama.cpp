// SPDX-License-Identifier: MIT

#include <cstdint>
// Writes a layer's K and V rows into their caches in place, at physical cache rows read from a device index (the
// indexed_fused_update_cache contract: a negative row, or one at or past the cache's rows, is skipped; a later source row
// naming the same cache row wins). A worker is one (cache, head, width tile) column; this core takes the workers
// [first, last). A worker walks its column's source tiles in order: a source tile whose 32 rows land on 32 consecutive
// cache rows starting on a cache tile row is written as one whole tile, any other row as its two face rows (the reference
// op's writes). The positions stay on the device, so a captured trace replays with the rows the current pass uploaded.
// Source tiles are read `depth` at a time behind one barrier; their writes are flushed before the slots are reused.
//
// Compile args: 0 tile_bytes, 1 heads, 2 width_tiles, 3 source_height_tiles, 4 cache_page_rows, 5 total_cache_rows,
//               6 esize, 7 depth, then the TensorAccessorArgs of cache1, cache2, input1, input2, index.
// Runtime args: 0-4 the DRAM bases of cache1, cache2, input1, input2, index; 5 the index page bytes; 6 source rows;
//               7 first worker; 8 one past the last worker.

void kernel_main() {
    const uint32_t cache1_addr = get_arg_val<uint32_t>(0);
    const uint32_t cache2_addr = get_arg_val<uint32_t>(1);
    const uint32_t input1_addr = get_arg_val<uint32_t>(2);
    const uint32_t input2_addr = get_arg_val<uint32_t>(3);
    const uint32_t index_addr  = get_arg_val<uint32_t>(4);
    const uint32_t index_bytes = get_arg_val<uint32_t>(5);
    const uint32_t source_rows = get_arg_val<uint32_t>(6);
    const uint32_t first       = get_arg_val<uint32_t>(7);
    const uint32_t last        = get_arg_val<uint32_t>(8);

    constexpr uint32_t tile_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t heads = get_compile_time_arg_val(1);
    constexpr uint32_t width_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t source_height_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t cache_page_rows = get_compile_time_arg_val(4);
    constexpr uint32_t total_cache_rows = get_compile_time_arg_val(5);
    constexpr uint32_t esize = get_compile_time_arg_val(6);
    constexpr uint32_t depth = get_compile_time_arg_val(7);
    constexpr auto c1_args = TensorAccessorArgs<8>();
    constexpr auto c2_args = TensorAccessorArgs<c1_args.next_compile_time_args_offset()>();
    constexpr auto i1_args = TensorAccessorArgs<c2_args.next_compile_time_args_offset()>();
    constexpr auto i2_args = TensorAccessorArgs<i1_args.next_compile_time_args_offset()>();
    constexpr auto ix_args = TensorAccessorArgs<i2_args.next_compile_time_args_offset()>();
    const auto cache1 = TensorAccessor(c1_args, cache1_addr, tile_bytes);
    const auto cache2 = TensorAccessor(c2_args, cache2_addr, tile_bytes);
    const auto input1 = TensorAccessor(i1_args, input1_addr, tile_bytes);
    const auto input2 = TensorAccessor(i2_args, input2_addr, tile_bytes);
    const auto index_acc = TensorAccessor(ix_args, index_addr, index_bytes);

    constexpr uint32_t face = 16;
    constexpr uint32_t face_bytes = face * face * esize;
    constexpr uint32_t face_line_bytes = face * esize;
    constexpr uint32_t cache_height_tiles = cache_page_rows / 32;
    static_assert(cache_page_rows % 32 == 0, "a cache page holds whole tile rows");

    const uint32_t l1_slots = get_write_ptr(0);
    const uint32_t l1_index = get_write_ptr(1);
    noc_async_read(index_acc.get_noc_addr(0), l1_index, index_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* positions = reinterpret_cast<volatile tt_l1_ptr int32_t*>(l1_index);

    // The cache tile row a whole source tile lands on, or -1 where its rows take the per-row writes.
    const auto whole_tile_row = [&](uint32_t source_height_tile) -> int32_t {
        const uint32_t r0 = source_height_tile * 32;
        if (r0 + 32 > source_rows) {
            return -1;
        }
        const int32_t p0 = positions[r0];
        if (p0 < 0 || (p0 & 31) != 0 || static_cast<uint32_t>(p0) + 32 > total_cache_rows) {
            return -1;
        }
        for (uint32_t i = 1; i < 32; i++) {
            if (positions[r0 + i] != p0 + static_cast<int32_t>(i)) {
                return -1;
            }
        }
        return p0 >> 5;
    };

    constexpr uint32_t column_workers = heads * width_tiles;
    for (uint32_t worker = first; worker < last; worker++) {
        const bool second = worker >= column_workers;
        const uint32_t column = second ? worker - column_workers : worker;
        const uint32_t head = column / width_tiles;
        const uint32_t width_tile = column - head * width_tiles;
        for (uint32_t base = 0; base < source_height_tiles; base += depth) {
            const uint32_t count = source_height_tiles - base < depth ? source_height_tiles - base : depth;
            for (uint32_t t = 0; t < count; t++) {
                const uint32_t source_tile = (head * source_height_tiles + base + t) * width_tiles + width_tile;
                const uint64_t from = second ? input2.get_noc_addr(source_tile) : input1.get_noc_addr(source_tile);
                noc_async_read(from, l1_slots + t * tile_bytes, tile_bytes);
            }
            noc_async_read_barrier();
            for (uint32_t t = 0; t < count; t++) {
                const uint32_t source_height_tile = base + t;
                const uint32_t slot = l1_slots + t * tile_bytes;
                const int32_t tile_row = whole_tile_row(source_height_tile);
                if (tile_row >= 0) {
                    const uint32_t physical_page = static_cast<uint32_t>(tile_row) / cache_height_tiles;
                    const uint32_t cache_height_tile = static_cast<uint32_t>(tile_row) - physical_page * cache_height_tiles;
                    const uint32_t cache_tile =
                        ((physical_page * heads + head) * cache_height_tiles + cache_height_tile) * width_tiles + width_tile;
                    noc_async_write(slot, second ? cache2.get_noc_addr(cache_tile) : cache1.get_noc_addr(cache_tile), tile_bytes);
                    continue;
                }
                for (uint32_t tile_line = 0; tile_line < 32; tile_line++) {
                    const uint32_t source_row = source_height_tile * 32 + tile_line;
                    if (source_row >= source_rows) {
                        break;
                    }
                    const int32_t physical_row_signed = positions[source_row];
                    if (physical_row_signed < 0 || static_cast<uint32_t>(physical_row_signed) >= total_cache_rows) {
                        continue;
                    }
                    const uint32_t physical_row = static_cast<uint32_t>(physical_row_signed);
                    const uint32_t physical_page = physical_row / cache_page_rows;
                    const uint32_t row_in_page = physical_row - physical_page * cache_page_rows;
                    const uint32_t cache_height_tile = row_in_page >> 5;
                    const uint32_t dest_line = row_in_page & 31;
                    const uint32_t cache_tile =
                        ((physical_page * heads + head) * cache_height_tiles + cache_height_tile) * width_tiles + width_tile;
                    for (uint32_t face_x = 0; face_x < 2; face_x++) {
                        const uint32_t source_offset =
                            ((tile_line >> 4) * 2 + face_x) * face_bytes + (tile_line & 15) * face_line_bytes;
                        const uint32_t dest_offset = ((dest_line >> 4) * 2 + face_x) * face_bytes + (dest_line & 15) * face_line_bytes;
                        noc_async_write(slot + source_offset,
                                        second ? cache2.get_noc_addr(cache_tile, dest_offset) : cache1.get_noc_addr(cache_tile, dest_offset),
                                        face_line_bytes);
                    }
                }
            }
            noc_async_writes_flushed();
        }
    }
    noc_async_write_barrier();
}
