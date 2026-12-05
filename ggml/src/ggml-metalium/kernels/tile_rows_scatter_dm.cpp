// SPDX-License-Identifier: MIT

#include <cstdint>
// Writes rows of values into a DRAM-interleaved TILE tensor in place, at destination rows read from a device index (the
// inverse of tile_rows_gather_dm). A unit of work is a block of up to `block` values of one written row; this core takes
// the items [first, last). Written row q = (i3 * planes2 + i2) * n + i1 lands at destination row
// r = index[i3 % index_planes][i2 % index_rows][i1], `width` values from destination element
// offset + r * stride1 + i2 * stride2 + i3 * stride3; its values are rows element q * width on. Both tensors are
// addressed as flat elements in ggml order over their own tile geometry, so a row may cross the destination's rows. A
// row r at or past view_rows writes nothing.
//
// A row moves in segments that stay inside one face row (16 values) on both sides. Each source face row is read once
// into an L1 slot with its enclosing NOC_DRAM_READ_ALIGNMENT_BYTES unit; each segment is written to the destination's
// exact bytes. A NoC write needs its L1 source and DRAM destination at one offset mod NOC_DRAM_WRITE_ALIGNMENT_BYTES,
// so a segment at another offset in the slot is copied to a staging slot at the destination's offset first. Nothing
// outside the written values is read or written (no read-modify-write), so cores sharing a face row do not race and
// tile padding keeps its bytes. Segments queue `batch` at a time: reads, one barrier, writes, a flush before slot reuse.
//
// Compile args: 0 esize (2 BFLOAT16, 4 FLOAT32), 1 batch, 2 block, 3 index_chunk (index values read into L1 at a time),
//               4 slot, 5 stage (L1 bytes of a source slot and of a staging slot, from the host's HAL alignments),
//               then the rows' TensorAccessorArgs, the index's, the destination's.
// Runtime args:
//   0 rows_addr      DRAM base of the rows
//   1 index_addr     DRAM base of the index ([1, index_planes, index_rows, n] 32-bit ROW_MAJOR)
//   2 dst_addr       DRAM base of the destination
//   3 index_bytes    the index's page size
//   4 n              written rows per plane (the index's row length)
//   5 planes2        written planes along dim 2
//   6 index_rows     index rows (the planes along dim 2 it broadcasts over)
//   7 index_planes   index planes (dim 3)
//   8 width          values per written row
//   9 view_rows      destination rows: an index at or past it is skipped
//  10 offset         destination element of row 0
//  11-13 stride1-3   destination elements between rows, dim-2 planes, dim-3 planes
//  14 dst_width      the destination tensor's last dimension
//  15 dst_height     its second-to-last dimension
//  16 rows_width     the rows tensor's last dimension
//  17 rows_height    its second-to-last dimension
//  18 first          first item of this core (inclusive)
//  19 last           one past its last item

namespace {

constexpr uint32_t face_row = 16;
constexpr uint32_t record_words = 4;   // source L1 address, bytes, destination NOC address (low, high)

// A flat element of an interleaved TILE tensor whose rows are `width` values and whose planes are `height` rows.
struct tile_cursor {
    uint32_t width, height, tiles_wide, tiles_high;
    uint32_t col, row, plane;

    tile_cursor(uint32_t width, uint32_t height) :
        width(width), height(height), tiles_wide((width + 31) / 32), tiles_high((height + 31) / 32), col(0), row(0), plane(0) {}

    void seek(uint32_t element) {
        const uint32_t rows = element / width;
        col = element - rows * width;
        plane = rows / height;
        row = rows - plane * height;
    }
    uint32_t page() const { return (plane * tiles_high + (row >> 5)) * tiles_wide + (col >> 5); }
    // The element's index within its tile: faces of 16 x 16 values, row-major in the tile and within a face.
    uint32_t in_tile() const {
        const uint32_t r = row & 31, c = col & 31;
        return (((r >> 4) << 1) + (c >> 4)) * 256 + ((r & 15) << 4) + (c & 15);
    }
    // Values from here to the end of the face row (and of the tensor row).
    uint32_t run() const {
        const uint32_t face = face_row - (col & (face_row - 1));
        return face < width - col ? face : width - col;
    }
    void advance(uint32_t values) {
        col += values;
        if (col == width) {
            col = 0;
            if (++row == height) {
                row = 0;
                ++plane;
            }
        }
    }
};

}  // namespace

void kernel_main() {
    const uint32_t rows_addr    = get_arg_val<uint32_t>(0);
    const uint32_t index_addr   = get_arg_val<uint32_t>(1);
    const uint32_t dst_addr     = get_arg_val<uint32_t>(2);
    const uint32_t index_bytes  = get_arg_val<uint32_t>(3);
    const uint32_t n            = get_arg_val<uint32_t>(4);
    const uint32_t planes2      = get_arg_val<uint32_t>(5);
    const uint32_t index_rows   = get_arg_val<uint32_t>(6);
    const uint32_t index_planes = get_arg_val<uint32_t>(7);
    const uint32_t width        = get_arg_val<uint32_t>(8);
    const uint32_t view_rows    = get_arg_val<uint32_t>(9);
    const uint32_t offset       = get_arg_val<uint32_t>(10);
    const uint32_t stride1      = get_arg_val<uint32_t>(11);
    const uint32_t stride2      = get_arg_val<uint32_t>(12);
    const uint32_t stride3      = get_arg_val<uint32_t>(13);
    tile_cursor dst(get_arg_val<uint32_t>(14), get_arg_val<uint32_t>(15));
    tile_cursor src(get_arg_val<uint32_t>(16), get_arg_val<uint32_t>(17));
    const uint32_t first        = get_arg_val<uint32_t>(18);
    const uint32_t last         = get_arg_val<uint32_t>(19);

    constexpr uint32_t esize = get_compile_time_arg_val(0);
    constexpr uint32_t batch = get_compile_time_arg_val(1);
    constexpr uint32_t block = get_compile_time_arg_val(2);
    constexpr uint32_t index_chunk = get_compile_time_arg_val(3);
    constexpr uint32_t slot = get_compile_time_arg_val(4);
    constexpr uint32_t stage = get_compile_time_arg_val(5);
    constexpr auto src_args = TensorAccessorArgs<6>();
    constexpr uint32_t SRC_NA = TensorAccessorArgs<6>::num_compile_time_args();
    constexpr auto index_args = TensorAccessorArgs<6 + SRC_NA>();
    constexpr uint32_t IDX_NA = TensorAccessorArgs<6 + SRC_NA>::num_compile_time_args();
    constexpr auto dst_args = TensorAccessorArgs<6 + SRC_NA + IDX_NA>();
    constexpr uint32_t tile_bytes = 1024 * esize;
    const auto src_acc = TensorAccessor(src_args, rows_addr, tile_bytes);
    const auto index_acc = TensorAccessor(index_args, index_addr, index_bytes);
    const auto dst_acc = TensorAccessor(dst_args, dst_addr, tile_bytes);

    // A face row is read from the NOC_DRAM_READ_ALIGNMENT_BYTES boundary at or below it (the operands are DRAM interleaved, so
    // a page starts on one, and a face row sits at a multiple of its own size in the page, so the read ends inside it); a slot
    // holds that read, and a staging slot a face row at any NOC_DRAM_WRITE_ALIGNMENT_BYTES offset.
    constexpr uint32_t face_bytes = face_row * esize;
    constexpr uint32_t read_align = NOC_DRAM_READ_ALIGNMENT_BYTES;
    constexpr uint32_t write_align = NOC_DRAM_WRITE_ALIGNMENT_BYTES;
    static_assert(slot >= face_bytes && slot % read_align == 0, "a source slot must hold a face row in whole DRAM read units");
    static_assert(stage >= write_align + face_bytes && stage % write_align == 0,
                  "a staging slot must hold a face row behind write-alignment slack");
    const uint32_t l1_slots = get_write_ptr(0);
    const uint32_t l1_index = get_write_ptr(1);
    const uint32_t l1_stage = get_write_ptr(2);
    tt_l1_ptr uint32_t* records = reinterpret_cast<tt_l1_ptr uint32_t*>(get_write_ptr(3));
    volatile tt_l1_ptr uint32_t* index = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_index);

    uint32_t slots = 0, queued = 0;
    uint64_t slot_unit = ~uint64_t(0);   // the source face row the newest slot holds
    uint32_t slot_l1 = 0;
    const auto flush = [&]() {
        noc_async_read_barrier();
        for (uint32_t i = 0; i < queued; i++) {
            const tt_l1_ptr uint32_t* rec = records + i * record_words;
            uint32_t from = rec[0];
            const uint32_t bytes = rec[1];
            const uint64_t to = (uint64_t(rec[3]) << 32) | rec[2];
            const uint32_t at = uint32_t(to) & (write_align - 1);
            if ((from & (write_align - 1)) != at) {
                const uint32_t staged = l1_stage + i * stage + at;
                if constexpr (esize == 2) {
                    volatile tt_l1_ptr uint16_t* in = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(from);
                    volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(staged);
                    for (uint32_t v = 0; v < bytes / 2; v++) {
                        out[v] = in[v];
                    }
                } else {
                    volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from);
                    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staged);
                    for (uint32_t v = 0; v < bytes / 4; v++) {
                        out[v] = in[v];
                    }
                }
                from = staged;
            }
            noc_async_write(from, to, bytes);
        }
        noc_async_writes_flushed();
        slots = 0;
        queued = 0;
        slot_unit = ~uint64_t(0);
    };

    const uint32_t blocks = (width + block - 1) / block;
    uint32_t index_page = ~0u, index_begin = 0, index_count = 0;
    for (uint32_t item = first; item < last; item++) {
        const uint32_t q = item / blocks;
        const uint32_t begin = (item - q * blocks) * block;
        const uint32_t plane = q / n;
        const uint32_t i1 = q - plane * n;
        const uint32_t i3 = plane / planes2;
        const uint32_t i2 = plane - i3 * planes2;
        const uint32_t page = (i3 % index_planes) * index_rows + i2 % index_rows;
        if (page != index_page || i1 < index_begin || i1 >= index_begin + index_count) {
            // From a 16-value (64 B) boundary: the DRAM read unit of either architecture.
            index_page = page;
            index_begin = i1 & ~uint32_t(15);
            index_count = n - index_begin < index_chunk ? n - index_begin : index_chunk;
            noc_async_read(index_acc.get_noc_addr(page, index_begin * 4), l1_index, index_count * 4);
            noc_async_read_barrier();
        }
        const uint32_t r = index[i1 - index_begin];
        if (r >= view_rows) {
            continue;
        }
        uint32_t left = width - begin < block ? width - begin : block;
        dst.seek(offset + r * stride1 + i2 * stride2 + i3 * stride3 + begin);
        src.seek(q * width + begin);
        while (left > 0) {
            const uint32_t d_run = dst.run(), s_run = src.run();
            uint32_t len = d_run < s_run ? d_run : s_run;
            len = len < left ? len : left;
            const uint32_t s_at = src.in_tile();
            const uint64_t unit = src_acc.get_noc_addr(src.page(), (s_at & ~(face_row - 1)) * esize);
            if (queued == batch) {   // a segment takes at most one new slot, so the records bound the slots too
                flush();
            }
            if (unit != slot_unit) {
                slot_l1 = l1_slots + slots++ * slot;
                noc_async_read(unit & ~uint64_t(read_align - 1), slot_l1, slot);
                slot_unit = unit;
            }
            const uint64_t to = dst_acc.get_noc_addr(dst.page(), dst.in_tile() * esize);
            tt_l1_ptr uint32_t* rec = records + queued++ * record_words;
            rec[0] = slot_l1 + uint32_t(unit & (read_align - 1)) + (s_at & (face_row - 1)) * esize;
            rec[1] = len * esize;
            rec[2] = uint32_t(to);
            rec[3] = uint32_t(to >> 32);
            dst.advance(len);
            src.advance(len);
            left -= len;
        }
    }
    flush();
    noc_async_write_barrier();
}
