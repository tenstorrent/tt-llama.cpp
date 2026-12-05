// SPDX-License-Identifier: MIT

#include <cstdint>
// Copies the WKV7 region-2 final state directly into the row-folded state cache. Handles only the S==H==64, G==1 case,
// where each head contributes one source row and the data copies face-for-face.
//   Source: wkv_output [1,1,T+S,C], TILE bf16, C = S*H = 4096; head h, state (i,j) at row T + h, col i*64 + j.
//   Dest: folded cache [1,1,C*S/32,32], TILE bf16; head h, state (i,j) at row h*128 + 2*i + j/32, col j%32.
//   Source row (T+h), cols [g*32, g*32+32) maps to folded row (h*ng + g), cols [0,32), so each head's source row becomes a
//   [128,32] folded block and only 32-byte face rows move.
// A tile is four 16x16 faces at byte offsets 0, 512, 1024, 1536; logical row r occupies face rows at (r/16)*1024 +
// (r%16)*32 and +512.
// Runtime args: 0 T (region-2 row offset), 1 H (heads), 2 ng (32-column groups per head), 3 src_addr, 4 dst_addr,
// 5 inst_start (first head of this core), 6 inst_end (one past the last).
// Compile args: src TensorAccessorArgs, then dst TensorAccessorArgs.

namespace {
// A NoC DRAM read takes its source and L1 destination at one offset mod NOC_DRAM_READ_ALIGNMENT_BYTES, so each face
// row is read with its enclosing aligned unit into a relay slot of that size and written out from where it landed.
constexpr uint32_t c_slot = NOC_DRAM_READ_ALIGNMENT_BYTES > 32 ? NOC_DRAM_READ_ALIGNMENT_BYTES : 32;
}  // namespace

void kernel_main() {
    uint32_t T          = get_arg_val<uint32_t>(0);
    uint32_t H          = get_arg_val<uint32_t>(1);
    uint32_t ng         = get_arg_val<uint32_t>(2);
    uint32_t src_addr   = get_arg_val<uint32_t>(3);
    uint32_t dst_addr   = get_arg_val<uint32_t>(4);
    uint32_t inst_start = get_arg_val<uint32_t>(5);
    uint32_t inst_end   = get_arg_val<uint32_t>(6);
    (void)H;

    const uint32_t tb = get_tile_size(0);   // bf16 32x32 = 2048B (src/dst page size)
    constexpr uint32_t SRC_NA = TensorAccessorArgs<0>::num_compile_time_args();
    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<SRC_NA>();
    const auto src_acc = TensorAccessor(src_args, src_addr, tb);
    const auto dst_acc = TensorAccessor(dst_args, dst_addr, tb);

    // L1 relay scratch (CB 0, DRAM-aligned): one head = ng groups * 2 faces * c_slot.
    const uint32_t l1 = get_write_ptr(0);
    const uint32_t dtiles = ng / 32;        // dest folded tiles per head

    for (uint32_t h = inst_start; h < inst_end; h++) {
        const uint32_t R   = T + h;
        const uint32_t sr  = R % 32;
        const uint32_t str = R / 32;
        const uint32_t so  = (sr / 16) * 1024 + (sr % 16) * 32;  // src face (sr/16, 0); face 1 at + 512

        // Read this head's whole source row (all ng col-tiles, both faces) into L1: face f of group g in slot
        // 2g + f, at its source offset within the aligned unit.
        for (uint32_t g = 0; g < ng; g++) {
            for (uint32_t f = 0; f < 2; f++) {
                const uint64_t src = src_acc.get_noc_addr(str * ng + g, so + f * 512);
                noc_async_read(src & ~uint64_t(c_slot - 1), l1 + (2 * g + f) * c_slot, c_slot);
            }
        }
        noc_async_read_barrier();

        // Write each group verbatim to its folded row (head h -> tiles [4h, 4h+dtiles)).
        for (uint32_t g = 0; g < ng; g++) {
            const uint32_t dst_page = h * dtiles + g / 32;
            const uint32_t srd = g % 32;
            const uint32_t dof = (srd / 16) * 1024 + (srd % 16) * 32;
            for (uint32_t f = 0; f < 2; f++) {
                const uint64_t src = src_acc.get_noc_addr(str * ng + g, so + f * 512);
                const uint32_t at  = l1 + (2 * g + f) * c_slot + uint32_t(src & (c_slot - 1));
                noc_async_write(at, dst_acc.get_noc_addr(dst_page, dof + f * 512), 32);
            }
        }
        noc_async_write_barrier();
    }
}
