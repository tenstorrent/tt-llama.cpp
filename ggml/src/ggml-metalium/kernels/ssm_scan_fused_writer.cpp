// SPDX-License-Identifier: MIT

#include <cstdint>

// The writer of the fused SSM_SCAN program (ssm_scan_fused.cpp). Per sequence b, token t and 32-channel unit of this core:
// the unit's new state tiles at a token whose state is a snapshot (slot s = T - 1 - t below K), then its y column.
//   store form: one sequence, one snapshot: the last token's state tiles go whole to the same pages of the store's
//     destination row (in place); the output is y alone, [1, 1, T, d_inner]. Row t of a unit's y tile is token t; the
//     tiles are written whole after the last token (rows T .. 31 zero).
//   plain form: the output is y then the snapshots, [1, 1, T B + K B d_state, d_inner]: y of (b, t) is row b T + t; row r
//     of state tile i (channel 32 u + r, d_state block i) of slot s is 32 consecutive values of the d_state rows of (s, b)
//     from T B + (s B + b) d_state, written as two 16-value face rows.
// Every write is whole 64 B face rows or tiles, and no core writes another's bytes.
// Compile args: named (below), then the TensorAccessorArgs of the output and of the state.
// Runtime args: the output's address, the state's, the store's destination row, the first unit, one past the last.

namespace {

constexpr uint32_t cb_state_out = 16, cb_y = 17;
constexpr uint32_t cb_y_rows = 26;                    // plain L1 scratch, never pushed
constexpr uint32_t tile_bytes = 4096;                 // a FLOAT32 tile
constexpr uint32_t face_row_bytes = 64;               // 16 FLOAT32 values
constexpr uint32_t face_bytes = 1024;

// The byte offset of row r's face row of columns 0 .. 15 in a FLOAT32 tile; columns 16 .. 31 are one face later.
constexpr uint32_t face_row(uint32_t r) { return (r / 16) * 2 * face_bytes + (r % 16) * face_row_bytes; }

}  // namespace

void kernel_main() {
    constexpr uint32_t d_state = get_named_compile_time_arg_val("d_state");
    constexpr uint32_t d_inner = get_named_compile_time_arg_val("d_inner");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t seqs = get_named_compile_time_arg_val("seqs");
    constexpr uint32_t snapshots = get_named_compile_time_arg_val("snapshots");
    constexpr uint32_t tiles_per_unit = d_state / 32;
    constexpr uint32_t units_per_row = d_inner / 32;
    constexpr bool plain = get_named_compile_time_arg_val("state_plain") == 1;

    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto state_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out_acc = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const auto state_acc = TensorAccessor(state_args, get_arg_val<uint32_t>(1), tile_bytes);
    const uint32_t store_row = get_arg_val<uint32_t>(2);
    const uint32_t unit_first = get_arg_val<uint32_t>(3);
    const uint32_t unit_last = get_arg_val<uint32_t>(4);

    // The y rows: one tile of row 0 in the plain form, a tile per unit in the store form; the rows not written stay zero.
    const uint32_t y_rows = get_write_ptr(cb_y_rows);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t done = 0; done < (plain ? 1 : unit_last - unit_first) * tile_bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, y_rows + done, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    for (uint32_t b = 0; b < seqs; ++b) {
        for (uint32_t t = 0; t < tokens; ++t) {
            const uint32_t slot = tokens - 1 - t;
            const uint32_t state_tiles = slot < snapshots ? tiles_per_unit : 0;
            for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
                for (uint32_t i = 0; i < state_tiles; ++i) {
                    cb_wait_front(cb_state_out, 1);
                    const uint32_t tile = get_read_ptr(cb_state_out);
                    if constexpr (plain) {
                        for (uint32_t r = 0; r < 32; ++r) {
                            const uint32_t first = (unit * 32 + r) * d_state + i * 32;   // the row's first value in the state's flat order
                            const uint32_t out_row = tokens * seqs + (slot * seqs + b) * d_state + first / d_inner;
                            const uint32_t page = (out_row / 32) * units_per_row + (first % d_inner) / 32;
                            noc_async_write(tile + face_row(r), out_acc.get_noc_addr(page, face_row(out_row % 32)), face_row_bytes);
                            noc_async_write(tile + face_row(r) + face_bytes, out_acc.get_noc_addr(page, face_row(out_row % 32) + face_bytes),
                                            face_row_bytes);
                        }
                    } else {
                        noc_async_write(tile, state_acc.get_noc_addr((store_row * units_per_row + unit) * tiles_per_unit + i, 0), tile_bytes);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_state_out, 1);
                }

                // y arrives as column 0 of its tile: channel c in row c.
                cb_wait_front(cb_y, 1);
                volatile tt_l1_ptr uint32_t * y = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_read_ptr(cb_y));
                if constexpr (plain) {
                    noc_async_write_barrier();   // the previous y row has left
                    volatile tt_l1_ptr uint32_t * row = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(y_rows);
                    for (uint32_t c = 0; c < 32; ++c) {
                        row[(c / 16) * (face_bytes / 4) + c % 16] = y[face_row(c) / 4];
                    }
                    cb_pop_front(cb_y, 1);
                    const uint32_t out_row = b * tokens + t;
                    const uint32_t page = (out_row / 32) * units_per_row + unit;
                    noc_async_write(y_rows, out_acc.get_noc_addr(page, face_row(out_row % 32)), face_row_bytes);
                    noc_async_write(y_rows + face_bytes, out_acc.get_noc_addr(page, face_row(out_row % 32) + face_bytes), face_row_bytes);
                } else {
                    volatile tt_l1_ptr uint32_t * rows =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t *>(y_rows + (unit - unit_first) * tile_bytes);
                    for (uint32_t c = 0; c < 32; ++c) {
                        rows[(face_row(t) + (c / 16) * face_bytes) / 4 + c % 16] = y[face_row(c) / 4];
                    }
                    cb_pop_front(cb_y, 1);
                }
            }
        }
    }
    if constexpr (!plain) {
        for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
            noc_async_write(y_rows + (unit - unit_first) * tile_bytes, out_acc.get_noc_addr(unit, 0), tile_bytes);
        }
    }
    noc_async_write_barrier();
}
