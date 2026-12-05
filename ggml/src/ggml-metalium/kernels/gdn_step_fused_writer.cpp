// SPDX-License-Identifier: MIT

#include <cstdint>

// The writer of the fused GDN step (gdn_step_fused.cpp). Per unit of this core: its S / 32 new state tiles, value-major
// (tile b holds k block b, value v0 + r in row r), are regathered face row by face row into S / 32 store pages in L1 from
// this core's own L1 (page i, row r holds value v0 + (32 i + r) / (S / 32) at k block r % (S / 32)), then each page is
// written back whole and in place (4 KiB, the bytes the reader read). Then its output column (value v0 + r in row r) goes
// out as the 32 values of row h of the output's tile column v0 / 32; the output is [1, 1, H_v, S], and the units of the
// last head also write zeros to their tile's rows past H_v. No core writes another's bytes.
// Compile args: named (below), then the TensorAccessorArgs of the output and of the store.
// Runtime args: the output's address, the store's, the store row, the first unit, one past the last.
//
// The layer form (GDN_LAYER) writes the state the same way. A unit's output column is its gated output, which needs the
// head's sums of squares: after a head's last unit here, the writer puts this core's sum (the compute's tile (0, 0)) into
// this core's mailbox slot on every core of the head and counts it there. Last, it writes back the conv store's new
// windows the reader built (each unit's v block, and the q / k blocks of key head h where this core holds unit 0 of
// value head h < H_k) once every other reader of those windows has read them.
// Compile args: named (below), then the TensorAccessorArgs of the output, the conv store and the state store. Runtime
// args: their addresses, the conv row, the state row, the first unit, one past the last, the window reads to wait for,
// per value head slot of the core its cores and this core's slot among them, and per core of the head its NoC x, y and
// the head's slot there. With GDN_ROWS_OUT, then the address and row the new windows go to and the address and row the
// new state goes to (the stores above are then read only).

namespace {

constexpr uint32_t cb_state_out = 16, cb_out = 17;
constexpr uint32_t cb_rows = 26;                      // plain L1 scratch: an output row, then a zero row
#ifndef GDN_LAYER
constexpr uint32_t cb_pages = 29;                     // plain L1 scratch: a unit's store pages
#else
constexpr uint32_t cb_pages = 25;
#endif
constexpr uint32_t tile_bytes = 4096;                 // a FLOAT32 tile
constexpr uint32_t face_bytes = 1024;
constexpr uint32_t face_row_bytes = 64;               // 16 FLOAT32 values

// The byte offset of row r's face row of columns 0 .. 15 in a FLOAT32 tile; columns 16 .. 31 are one face later.
constexpr uint32_t face_row(uint32_t r) { return (r / 16) * 2 * face_bytes + (r % 16) * face_row_bytes; }

constexpr uint32_t align_up(uint32_t addr, uint32_t alignment) { return (addr + alignment - 1) & ~(alignment - 1); }

#ifdef GDN_LAYER
constexpr uint32_t cb_partial = 21, cb_mailbox = 29, cb_scratch = 30, cb_window = 31;   // the last three never pushed
constexpr uint32_t block_bytes = 64;                  // a mailbox slot
// the reader's scratch (kernels/gdn_step_fused_reader.cpp): a channel block, a block's new window
constexpr uint32_t channel_block_bytes = 2 * block_bytes + 2 * face_bytes + 6 * block_bytes;
constexpr uint32_t window_bytes = 3 * 32 * 4;
#endif

}  // namespace

void kernel_main() {
    constexpr uint32_t head_width = get_named_compile_time_arg_val("head_width");
    constexpr uint32_t k_blocks = head_width / 32;
    constexpr uint32_t values_per_tile = 32 / k_blocks;   // of the store's row fold
    constexpr uint32_t value_heads = get_named_compile_time_arg_val("value_heads");
    constexpr uint32_t store_pages = get_named_compile_time_arg_val("store_pages");   // the pages of one store row

#ifndef GDN_LAYER
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto state_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out_acc = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const auto state_acc = TensorAccessor(state_args, get_arg_val<uint32_t>(1), tile_bytes);
    const uint32_t store_row = get_arg_val<uint32_t>(2);
    const uint32_t unit_first = get_arg_val<uint32_t>(3);
    const uint32_t unit_last = get_arg_val<uint32_t>(4);
#else
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto conv_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<conv_args.next_compile_time_args_offset()>();
    const auto out_acc = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const auto conv_acc = TensorAccessor(conv_args, get_arg_val<uint32_t>(1), tile_bytes);
    const auto state_acc = TensorAccessor(state_args, get_arg_val<uint32_t>(2), tile_bytes);
    const uint32_t conv_row = get_arg_val<uint32_t>(3);
    const uint32_t store_row = get_arg_val<uint32_t>(4);
    const uint32_t unit_first = get_arg_val<uint32_t>(5);
    const uint32_t unit_last = get_arg_val<uint32_t>(6);
    const uint32_t window_reads = get_arg_val<uint32_t>(7);
    // per head slot j: its cores, this core's slot, then per core its NoC x, y and the head's slot there
    auto head_arg = [](uint32_t j, uint32_t field) { return get_arg_val<uint32_t>(8 + j * (2 + 3 * k_blocks) + field); };
    constexpr uint32_t key_heads = get_named_compile_time_arg_val("key_heads");
    constexpr uint32_t heads_max = get_named_compile_time_arg_val("heads_max");
    constexpr uint32_t conv_pages = get_named_compile_time_arg_val("conv_pages");   // the pages of one conv store row
    constexpr uint32_t head_bytes = 4 * block_bytes + 2 * k_blocks * (channel_block_bytes + window_bytes);
    constexpr uint32_t unit_bytes = channel_block_bytes + 4 * block_bytes + window_bytes;
    const uint32_t mailbox = get_write_ptr(cb_mailbox);
    const uint32_t gate_sem = get_named_compile_time_arg_val("gate_sem");
    const uint32_t head_first = unit_first / k_blocks;
#ifdef GDN_ROWS_OUT
    // after the head slots: where the new window and state go
    constexpr uint32_t rows_out = 8 + heads_max * (2 + 3 * k_blocks);
    const auto window_acc = TensorAccessor(conv_args, get_arg_val<uint32_t>(rows_out), tile_bytes);
    const uint32_t window_row = get_arg_val<uint32_t>(rows_out + 1);
    const auto state_out_acc = TensorAccessor(state_args, get_arg_val<uint32_t>(rows_out + 2), tile_bytes);
    const uint32_t state_out_row = get_arg_val<uint32_t>(rows_out + 3);
#else
    const auto& window_acc = conv_acc;
    const uint32_t window_row = conv_row;
    const auto& state_out_acc = state_acc;
    const uint32_t state_out_row = store_row;
#endif
#endif

    const uint32_t rows = get_write_ptr(cb_rows), zeros = rows + face_row(1);
    const uint64_t zero_source = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t done = 0; done < tile_bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(zero_source, rows + done, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    // o arrives as column 0 of its tile: value v0 + r in row r.
    auto write_output = [&](uint32_t unit) {
        cb_wait_front(cb_out, 1);
        volatile tt_l1_ptr uint32_t * o = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_read_ptr(cb_out));
        noc_async_write_barrier();   // the previous unit's row has left (and the state pages written before it)
        volatile tt_l1_ptr uint32_t * row = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(rows);
        for (uint32_t c = 0; c < 32; ++c) {
            row[(c / 16) * (face_bytes / 4) + c % 16] = o[face_row(c) / 4];
        }
        cb_pop_front(cb_out, 1);
        const uint32_t head = unit / k_blocks;
        const uint32_t page = (head / 32) * k_blocks + unit % k_blocks;
        noc_async_write(rows, out_acc.get_noc_addr(page, face_row(head % 32)), face_row_bytes);
        noc_async_write(rows + face_bytes, out_acc.get_noc_addr(page, face_row(head % 32) + face_bytes), face_row_bytes);
        if (head == value_heads - 1) {
            for (uint32_t r = head % 32 + 1; r < 32; ++r) {
                noc_async_write(zeros, out_acc.get_noc_addr(page, face_row(r)), face_row_bytes);
                noc_async_write(zeros + face_bytes, out_acc.get_noc_addr(page, face_row(r) + face_bytes), face_row_bytes);
            }
        }
    };

    const uint32_t pages = align_up(get_write_ptr(cb_pages), face_row_bytes);
    for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
        noc_async_writes_flushed();   // the previous unit's pages have left L1
        for (uint32_t b = 0; b < k_blocks; ++b) {
            cb_wait_front(cb_state_out, 1);
            const uint32_t tile = get_read_ptr(cb_state_out);
            noc_async_read_one_packet_set_state(get_noc_addr(tile), face_row_bytes);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t target = pages + (r / values_per_tile) * tile_bytes + face_row((r % values_per_tile) * k_blocks + b);
                noc_async_read_one_packet_with_state(tile + face_row(r), target);
                noc_async_read_one_packet_with_state(tile + face_row(r) + face_bytes, target + face_bytes);
            }
            noc_async_read_barrier();
            cb_pop_front(cb_state_out, 1);
        }
        for (uint32_t i = 0; i < k_blocks; ++i) {
#ifndef GDN_LAYER
            const uint32_t page = store_row * store_pages + unit * k_blocks + i;
            noc_async_write(pages + i * tile_bytes, state_acc.get_noc_addr(page), tile_bytes);
#else
            const uint32_t page = state_out_row * store_pages + unit * k_blocks + i;
            noc_async_write(pages + i * tile_bytes, state_out_acc.get_noc_addr(page), tile_bytes);
#endif
        }
#ifndef GDN_LAYER
        write_output(unit);
#else
        // after the head's last unit here: this core's sum of squares to the mailbox of every core of the head
        if (unit + 1 == unit_last || (unit + 1) / k_blocks != unit / k_blocks) {
            const uint32_t j = unit / k_blocks - head_first, cores = head_arg(j, 0), slot = head_arg(j, 1);
            cb_wait_front(cb_partial, 1);
            const uint32_t partial = get_read_ptr(cb_partial);
            for (uint32_t c = 0; c < cores; ++c) {
                const uint32_t x = head_arg(j, 2 + 3 * c), y = head_arg(j, 3 + 3 * c), there = head_arg(j, 4 + 3 * c);
                noc_async_write(partial, get_noc_addr(x, y, mailbox + (there * k_blocks + slot) * block_bytes), 16);
            }
            noc_async_write_barrier();
            for (uint32_t c = 0; c < cores; ++c) {
                const uint32_t x = head_arg(j, 2 + 3 * c), y = head_arg(j, 3 + 3 * c), there = head_arg(j, 4 + 3 * c);
                noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(gate_sem + there)), 1);
            }
            cb_pop_front(cb_partial, 1);
        }
#endif
    }
#ifdef GDN_LAYER
    auto write_windows = [&]() {
        // The conv store's new windows: a block's 3 fold rows (two 64 B face rows each) back to their place in the row.
        const uint32_t scratch = get_write_ptr(cb_scratch);
        auto write_window = [&](uint32_t window, uint32_t channel) {
            for (uint32_t f = 0; f < 3; ++f) {
                const uint32_t fold = 3 * (channel / 32) + f;
                const uint32_t page = window_row * conv_pages + fold / 32, row = face_row(fold % 32);
                noc_async_write(window + f * 128, window_acc.get_noc_addr(page, row), face_row_bytes);
                noc_async_write(window + f * 128 + face_row_bytes, window_acc.get_noc_addr(page, row + face_bytes), face_row_bytes);
            }
        };
        cb_wait_front(cb_window, 1);
        for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
            const uint32_t section = scratch + heads_max * head_bytes + (unit - unit_first) * unit_bytes;
            write_window(section + channel_block_bytes + 4 * block_bytes, 2 * key_heads * head_width + unit * 32);
        }
        volatile tt_l1_ptr uint32_t * read_by_all = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(
            get_semaphore(get_named_compile_time_arg_val("window_sem")));
        noc_semaphore_wait(read_by_all, window_reads);
        noc_semaphore_set(read_by_all, 0);
        for (uint32_t h = head_first; h < key_heads && h * k_blocks < unit_last; ++h) {
            if (h * k_blocks < unit_first) {
                continue;
            }
            const uint32_t windows = scratch + (h - head_first) * head_bytes + 4 * block_bytes + 2 * k_blocks * channel_block_bytes;
            for (uint32_t i = 0; i < 2 * k_blocks; ++i) {
                write_window(windows + i * window_bytes, (i < k_blocks ? 0 : key_heads * head_width) + h * head_width + (i % k_blocks) * 32);
            }
        }
        cb_pop_front(cb_window, 1);
    };
#ifdef GDN_LEAN_TAIL
    write_windows();   // ahead of the outputs, which wait for the gate
#endif
    for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
        write_output(unit);
    }
#ifndef GDN_LEAN_TAIL
    write_windows();
#endif
    noc_async_atomic_barrier();
#endif
    noc_async_write_barrier();
}
