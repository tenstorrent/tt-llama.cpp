// SPDX-License-Identifier: MIT

#include <cstdint>

// The writer of the fused GDN layer's token loop (gdn_step_fused.cpp at tokens > 1; kernels/gdn_step_fused_writer.cpp
// is the one-token reference). Per token t, in the compute's order: per unit, where state_rows[t] is a row, its new
// state tiles into that row of state_out; after a head's last unit here, this core's sum of squares of token t into its
// slot in the mailbox of every core of the head; then every unit's gated output of token t, row h of the output's token
// t [value_heads, head_width] (rows past H_v of the last head's tile zero). Last, the windows the reader built: window
// i of each block is written back to row window_rows[i] of window_out, the q / k blocks once every reader of the old
// window has read it.
// Compile args: named (below), then the TensorAccessorArgs of the output, the conv store, the state store, window_out and
// state_out. Runtime args: the first three addresses, the conv row, the state row, the first unit, one past the last, the
// window reads to wait for, per value head slot of the core its cores, this core's slot among them, and per core of the
// head its NoC x, y and the head's slot there; then window_out's and state_out's addresses, state_rows[tokens],
// window_tokens[windows] and window_rows[windows].

namespace {

constexpr uint32_t cb_state_out = 16, cb_out = 17, cb_partial = 21, cb_region = 25, cb_mailbox = 29, cb_reader_region = 30;
constexpr uint32_t cb_window = 31;
constexpr uint32_t tile_bytes = 4096;
constexpr uint32_t face_bytes = 1024;
constexpr uint32_t face_row_bytes = 64;
constexpr uint32_t block_bytes = 64;
constexpr uint32_t window_bytes = 3 * 32 * 4;
constexpr uint32_t none = 0xffffffff;

constexpr uint32_t face_row(uint32_t r) { return (r / 16) * 2 * face_bytes + (r % 16) * face_row_bytes; }

constexpr uint32_t align_up(uint32_t addr, uint32_t alignment) { return (addr + alignment - 1) & ~(alignment - 1); }

}  // namespace

void kernel_main() {
    constexpr uint32_t head_width = get_named_compile_time_arg_val("head_width");
    constexpr uint32_t k_blocks = head_width / 32;
    constexpr uint32_t values_per_tile = 32 / k_blocks;
    constexpr uint32_t value_heads = get_named_compile_time_arg_val("value_heads");
    constexpr uint32_t head_tiles = (value_heads + 31) / 32;   // the output's tile rows per token
    constexpr uint32_t store_pages = get_named_compile_time_arg_val("store_pages");
    constexpr uint32_t key_heads = get_named_compile_time_arg_val("key_heads");
    constexpr uint32_t heads_max = get_named_compile_time_arg_val("heads_max");
    constexpr uint32_t conv_pages = get_named_compile_time_arg_val("conv_pages");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t windows = get_named_compile_time_arg_val("windows");
    // the reader's scratch (kernels/gdn_layer_loop_reader.cpp)
    constexpr uint32_t channel_block_bytes = 2 * block_bytes * tokens + 2 * face_bytes + 6 * block_bytes;
    constexpr uint32_t gate_blocks = 2 * tokens + 2;
    constexpr uint32_t head_bytes = gate_blocks * block_bytes + 2 * k_blocks * (channel_block_bytes + windows * window_bytes);
    constexpr uint32_t unit_bytes = channel_block_bytes + gate_blocks * block_bytes + windows * window_bytes;

    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto conv_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<conv_args.next_compile_time_args_offset()>();
    constexpr auto window_out_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto state_out_args = TensorAccessorArgs<window_out_args.next_compile_time_args_offset()>();
    const auto out_acc = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t unit_first = get_arg_val<uint32_t>(5);
    const uint32_t unit_last = get_arg_val<uint32_t>(6);
    const uint32_t window_reads = get_arg_val<uint32_t>(7);
    auto head_arg = [](uint32_t j, uint32_t field) { return get_arg_val<uint32_t>(8 + j * (2 + 3 * k_blocks) + field); };
    constexpr uint32_t rows_arg = 8 + heads_max * (2 + 3 * k_blocks);
    const auto window_acc = TensorAccessor(window_out_args, get_arg_val<uint32_t>(rows_arg), tile_bytes);
    const auto state_acc = TensorAccessor(state_out_args, get_arg_val<uint32_t>(rows_arg + 1), tile_bytes);
    auto state_row = [](uint32_t t) { return get_arg_val<uint32_t>(rows_arg + 2 + t); };
    auto window_row = [](uint32_t i) { return get_arg_val<uint32_t>(rows_arg + 2 + tokens + windows + i); };
    const uint32_t mailbox = get_write_ptr(cb_mailbox);
    const uint32_t gate_sem = get_named_compile_time_arg_val("gate_sem");
    const uint32_t head_first = unit_first / k_blocks;

    // The region: an output row and a zero row, then a unit's store pages (64 B aligned).
    const uint32_t rows = get_write_ptr(cb_region), zeros = rows + face_row(1);
    const uint32_t pages = align_up(rows + tile_bytes, face_row_bytes);
    const uint64_t zero_source = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t done = 0; done < tile_bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(zero_source, rows + done, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    // o of token t arrives as column 0 of its tile: value v0 + r in row r.
    auto write_output = [&](uint32_t unit, uint32_t t) {
        cb_wait_front(cb_out, 1);
        volatile tt_l1_ptr uint32_t * o = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_read_ptr(cb_out));
        noc_async_write_barrier();   // the previous row has left
        volatile tt_l1_ptr uint32_t * row = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(rows);
        for (uint32_t c = 0; c < 32; ++c) {
            row[(c / 16) * (face_bytes / 4) + c % 16] = o[face_row(c) / 4];
        }
        cb_pop_front(cb_out, 1);
        const uint32_t head = unit / k_blocks;
        const uint32_t page = (t * head_tiles + head / 32) * k_blocks + unit % k_blocks;
        noc_async_write(rows, out_acc.get_noc_addr(page, face_row(head % 32)), face_row_bytes);
        noc_async_write(rows + face_bytes, out_acc.get_noc_addr(page, face_row(head % 32) + face_bytes), face_row_bytes);
        if (head == value_heads - 1) {
            for (uint32_t r = head % 32 + 1; r < 32; ++r) {
                noc_async_write(zeros, out_acc.get_noc_addr(page, face_row(r)), face_row_bytes);
                noc_async_write(zeros + face_bytes, out_acc.get_noc_addr(page, face_row(r) + face_bytes), face_row_bytes);
            }
        }
    };

    for (uint32_t t = 0; t < tokens; ++t) {
        const uint32_t target = state_row(t);
        for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
            if (target != none) {
                noc_async_writes_flushed();   // the previous unit's pages have left L1
                for (uint32_t b = 0; b < k_blocks; ++b) {
                    cb_wait_front(cb_state_out, 1);
                    const uint32_t tile = get_read_ptr(cb_state_out);
                    noc_async_read_one_packet_set_state(get_noc_addr(tile), face_row_bytes);
                    for (uint32_t r = 0; r < 32; ++r) {
                        const uint32_t to = pages + (r / values_per_tile) * tile_bytes + face_row((r % values_per_tile) * k_blocks + b);
                        noc_async_read_one_packet_with_state(tile + face_row(r), to);
                        noc_async_read_one_packet_with_state(tile + face_row(r) + face_bytes, to + face_bytes);
                    }
                    noc_async_read_barrier();
                    cb_pop_front(cb_state_out, 1);
                }
                for (uint32_t i = 0; i < k_blocks; ++i) {
                    noc_async_write(pages + i * tile_bytes, state_acc.get_noc_addr(target * store_pages + unit * k_blocks + i), tile_bytes);
                }
            }
            // after the head's last unit here: this core's sum of squares to token t's slot in every core of the head
            if (unit + 1 == unit_last || (unit + 1) / k_blocks != unit / k_blocks) {
                const uint32_t j = unit / k_blocks - head_first, cores = head_arg(j, 0), slot = head_arg(j, 1);
                cb_wait_front(cb_partial, 1);
                const uint32_t partial = get_read_ptr(cb_partial);
                for (uint32_t c = 0; c < cores; ++c) {
                    const uint32_t x = head_arg(j, 2 + 3 * c), y = head_arg(j, 3 + 3 * c), there = head_arg(j, 4 + 3 * c);
                    noc_async_write(partial, get_noc_addr(x, y, mailbox + ((t * heads_max + there) * k_blocks + slot) * block_bytes), 16);
                }
                noc_async_write_barrier();
                for (uint32_t c = 0; c < cores; ++c) {
                    const uint32_t x = head_arg(j, 2 + 3 * c), y = head_arg(j, 3 + 3 * c), there = head_arg(j, 4 + 3 * c);
                    noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(gate_sem + there)), 1);
                }
                cb_pop_front(cb_partial, 1);
            }
        }
        for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
            write_output(unit, t);
        }
    }

    // The windows: a block's 3 fold rows (two 64 B face rows each) to their place in row `row` of window_out.
    const uint32_t scratch = align_up(get_write_ptr(cb_reader_region), block_bytes) + (unit_last - unit_first) * k_blocks * tile_bytes;
    auto write_window = [&](uint32_t window, uint32_t channel, uint32_t row) {
        for (uint32_t f = 0; f < 3; ++f) {
            const uint32_t fold = 3 * (channel / 32) + f;
            const uint32_t page = row * conv_pages + fold / 32, at = face_row(fold % 32);
            noc_async_write(window + f * 128, window_acc.get_noc_addr(page, at), face_row_bytes);
            noc_async_write(window + f * 128 + face_row_bytes, window_acc.get_noc_addr(page, at + face_bytes), face_row_bytes);
        }
    };
    cb_wait_front(cb_window, 1);
    for (uint32_t k = 0; k < windows; ++k) {
        for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
            const uint32_t section = scratch + heads_max * head_bytes + (unit - unit_first) * unit_bytes;
            write_window(section + channel_block_bytes + gate_blocks * block_bytes + k * window_bytes,
                         2 * key_heads * head_width + unit * 32, window_row(k));
        }
    }
    volatile tt_l1_ptr uint32_t * read_by_all = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(
        get_semaphore(get_named_compile_time_arg_val("window_sem")));
    noc_semaphore_wait(read_by_all, window_reads);
    noc_semaphore_set(read_by_all, 0);
    for (uint32_t h = head_first; h < key_heads && h * k_blocks < unit_last; ++h) {
        if (h * k_blocks < unit_first) {
            continue;
        }
        const uint32_t windows_at = scratch + (h - head_first) * head_bytes + gate_blocks * block_bytes + 2 * k_blocks * channel_block_bytes;
        for (uint32_t i = 0; i < 2 * k_blocks; ++i) {
            for (uint32_t k = 0; k < windows; ++k) {
                write_window(windows_at + (i * windows + k) * window_bytes,
                             (i < k_blocks ? 0 : key_heads * head_width) + h * head_width + (i % k_blocks) * 32, window_row(k));
            }
        }
    }
    cb_pop_front(cb_window, 1);
    noc_async_atomic_barrier();
    noc_async_write_barrier();
}
