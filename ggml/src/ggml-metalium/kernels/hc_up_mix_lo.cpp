// SPDX-License-Identifier: MIT

#include <cstdint>

// lo of the hc_up_mix program (hc_up_mix.cpp) into circular buffer 0 of every core, one tile row (k_tiles tiles) at a
// time. Every core reserves the row's slot and tells the sender (ready semaphore +1), then waits for the row's valid flag.
// The sender (the grid's first core, a receiver too) reads the row from DRAM into its own slot, waits until every core is
// ready, multicasts the row to the same slot of every core of the grid and then the flag, linked behind the data. All
// cores push the same rows in the same order, so a slot has one address on every core.
// Named compile args: rows, k_tiles, tile_bytes, cores, ready_sem, valid_sem, sender_x, sender_y, last_x, last_y (the
// grid's first and last cores, NoC 0 coordinates). Compile args: lo's accessor. Runtime args: lo's address, is_sender.

void kernel_main() {
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr uint32_t cores = get_named_compile_time_arg_val("cores");
    constexpr uint32_t sender_x = get_named_compile_time_arg_val("sender_x");
    constexpr uint32_t sender_y = get_named_compile_time_arg_val("sender_y");
    constexpr uint32_t last_x = get_named_compile_time_arg_val("last_x");
    constexpr uint32_t last_y = get_named_compile_time_arg_val("last_y");
    constexpr auto lo_args = TensorAccessorArgs<0>();
    const auto lo = TensorAccessor(lo_args, get_arg_val<uint32_t>(0), tile_bytes);
    const bool sender = get_arg_val<uint32_t>(1) == 1;
    constexpr uint32_t cb_lo = 0;
    constexpr uint32_t row_bytes = k_tiles * tile_bytes;

    const uint32_t ready_addr = get_semaphore(get_named_compile_time_arg_val("ready_sem"));
    const uint32_t valid_addr = get_semaphore(get_named_compile_time_arg_val("valid_sem"));
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    const uint64_t sender_ready = get_noc_addr(sender_x, sender_y, ready_addr);
    const uint64_t valid_mcast = get_noc_multicast_addr(sender_x, sender_y, last_x, last_y, valid_addr);

    for (uint32_t a = 0; a < rows; ++a) {
        cb_reserve_back(cb_lo, k_tiles);
        const uint32_t slot = get_write_ptr(cb_lo);
        noc_semaphore_set(valid, 0);
        if (sender) {
            for (uint32_t k = 0; k < k_tiles; ++k) {
                noc_async_read_page(a * k_tiles + k, lo, slot + k * tile_bytes);
            }
            noc_async_read_barrier();
            // the other cores' slots are free (the sender's own is: it reserved it above)
            noc_semaphore_wait(ready, cores - 1);
            noc_semaphore_set(ready, 0);
            noc_async_write_multicast_loopback_src(slot, get_noc_multicast_addr(sender_x, sender_y, last_x, last_y, slot),
                                                   row_bytes, cores, true);
            noc_semaphore_set(valid, 1);
            noc_semaphore_set_multicast_loopback_src(valid_addr, valid_mcast, cores);
            noc_async_write_barrier();
        } else {
            noc_semaphore_inc(sender_ready, 1);
            noc_semaphore_wait(valid, 1);
        }
        cb_push_back(cb_lo, k_tiles);
    }
}
