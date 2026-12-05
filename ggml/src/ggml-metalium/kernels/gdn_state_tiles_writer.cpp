// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the gdn_state_tiles program (gdn_prefill_io.cpp): output tile i of [first, last) to page dst_page + i, or for
// fold_to_kv (mode 0; the reader's groups (bh, v) of kt tiles) to the [BH, K, V] state's page (bh kt + k) vt + v.
// Named compile args: mode, kt, vt. Compile args: the destination accessor. Runtime args: its address, dst_page, first, last.

void kernel_main() {
    constexpr uint32_t tile_bytes = 4096;
    constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
    constexpr uint32_t kt = get_named_compile_time_arg_val("kt");
    constexpr uint32_t vt = get_named_compile_time_arg_val("vt");
    constexpr auto dst_args = TensorAccessorArgs<0>();
    const auto dst = TensorAccessor(dst_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t dst_page = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t last = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_out = 16;

    for (uint32_t i = first; i < last; ++i) {
        cb_wait_front(cb_out, 1);
        const uint32_t g = i / kt, page = mode == 0 ? ((g / vt) * kt + i % kt) * vt + g % vt : i;
        noc_async_write(get_read_ptr(cb_out), dst.get_noc_addr(dst_page + page, 0), tile_bytes);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
