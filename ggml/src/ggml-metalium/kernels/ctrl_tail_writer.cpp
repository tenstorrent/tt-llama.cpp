// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"

// Writer of the ctrl_tail program (ctrl_tail.cpp): this core's output tiles first .. first + count - 1.
// Named compile args: o_bytes. Compile args: the output accessor. Runtime args: its address, first, count.

void kernel_main() {
    constexpr uint32_t o_bytes = get_named_compile_time_arg_val("o_bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), o_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1), count = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16;
    DeviceZoneScopedN("CT-W-all");
    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(cb_out, 1);
        noc_async_write_page(first + i, out, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
