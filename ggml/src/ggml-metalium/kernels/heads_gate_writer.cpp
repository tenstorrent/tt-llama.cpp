// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the heads_gate program (heads_gate.cpp): this core's output tiles first .. first + count - 1.
// Named compile args: bytes. Compile args: the output accessor. Runtime args: its address, first, count.

void kernel_main() {
    constexpr uint32_t bytes = get_named_compile_time_arg_val("bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), bytes);
    const uint32_t first = get_arg_val<uint32_t>(1), count = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16;
    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(cb_out, 1);
        noc_async_write_page(first + i, out, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
