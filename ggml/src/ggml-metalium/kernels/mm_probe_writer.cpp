// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the mm_probe program (mm_probe.cpp): the output tile. Named compile args: bytes.

void kernel_main() {
    constexpr uint32_t bytes = get_named_compile_time_arg_val("bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), bytes);
    cb_wait_front(16, 1);
    noc_async_write_page(0, out, get_read_ptr(16));
    noc_async_write_barrier();
    cb_pop_front(16, 1);
}
