// SPDX-License-Identifier: MIT

#include <cstdint>

// The writer of an elementwise chain (eltwise_chain.cpp): output tiles [first, first + count) from CB 16.
// Named compile args: page. Compile args: the output's TensorAccessorArgs. Runtime args: its address, first, count.

void kernel_main() {
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t page = get_named_compile_time_arg_val("page");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), page);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    for (uint32_t t = first; t < first + count; ++t) {
        cb_wait_front(cb_out, 1);
        noc_async_write_page(t, out, get_read_ptr(cb_out));
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
