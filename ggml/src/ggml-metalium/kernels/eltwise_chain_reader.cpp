// SPDX-License-Identifier: MIT

#include <cstdint>

// The reader of an elementwise chain (eltwise_chain.cpp): for each output tile of [first, first + count), one tile of each
// input into its CB (input i in CB i), the input's tile at the same batch, tile row and tile column, or at 0 along an
// axis where the input is one tile (the compute broadcasts within the tile). Shapes are runtime arguments, so one binary
// serves every shape of a chain.
// Named compile args: inputs, in<i>_page. Compile args: six TensorAccessorArgs.
// Runtime args: six input addresses, first, count, out_ht, out_wt, then per input batch, ht, wt.

#define ELTWISE_CHAIN_INPUT(i, ARGS)                                                                          \
    if constexpr (inputs > i) {                                                                               \
        constexpr uint32_t page = get_named_compile_time_arg_val("in" #i "_page");                            \
        const uint32_t batch = get_arg_val<uint32_t>(10 + 3 * i);                                             \
        const uint32_t ht = get_arg_val<uint32_t>(11 + 3 * i);                                                \
        const uint32_t wt = get_arg_val<uint32_t>(12 + 3 * i);                                                \
        const auto acc = TensorAccessor(ARGS, get_arg_val<uint32_t>(i), page);                                \
        const uint32_t p = (batch == 1 ? 0 : b) * ht * wt + (ht == 1 ? 0 : r) * wt + (wt == 1 ? 0 : c);        \
        cb_reserve_back(i, 1);                                                                                \
        noc_async_read_page(p, acc, get_write_ptr(i));                                                        \
        noc_async_read_barrier();                                                                             \
        cb_push_back(i, 1);                                                                                   \
    }

void kernel_main() {
    constexpr uint32_t inputs = get_named_compile_time_arg_val("inputs");
    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
    constexpr auto a5 = TensorAccessorArgs<a4.next_compile_time_args_offset()>();
    const uint32_t first = get_arg_val<uint32_t>(6);
    const uint32_t count = get_arg_val<uint32_t>(7);
    const uint32_t out_ht = get_arg_val<uint32_t>(8);
    const uint32_t out_wt = get_arg_val<uint32_t>(9);
    for (uint32_t t = first; t < first + count; ++t) {
        const uint32_t b = t / (out_ht * out_wt);
        const uint32_t r = (t / out_wt) % out_ht;
        const uint32_t c = t % out_wt;
        ELTWISE_CHAIN_INPUT(0, a0)
        ELTWISE_CHAIN_INPUT(1, a1)
        ELTWISE_CHAIN_INPUT(2, a2)
        ELTWISE_CHAIN_INPUT(3, a3)
        ELTWISE_CHAIN_INPUT(4, a4)
        ELTWISE_CHAIN_INPUT(5, a5)
    }
}
