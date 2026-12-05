// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"

// Reader of the ctrl_tail program (ctrl_tail.cpp): the gate's K tiles once, then per output tile n of this core's run
// w_forget's and w_gain's K tiles of tile row n (pages n * k_tiles + k), cur's and msg's tile n.
// Named compile args: k_tiles, g_bytes, w_bytes, c_bytes, m_bytes. Compile args: the gate, w_forget, w_gain, cur and msg
// accessors. Runtime args: their addresses, first, count.

void kernel_main() {
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t g_bytes = get_named_compile_time_arg_val("g_bytes");
    constexpr uint32_t w_bytes = get_named_compile_time_arg_val("w_bytes");
    constexpr uint32_t c_bytes = get_named_compile_time_arg_val("c_bytes");
    constexpr uint32_t m_bytes = get_named_compile_time_arg_val("m_bytes");
    constexpr auto g_args = TensorAccessorArgs<0>();
    constexpr auto f_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<f_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    const auto gate = TensorAccessor(g_args, get_arg_val<uint32_t>(0), g_bytes);
    const auto wf = TensorAccessor(f_args, get_arg_val<uint32_t>(1), w_bytes);
    const auto wg = TensorAccessor(w_args, get_arg_val<uint32_t>(2), w_bytes);
    const auto cur = TensorAccessor(c_args, get_arg_val<uint32_t>(3), c_bytes);
    const auto msg = TensorAccessor(m_args, get_arg_val<uint32_t>(4), m_bytes);
    const uint32_t first = get_arg_val<uint32_t>(5), count = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_gate = 0, cb_wf = 1, cb_wg = 2, cb_cur = 3, cb_msg = 4;

    DeviceZoneScopedN("CT-R-all");
    {
    DeviceZoneScopedN("CT-R-gate");
    cb_reserve_back(cb_gate, k_tiles);
    for (uint32_t k = 0; k < k_tiles; ++k) {
        noc_async_read_page(k, gate, get_write_ptr(cb_gate) + k * g_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_gate, k_tiles);
    }
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t n = first + i;
        cb_reserve_back(cb_wf, k_tiles);
        cb_reserve_back(cb_wg, k_tiles);
        cb_reserve_back(cb_cur, 1);
        cb_reserve_back(cb_msg, 1);
        for (uint32_t k = 0; k < k_tiles; ++k) {
            noc_async_read_page(n * k_tiles + k, wf, get_write_ptr(cb_wf) + k * w_bytes);
            noc_async_read_page(n * k_tiles + k, wg, get_write_ptr(cb_wg) + k * w_bytes);
        }
        noc_async_read_page(n, cur, get_write_ptr(cb_cur));
        noc_async_read_page(n, msg, get_write_ptr(cb_msg));
        DeviceZoneScopedN("CT-R-tile-barrier");
        noc_async_read_barrier();
        cb_push_back(cb_wf, k_tiles);
        cb_push_back(cb_wg, k_tiles);
        cb_push_back(cb_cur, 1);
        cb_push_back(cb_msg, 1);
    }
}
