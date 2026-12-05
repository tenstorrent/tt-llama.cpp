// SPDX-License-Identifier: MIT

#include <cstdint>

// Copier of the kv_window program (kv_window.cpp): window pages [first, first + count) of the K pages then the V pages
// (page (h, r, c) of a window is page ((stream H + h) cap + r) cols + c of its cache), read a batch at a time into L1 and
// written to the windows. Named compile args: rows_t, k_cols, v_cols, k_cap, v_cap, heads, k_bytes, v_bytes, page_bytes,
// batch. Compile args: the K cache, V cache, K window and V window accessors. Runtime args: their addresses, stream, first,
// count.

void kernel_main() {
    constexpr uint32_t rows_t = get_named_compile_time_arg_val("rows_t");
    constexpr uint32_t k_cols = get_named_compile_time_arg_val("k_cols");
    constexpr uint32_t v_cols = get_named_compile_time_arg_val("v_cols");
    constexpr uint32_t k_cap = get_named_compile_time_arg_val("k_cap");
    constexpr uint32_t v_cap = get_named_compile_time_arg_val("v_cap");
    constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
    constexpr uint32_t k_bytes = get_named_compile_time_arg_val("k_bytes");
    constexpr uint32_t v_bytes = get_named_compile_time_arg_val("v_bytes");
    constexpr uint32_t page_bytes = get_named_compile_time_arg_val("page_bytes");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr auto kc_args = TensorAccessorArgs<0>();
    constexpr auto vc_args = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
    constexpr auto kw_args = TensorAccessorArgs<vc_args.next_compile_time_args_offset()>();
    constexpr auto vw_args = TensorAccessorArgs<kw_args.next_compile_time_args_offset()>();
    const auto kc = TensorAccessor(kc_args, get_arg_val<uint32_t>(0), k_bytes);
    const auto vc = TensorAccessor(vc_args, get_arg_val<uint32_t>(1), v_bytes);
    const auto kw = TensorAccessor(kw_args, get_arg_val<uint32_t>(2), k_bytes);
    const auto vw = TensorAccessor(vw_args, get_arg_val<uint32_t>(3), v_bytes);
    const uint32_t stream = get_arg_val<uint32_t>(4), first = get_arg_val<uint32_t>(5), count = get_arg_val<uint32_t>(6);
    constexpr uint32_t k_pages = heads * rows_t * k_cols;
    const uint32_t buffer = get_write_ptr(0);

    for (uint32_t done = 0; done < count; done += batch) {
        const uint32_t n = count - done < batch ? count - done : batch;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t p = first + done + i;
            if (p < k_pages) {
                const uint32_t h = p / (rows_t * k_cols), rem = p % (rows_t * k_cols);
                noc_async_read_page(((stream * heads + h) * k_cap) * k_cols + rem, kc, buffer + i * page_bytes);
            } else {
                const uint32_t q = p - k_pages;
                const uint32_t h = q / (rows_t * v_cols), rem = q % (rows_t * v_cols);
                noc_async_read_page(((stream * heads + h) * v_cap) * v_cols + rem, vc, buffer + i * page_bytes);
            }
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t p = first + done + i;
            if (p < k_pages) {
                noc_async_write_page(p, kw, buffer + i * page_bytes);
            } else {
                noc_async_write_page(p - k_pages, vw, buffer + i * page_bytes);
            }
        }
        noc_async_write_barrier();
    }
}
