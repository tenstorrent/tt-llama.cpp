// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the one-pass wide RMS norm (rms_norm_wide.cpp, rms_norm_wide_fused). This core's unit is one tile row's
// column chunk; the row's `chunks` units sit on `chunks` cores. The writer writes the sum s = x + residual of the chunk,
// then sends this unit's partial tile (the row sums of s^2 over the chunk, FLOAT32) into slot `chunk` of every row
// core's partials buffer (circular buffer 3, the same L1 address on every core, its own included) and raises each one's
// semaphore; once its own semaphore counts all the row's partials it hands them to the compute engine, and finally writes
// the normed output tiles.
// Named compile args: width_tiles, chunks, s_bytes, out_bytes, part_bytes, semaphore id. Compile args: the s and output
// accessors.
// Runtime args: s address, output address, unit, then the NoC x and y of the row's chunk cores in chunk order.

void kernel_main() {
    constexpr uint32_t width = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
    constexpr uint32_t s_bytes = get_named_compile_time_arg_val("s_bytes");
    constexpr uint32_t out_bytes = get_named_compile_time_arg_val("out_bytes");
    constexpr uint32_t part_bytes = get_named_compile_time_arg_val("part_bytes");
    constexpr uint32_t sem_id = get_named_compile_time_arg_val("sem_id");
    constexpr auto s_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const auto s = TensorAccessor(s_args, get_arg_val<uint32_t>(0), s_bytes);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1), out_bytes);
    const uint32_t u = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_s = 16, cb_part = 17, cb_parts = 3, cb_out = 18;

    const uint32_t row = u / chunks, c = u % chunks;
    const uint32_t c0 = c * width / chunks, c1 = (c + 1) * width / chunks, n = c1 - c0;
    volatile tt_l1_ptr uint32_t * sem = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(sem_id));
    cb_reserve_back(cb_parts, chunks);
    const uint32_t parts_l1 = get_write_ptr(cb_parts);

    for (uint32_t j = c0; j < c1; ++j) {
        cb_wait_front(cb_s, 1);
        noc_async_write_page(row * width + j, s, get_read_ptr(cb_s));
        noc_async_writes_flushed();
        cb_pop_front(cb_s, 1);
    }

    cb_wait_front(cb_part, 1);
    const uint32_t part_l1 = get_read_ptr(cb_part);
    for (uint32_t k = 0; k < chunks; ++k) {
        const uint32_t px = get_arg_val<uint32_t>(3 + 2 * k), py = get_arg_val<uint32_t>(4 + 2 * k);
        noc_async_write(part_l1, get_noc_addr(px, py, parts_l1 + c * part_bytes), part_bytes);
    }
    noc_async_write_barrier();
    for (uint32_t k = 0; k < chunks; ++k) {
        const uint32_t px = get_arg_val<uint32_t>(3 + 2 * k), py = get_arg_val<uint32_t>(4 + 2 * k);
        noc_semaphore_inc(get_noc_addr(px, py, (uint32_t) sem), 1);
    }
    cb_pop_front(cb_part, 1);
    noc_semaphore_wait(sem, chunks);
    noc_semaphore_set(sem, 0);
    cb_push_back(cb_parts, chunks);

    for (uint32_t j = c0; j < c1; ++j) {
        cb_wait_front(cb_out, 1);
        noc_async_write_page(row * width + j, out, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
