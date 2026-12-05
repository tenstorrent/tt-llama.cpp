// SPDX-License-Identifier: MIT

#include <cstdint>
// Writer of the quantized-KV decode attention's softmax (ttggml::kvq_attend): the reduce scaler (c_2: BFLOAT16, row 0 of
// each face 1.0), zeros as row `row2` of every problem's block of the FLOAT32 sums (when it is set: the rows past the
// grid's cores) and as row `row` of the blocks of problems this core has no tiles of, then for each problem (NP tiles
// each) this core has tiles of in [t0, t1), its BFLOAT16 weight tiles (c_16) to the weights and its column of row sums
// (c_18) as row `row` of the problem's block.
// Compile args: 0 the weights' and 1.. the sums' TensorAccessorArgs. Runtime args: 0 weights address, 1 sums address,
// 2 t0, 3 t1, 4 row, 5 row2 (0xffffffff: none), 6 NP, 7 problems.

#include "kvq/kvq_rows.h"

void kernel_main() {
    const uint32_t weights_addr = get_arg_val<uint32_t>(0);
    const uint32_t sums_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2);
    const uint32_t t1 = get_arg_val<uint32_t>(3);
    const uint32_t row = get_arg_val<uint32_t>(4);
    const uint32_t row2 = get_arg_val<uint32_t>(5);
    const uint32_t np = get_arg_val<uint32_t>(6);
    const uint32_t problems = get_arg_val<uint32_t>(7);
    constexpr auto weights_args = TensorAccessorArgs<0>();
    constexpr auto sums_args = TensorAccessorArgs<weights_args.next_compile_time_args_offset()>();
    const auto weights = TensorAccessor(weights_args, weights_addr, 2048);
    const auto sums = TensorAccessor(sums_args, sums_addr, 4096);
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
    constexpr uint32_t cb_weights = tt::CBIndex::c_16;
    constexpr uint32_t cb_sums = tt::CBIndex::c_18;
    constexpr uint32_t cb_row = tt::CBIndex::c_19;

    const uint32_t staged = get_write_ptr(cb_row);
    const uint32_t p_first = t0 / np, p_end = t1 > t0 ? (t1 - 1) / np + 1 : p_first;
    if (t1 > t0) {
        kvq_rows::reduce_scaler(cb_scaler);
    }
    kvq_rows::fill_row(staged, 0u);
    for (uint32_t p = 0; p < problems; p++) {
        if (p < p_first || p >= p_end) {
            kvq_rows::write_row(sums, staged, row, KVQ_MT * 32, p);
        }
        if (row2 != 0xffffffffu) {
            kvq_rows::write_row(sums, staged, row2, KVQ_MT * 32, p);
        }
    }
    noc_async_write_barrier();
    for (uint32_t p = p_first; p < p_end; p++) {
        const uint32_t end = (p + 1) * np < t1 ? (p + 1) * np : t1;
        for (uint32_t t = p * np > t0 ? p * np : t0; t < end; t++) {
            cb_wait_front(cb_weights, 1);
            noc_async_write(get_read_ptr(cb_weights), weights.get_noc_addr(t), 2048);
            noc_async_writes_flushed();
            cb_pop_front(cb_weights, 1);
        }
        cb_wait_front(cb_sums, 1);
        kvq_rows::column_to_row(get_read_ptr(cb_sums), staged);
        cb_pop_front(cb_sums, 1);
        kvq_rows::write_row(sums, staged, row, KVQ_MT * 32, p);
        noc_async_write_barrier();
    }
}
