// SPDX-License-Identifier: MIT

#include <cstdint>
// Reader of the quantized KV cache dequantizer (kv_quant_read): this core's records into c_0, one decoder page each
// (codes at 0, the scale page after them), BATCH at a time. Item i = (T * streams + s) * KT + j is record j of token tile
// T of stream first + s, page ((first + s) * capT + T) * KT + j; the items of the tiles holding rows [0, rows) are split in
// contiguous runs over the cores. The item count goes to c_2 first.
//
// Compile args: 0 KT, 1 record bytes, 2 c_0 page bytes, 3 capT, 4 BATCH, then the records' TensorAccessorArgs.
// Runtime args: 0 records_addr, 1 rows, 2 first stream, 3 streams, 4 core, 5 cores.

void kernel_main() {
    const uint32_t records_addr = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    const uint32_t first_stream = get_arg_val<uint32_t>(2);
    const uint32_t streams = get_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(4);
    const uint32_t cores = get_arg_val<uint32_t>(5);

    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t record_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t page = get_compile_time_arg_val(2);
    constexpr uint32_t capT = get_compile_time_arg_val(3);
    constexpr uint32_t BATCH = get_compile_time_arg_val(4);
    constexpr auto records_args = TensorAccessorArgs<5>();
    const auto records = TensorAccessor(records_args, records_addr, record_bytes);

    constexpr uint32_t cb_codes = tt::CBIndex::c_0;
    constexpr uint32_t cb_count = tt::CBIndex::c_2;
    const uint32_t items = (rows + 31) / 32 * streams * KT;
    const uint32_t per = (items + cores - 1) / cores;
    const uint32_t begin = core * per < items ? core * per : items;
    const uint32_t end = begin + per < items ? begin + per : items;
    cb_reserve_back(cb_count, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_count))[0] = end - begin;
    cb_push_back(cb_count, 1);

    for (uint32_t i = begin; i < end; i += BATCH) {
        const uint32_t n = end - i < BATCH ? end - i : BATCH;
        cb_reserve_back(cb_codes, n);
        const uint32_t l1 = get_write_ptr(cb_codes);
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t item = i + k, j = item % KT, ts = item / KT;
            const uint32_t T = ts / streams, s = first_stream + ts % streams;
            noc_async_read(records.get_noc_addr((s * capT + T) * KT + j), l1 + k * page, record_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_codes, n);
    }
}
