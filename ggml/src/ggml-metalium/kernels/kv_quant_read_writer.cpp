// SPDX-License-Identifier: MIT

#include <cstdint>
// Writer of the quantized KV cache dequantizer (kv_quant_read): the BFLOAT16 tile of each of this core's items (the
// reader's run) to the [S, H, capT * 32, D] TILE output, record j of token tile T of stream s to tile
// ((s * H + j / DT) * capT + T) * DT + j % DT, BATCH at a time.
//
// Compile args: 0 KT, 1 DT, 2 H, 3 capT, 4 BATCH, then the output's TensorAccessorArgs.
// Runtime args: 0 out_addr, 1 rows, 2 first stream, 3 streams, 4 core, 5 cores.

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    const uint32_t first_stream = get_arg_val<uint32_t>(2);
    const uint32_t streams = get_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(4);
    const uint32_t cores = get_arg_val<uint32_t>(5);

    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t DT = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr uint32_t capT = get_compile_time_arg_val(3);
    constexpr uint32_t BATCH = get_compile_time_arg_val(4);
    constexpr auto out_args = TensorAccessorArgs<5>();
    constexpr uint32_t tile_bytes = 2048;
    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    const uint32_t items = (rows + 31) / 32 * streams * KT;
    const uint32_t per = (items + cores - 1) / cores;
    const uint32_t begin = core * per < items ? core * per : items;
    const uint32_t end = begin + per < items ? begin + per : items;
    for (uint32_t i = begin; i < end; i += BATCH) {
        const uint32_t n = end - i < BATCH ? end - i : BATCH;
        cb_wait_front(cb_out, n);
        const uint32_t l1 = get_read_ptr(cb_out);
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t item = i + k, j = item % KT, ts = item / KT;
            const uint32_t T = ts / streams, s = first_stream + ts % streams;
            noc_async_write(l1 + k * tile_bytes, out.get_noc_addr(((s * H + j / DT) * capT + T) * DT + j % DT), tile_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, n);
    }
}
