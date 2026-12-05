// SPDX-License-Identifier: MIT

#include <cstdint>
// Reader of the quantized-KV decode attention's softmax (ttggml::kvq_attend): for each problem (NP score tiles each)
// this core has score tiles of in [t0, t1), the MT FLOAT32 tiles of the problem's per-core row maxima into c_0, then
// its FLOAT32 score tiles into c_1, one at a time.
// Compile args: 0 MT, then the maxima's and the scores' TensorAccessorArgs. Runtime args: 0 maxima address, 1 scores
// address, 2 t0, 3 t1, 4 the copy of the maxima to read (kvq_rows.h), 5 NP.

#include "kvq/kvq_rows.h"

void kernel_main() {
    const uint32_t maxima_addr = get_arg_val<uint32_t>(0);
    const uint32_t scores_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2);
    const uint32_t t1 = get_arg_val<uint32_t>(3);
    const uint32_t copy = get_arg_val<uint32_t>(4);
    const uint32_t np = get_arg_val<uint32_t>(5);
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr auto maxima_args = TensorAccessorArgs<1>();
    constexpr auto scores_args = TensorAccessorArgs<maxima_args.next_compile_time_args_offset()>();
    constexpr uint32_t tile = 4096;
    const auto maxima = TensorAccessor(maxima_args, maxima_addr, tile);
    const auto scores = TensorAccessor(scores_args, scores_addr, tile);
    constexpr uint32_t cb_maxima = tt::CBIndex::c_0;
    constexpr uint32_t cb_scores = tt::CBIndex::c_1;
    if (t1 <= t0) {
        return;
    }
    for (uint32_t p = t0 / np; p * np < t1; p++) {
        cb_reserve_back(cb_maxima, MT);
        for (uint32_t i = 0; i < MT; i++) {
            noc_async_read(maxima.get_noc_addr((p * kvq_rows::REPLICAS + copy) * MT + i),
                           get_write_ptr(cb_maxima) + i * tile, tile);
        }
        noc_async_read_barrier();
        cb_push_back(cb_maxima, MT);
        const uint32_t end = (p + 1) * np < t1 ? (p + 1) * np : t1;
        for (uint32_t t = p * np > t0 ? p * np : t0; t < end; t++) {
            cb_reserve_back(cb_scores, 1);
            noc_async_read(scores.get_noc_addr(t), get_write_ptr(cb_scores), tile);
            noc_async_read_barrier();
            cb_push_back(cb_scores, 1);
        }
    }
}
