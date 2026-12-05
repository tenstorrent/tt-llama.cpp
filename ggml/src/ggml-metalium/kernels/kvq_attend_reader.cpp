// SPDX-License-Identifier: MIT

#include <cstdint>

#include "kvq/kvq_rows.h"

#ifndef KVQ_STATS
#define KVQ_STATS 0
#endif
// Reader of the quantized-KV decode attention (ttggml::kvq_attend): this core's records into c_0 in the compute
// kernel's unit order (segments last first, K tiles in order within one), one decoder page each (codes at 0, the scale
// page after them), BATCH at a time over the whole run so every push but the last is whole.
// KVQ_PASS 0 (scores): unit (n, k) is record k of token tile n; 1 (values): record n of token tile k.
//
// Compile args: 0 KT (records a token tile row of the cache: its width / 32), 1 record bytes, 2 c_0 page bytes, 3 BATCH, then the records'
// TensorAccessorArgs.
// N tile n is N tile n % NP of problem n / NP.
// Runtime args: 0 records address, 1 g0, 2 g1, 3 KN, 4 the softmax sums' address, 5 the copy of them to read
// (kvq_rows.h), 6 problems, 7 NP (N tiles a problem), then for each problem: its stream's first token tile (stream
// capacity / 32) and the record of its first KV head in a token tile (head0 head_dim / 32).
// KVQ_STATS (values): with the first records, the MT FLOAT32 tiles of per-core row sums of each problem this core
// finishes N tiles of, last problem first, into c_5 (compile args after the records' accessor: MT, then the sums'
// TensorAccessorArgs).

void kernel_main() {
    const uint32_t records_addr = get_arg_val<uint32_t>(0);
    const uint32_t g0 = get_arg_val<uint32_t>(1);
    const uint32_t g1 = get_arg_val<uint32_t>(2);
    const uint32_t kn = get_arg_val<uint32_t>(3);
    [[maybe_unused]] const uint32_t stats_addr = get_arg_val<uint32_t>(4);
    [[maybe_unused]] const uint32_t stats_copy = get_arg_val<uint32_t>(5);
    [[maybe_unused]] const uint32_t problems = get_arg_val<uint32_t>(6);
    const uint32_t np = get_arg_val<uint32_t>(7);

    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t record_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t page = get_compile_time_arg_val(2);
    constexpr uint32_t BATCH = get_compile_time_arg_val(3);
    constexpr auto records_args = TensorAccessorArgs<4>();
    const auto records = TensorAccessor(records_args, records_addr, record_bytes);

    constexpr uint32_t cb_codes = tt::CBIndex::c_0;
    if (g1 <= g0) {
        return;
    }
#if KVQ_STATS && KVQ_PASS == 1
    // the sums of the problems this core finishes tiles of, last problem first, issued after the first records: the
    // pages they take (pushed after the first batch's barrier)
    auto read_sums = [&]() -> uint32_t {
        constexpr uint32_t MT = get_compile_time_arg_val(records_args.next_compile_time_args_offset());
        constexpr auto stats_args = TensorAccessorArgs<records_args.next_compile_time_args_offset() + 1>();
        const auto stats = TensorAccessor(stats_args, stats_addr, 4096);
        const uint32_t f0 = g0 / kn, f1 = g1 / kn;
        if (f1 <= f0) {
            return 0;
        }
        const uint32_t pages = ((f1 - 1) / np - f0 / np + 1) * MT;
        cb_reserve_back(tt::CBIndex::c_5, pages);
        uint32_t at = get_write_ptr(tt::CBIndex::c_5);
        for (uint32_t p = (f1 - 1) / np + 1; p-- > f0 / np;) {
            const uint32_t tile0 = (p * kvq_rows::REPLICAS + stats_copy) * MT;
            for (uint32_t i = 0; i < MT; i++, at += 4096) {
                noc_async_read(stats.get_noc_addr(tile0 + i), at, 4096);
            }
        }
        return pages;
    };
    bool sums_read = false;
#endif
    const uint32_t n_first = g0 / kn;
    uint32_t n = (g1 - 1) / kn, k = g0 > n * kn ? g0 - n * kn : 0;
    // n's problem: its first token tile and record, n within it
    uint32_t tile0 = 0, j0 = 0, nl = 0;
    auto locate = [&]() {
        const uint32_t p = n / np;
        tile0 = get_arg_val<uint32_t>(8 + 2 * p);
        j0 = get_arg_val<uint32_t>(9 + 2 * p);
        nl = n - p * np;
    };
    locate();
    for (uint32_t left = g1 - g0; left > 0;) {
        const uint32_t count = left < BATCH ? left : BATCH;
        cb_reserve_back(cb_codes, count);
        const uint32_t l1 = get_write_ptr(cb_codes);
        for (uint32_t i = 0; i < count; i++) {
            const uint32_t T = KVQ_PASS == 0 ? nl : k, j = KVQ_PASS == 0 ? k : nl;
            noc_async_read(records.get_noc_addr((tile0 + T) * KT + j0 + j), l1 + i * page, record_bytes);
            const uint32_t k1 = g1 < (n + 1) * kn ? g1 - n * kn : kn;
            if (++k == k1 && n > n_first) {
                n--;
                k = g0 > n * kn ? g0 - n * kn : 0;
                locate();
            }
        }
#if KVQ_STATS && KVQ_PASS == 1
        const uint32_t sums = sums_read ? 0 : read_sums();
        sums_read = true;
#endif
        noc_async_read_barrier();
        cb_push_back(cb_codes, count);
#if KVQ_STATS && KVQ_PASS == 1
        if (sums > 0) {
            cb_push_back(tt::CBIndex::c_5, sums);
        }
#endif
        left -= count;
    }
}
