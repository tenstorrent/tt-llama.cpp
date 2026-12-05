// SPDX-License-Identifier: MIT

#include <cstdint>
#include "kvq/kvq_jobs.h"
// Quantizes token rows into a Q8_0 / Q4_0 KV cache held as GGUF decoder records, in place: the loader of a core's jobs
// (kvq/kvq_jobs.h), and its worker 0. Record (T, kt) holds cache rows 32 T .. 32 T + 31, channels 32 kt .. 32 kt + 31.
// Source token t is row t of a [1, 1, tokens, width] TILE tensor (BFLOAT16 or FLOAT32); it lands at cache row index[t]
// (negative or past n_rows: skipped). Item i = g * KT + kt takes channel tile kt of every token whose record row T has
// T % G == g, so no two items touch one record; the core's items run first to last. A record is read once for a run of
// its tokens, filled by the five cores, and written back when its slot is next needed.
//
// Compile args: 0 type (ggml_type), 1 esize (2 or 4), 2 KT, 3 G, then the rows', the index's and the records'
// TensorAccessorArgs. Runtime args: 0 rows_addr, 1 index_addr, 2 records_addr, 3 tokens, 4 n_rows, 5 index page bytes,
// 6 first item, 7 last item. Circular buffers: c_0 the job area, c_1 a chunk of the index.

namespace {
constexpr uint32_t index_chunk = 256;
constexpr uint32_t none = ~0u;
}  // namespace

void kernel_main() {
    const uint32_t rows_addr = get_arg_val<uint32_t>(0);
    const uint32_t index_addr = get_arg_val<uint32_t>(1);
    const uint32_t records_addr = get_arg_val<uint32_t>(2);
    const uint32_t tokens = get_arg_val<uint32_t>(3);
    const uint32_t n_rows = get_arg_val<uint32_t>(4);
    const uint32_t index_bytes = get_arg_val<uint32_t>(5);
    const uint32_t first = get_arg_val<uint32_t>(6);
    const uint32_t last = get_arg_val<uint32_t>(7);

    constexpr uint32_t type = get_compile_time_arg_val(0);
    constexpr uint32_t esize = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr uint32_t G = get_compile_time_arg_val(3);
    constexpr auto rows_args = TensorAccessorArgs<4>();
    constexpr uint32_t ROWS_NA = TensorAccessorArgs<4>::num_compile_time_args();
    constexpr auto index_args = TensorAccessorArgs<4 + ROWS_NA>();
    constexpr uint32_t INDEX_NA = TensorAccessorArgs<4 + ROWS_NA>::num_compile_time_args();
    constexpr auto records_args = TensorAccessorArgs<4 + ROWS_NA + INDEX_NA>();
    using J = kvq::Jobs<type, esize>;
    const auto rows_acc = TensorAccessor(rows_args, rows_addr, J::tile_bytes);
    const auto index_acc = TensorAccessor(index_args, index_addr, index_bytes);
    const auto records_acc = TensorAccessor(records_args, records_addr, J::record);

    const J jobs{get_write_ptr(0)};
    const uint32_t l1_index = get_write_ptr(1);
    volatile tt_l1_ptr int32_t* index = reinterpret_cast<volatile tt_l1_ptr int32_t*>(l1_index);

    for (uint32_t s = 0; s < 2; s++) {
        jobs.job(s)[0] = 0;
    }
    for (uint32_t w = 0; w < kvq::WORKERS; w++) {
        *jobs.done(w) = 0;
    }
    kvq::drop_cache();
    *jobs.go() = kvq::GO;

    // per slot: the record page held, the tile pages held, the rows listed, the last job published from it
    uint32_t held[2] = {none, none};
    uint32_t tiles[2][2] = {{none, none}, {none, none}};
    uint32_t count[2] = {0, 0};
    uint32_t last_job[2] = {0, 0};
    uint32_t published = 0;
    uint32_t own = 0, own_slot = 0;  // a published job whose worker 0 share is not yet done

    auto do_own = [&]() {
        if (own != 0) {
            jobs.work(own_slot, 0);
            kvq::drop_cache();
            *jobs.done(0) = own;
            own = 0;
        }
    };
    // jobs up to k done by every worker; worker 0's own share only if it is one of them
    auto wait_done = [&](uint32_t k) {
        if (own != 0 && own <= k) {
            do_own();
        }
        for (uint32_t w = 1; w < kvq::WORKERS; w++) {
            while (true) {
                kvq::drop_cache();
                if (*jobs.done(w) >= k) {
                    break;
                }
            }
        }
    };
    auto publish = [&](uint32_t s) {
        do_own();
        volatile uint32_t* j = jobs.job(s);
        j[1] = count[s];
        kvq::drop_cache();
        j[0] = ++published;
        last_job[s] = published;
        own = published;
        own_slot = s;
        count[s] = 0;
    };
    auto write_back = [&](uint32_t s) {
        if (held[s] != none) {
            noc_async_write(jobs.record_at(s), records_acc.get_noc_addr(held[s]), J::record);
            noc_async_write_barrier();
            held[s] = none;
        }
    };

    uint32_t cur = 0;
    for (uint32_t item = first; item < last; item++) {
        const uint32_t kt = item % KT;
        const uint32_t g = item / KT;
        uint32_t index_begin = 0, index_count = 0;
        for (uint32_t t = 0; t < tokens; t++) {
            if (t >= index_begin + index_count) {
                index_begin = t;
                index_count = tokens - t < index_chunk ? tokens - t : index_chunk;
                noc_async_read(index_acc.get_noc_addr(0, t * 4), l1_index, index_count * 4);
                noc_async_read_barrier();
            }
            const int32_t r = index[t - index_begin];
            if (r < 0 || uint32_t(r) >= n_rows || (uint32_t(r) / 32) % G != g) {
                continue;
            }
            const uint32_t page = (uint32_t(r) / 32) * KT + kt;
            const uint32_t tile_page = (t / 32) * KT + kt;
            uint32_t k = tiles[cur][0] == tile_page ? 0 : tiles[cur][1] == tile_page ? 1 : none;
            const bool fits = held[cur] == page && count[cur] < kvq::JOB_ROWS && (k != none || tiles[cur][1] == none);
            bool reading = false;
            if (!fits) {
                const bool same_record = held[cur] == page;
                if (count[cur] != 0) {
                    publish(cur);
                }
                if (!same_record) {
                    cur ^= 1;
                }
                // the slot's last job is done before its record or tiles change; a new record replaces the old one
                if (last_job[cur] != 0) {
                    wait_done(last_job[cur]);
                }
                tiles[cur][0] = tiles[cur][1] = none;
                if (held[cur] != page) {
                    write_back(cur);
                    noc_async_read(records_acc.get_noc_addr(page), jobs.record_at(cur), J::record);
                    held[cur] = page;
                    reading = true;
                }
                k = none;
            }
            if (k == none) {
                k = tiles[cur][0] == none ? 0 : 1;
                noc_async_read(rows_acc.get_noc_addr(tile_page), jobs.tile(cur, k), J::tile_bytes);
                tiles[cur][k] = tile_page;
                reading = true;
            }
            if (reading) {
                do_own();  // the other slot's job, while the reads are in flight
                noc_async_read_barrier();
            }
            jobs.job(cur)[2 + count[cur]] = k << 16 | (t % 32) << 8 | uint32_t(r) % 32;
            count[cur]++;
        }
    }
    if (count[cur] != 0) {
        publish(cur);
    }
    wait_done(published);
    write_back(0);
    write_back(1);

    // END in slot 0, every helper's answer, then the words cleared for the next launch
    volatile uint32_t* j = jobs.job(0);
    j[1] = kvq::END;
    kvq::drop_cache();
    j[0] = ++published;
    *jobs.done(0) = published;
    wait_done(published);
    for (uint32_t s = 0; s < 2; s++) {
        jobs.job(s)[0] = 0;
    }
    *jobs.go() = 0;
    kvq::drop_cache();
}
