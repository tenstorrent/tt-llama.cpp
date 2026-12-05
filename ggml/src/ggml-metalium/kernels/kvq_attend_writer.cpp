// SPDX-License-Identifier: MIT

#include <cstdint>

#include "kvq/kvq_rows.h"
// Writer of the quantized-KV decode attention (ttggml::kvq_attend), segments in the compute kernel's order (last first).
// N tile n is N tile n % NP of problem n / NP (a block of KV heads of one slab and stream).
// A head part's fp32 partial (c_17) goes into slot `slot` of the finishing core's c_18 (same L1 address on every core)
// and is counted on that core's partial semaphore; a tail part first waits for its partials and hands them to the
// compute kernel in c_18; every other segment's tile (c_16) goes to the output.
// KVQ_PASS 0 (scores): first each problem's activation, KT tiles in c_1 (once the compute kernel is done with the
// last problem's): tile h DT + d is rows [G h, G h + G) of q's tile d, zeros elsewhere, so one matmul over all KT
// records of a token tile gives every q head's scores against its own KV head. Output tile n is token tile n % NP of
// problem n / NP of the [1, problems, 32, n_kv] FLOAT32 scores, columns past the causal position -inf.
// KVQ_PASS 1 (values): each unit's activation into c_1 as the compute kernel takes it: tile p NP' + k of the
// [1, 1, problems n_kv, 32] transposed weights ([token][q row], NP' = n_kv / 32), the faces of columns [G h, G h + G)
// only, for N tile h DT + d of problem p. The finished tile is [channel][row]: its columns [G h, G h + G) are rows
// [G h, G h + G) of tile d of the problem's q rows in the BFLOAT16 result; the last KV head's tiles also zero the rows
// past q_heads.
//
// Compile args: 0 KT, 1 DT (head_dim / 32), 2 G (q heads a KV head), 3 partial semaphore id, then the input (q, or
// the weights) and output TensorAccessorArgs.
// Runtime args: 0 input address, 1 output address, 2 address of the INT32 position page (DRAM interleaved, page 0 in
// bank 0; 0: no causal limit), 3 g0, 4 g1, 5 KN, 6 partials of the first segment, 7 finishing core NoC x, 8 y, 9 slot
// (the last segment's, when it is a head part), 10 q heads, 11 statistics address (KVQ_STATS), 12 its row, 13 its
// second row (0xffffffff: none), 14 mask address, 15 problems, 16 NP (N tiles a problem), then for each problem: the
// first tile of its q rows in q (pass 0) or the output (pass 1), its stream's index in the position page, the mask's
// tile of token tile 0 in its row's tile row, and its row in that tile.
// KVQ_MASK = element bytes (2: BFLOAT16, 4: FLOAT32): an additive 0 / -inf mask (TILE, its accessor after the others)
// instead of the causal limit: the columns whose mask value is -inf (or below -2^100) are -inf.
// KVQ_STATS: the reduce scaler (c_2) first. Scores: each finished (masked) tile also into c_24 for the compute kernel,
// whose row maxima column (c_26, one a problem, last problem first) becomes row `12` of the problem's block of the
// softmax's FLOAT32 maxima (-inf as row `13` of every block, and as row `12` of the blocks of problems the core
// finishes no tile of). Values: the compute kernel's 1 / L row of a problem (c_6) spread over every row of c_7 before
// the problem's first finished tile.

#ifndef KVQ_STATS
#define KVQ_STATS 0
#endif
#ifndef KVQ_MASK
#define KVQ_MASK 0
#endif

namespace {

constexpr uint32_t face_row(uint32_t r, uint32_t half, uint32_t row_bytes) {
    return ((r / 16) * 2 + half) * 16 * row_bytes + (r % 16) * row_bytes;
}

// The BFLOAT16 element (r, c) of a tile, in halfwords.
constexpr uint32_t element(uint32_t r, uint32_t c) {
    return ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16;
}

// Element (r, c) of the BFLOAT16 tile at `from` to (c, r) of the tile at `to`, for r in [r0, r1), c in [c0, c1).
inline void transpose_part(uint32_t from, uint32_t to, uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1) {
    auto* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(from);
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(to);
    for (uint32_t c = c0; c < c1; c++) {
        for (uint32_t r = r0; r < r1; r++) {
            dst[element(c, r)] = src[element(r, c)];
        }
    }
}

}  // namespace

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    [[maybe_unused]] const uint32_t pos_addr = get_arg_val<uint32_t>(2);
    const uint32_t g0 = get_arg_val<uint32_t>(3);
    const uint32_t g1 = get_arg_val<uint32_t>(4);
    const uint32_t kn = get_arg_val<uint32_t>(5);
    const uint32_t parts_first = get_arg_val<uint32_t>(6);
    const uint32_t fx = get_arg_val<uint32_t>(7);
    const uint32_t fy = get_arg_val<uint32_t>(8);
    const uint32_t slot = get_arg_val<uint32_t>(9);
    const uint32_t q_heads = get_arg_val<uint32_t>(10);
    [[maybe_unused]] const uint32_t stats_addr = get_arg_val<uint32_t>(11);
    [[maybe_unused]] const uint32_t stats_row = get_arg_val<uint32_t>(12);
    [[maybe_unused]] const uint32_t stats_row2 = get_arg_val<uint32_t>(13);
    [[maybe_unused]] const uint32_t mask_addr = get_arg_val<uint32_t>(14);
    [[maybe_unused]] const uint32_t problems = get_arg_val<uint32_t>(15);
    const uint32_t np = get_arg_val<uint32_t>(16);
    // problem p's table entry i
    auto problem_arg = [](uint32_t p, uint32_t i) { return get_arg_val<uint32_t>(17 + 4 * p + i); };

    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t DT = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);
    const uint32_t part_sem = get_semaphore(get_compile_time_arg_val(3));
    constexpr auto q_args = TensorAccessorArgs<4>();
    constexpr auto out_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr uint32_t ACT_DEPTH = 8;
    constexpr uint32_t in_tile = 2048, out_tile = KVQ_PASS == 0 ? 4096 : 2048, part_tile = 4096;
    const auto q = TensorAccessor(q_args, q_addr, in_tile);
    const auto out = TensorAccessor(out_args, out_addr, out_tile);

    constexpr uint32_t cb_act = tt::CBIndex::c_1;
    constexpr uint32_t cb_q = tt::CBIndex::c_3;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_part = tt::CBIndex::c_17;
    constexpr uint32_t cb_remote = tt::CBIndex::c_18;
#if KVQ_STATS && KVQ_PASS == 0
    constexpr auto stats_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
#if KVQ_MASK
    constexpr auto mask_args = TensorAccessorArgs<stats_args.next_compile_time_args_offset()>();
    const auto mask = TensorAccessor(mask_args, mask_addr, 1024 * KVQ_MASK);
#endif
    const auto stats = TensorAccessor(stats_args, stats_addr, 4096);
    const uint32_t staged = get_write_ptr(tt::CBIndex::c_19);
    // The problems this core finishes tiles of: [p_first, p_last] when it finishes any.
    const uint32_t f0 = g0 / kn, f1 = g1 > g0 ? g1 / kn : f0;
    const bool finishes = f1 > f0;
    const uint32_t p_first = f0 / np, p_last = finishes ? (f1 - 1) / np : 0;
    // -inf as row `row2` of every block and as row `row` of the blocks of the problems this core finishes no tile of.
    auto write_empty = [&]() {
        kvq_rows::fill_row(staged, 0xff800000u);
        for (uint32_t p = 0; p < problems; p++) {
            if (!finishes || p < p_first || p > p_last) {
                kvq_rows::write_row(stats, staged, stats_row, KVQ_MT * 32, p);
            }
            if (stats_row2 != 0xffffffffu) {
                kvq_rows::write_row(stats, staged, stats_row2, KVQ_MT * 32, p);
            }
        }
        noc_async_write_barrier();
    };
    // This core's row maxima of each problem it finishes tiles of (the compute kernel's columns, c_26) as its rows.
    auto write_maxima = [&]() {
        for (uint32_t p = p_last + 1; finishes && p-- > p_first;) {
            cb_wait_front(tt::CBIndex::c_26, 1);
            kvq_rows::column_to_row(get_read_ptr(tt::CBIndex::c_26), staged);
            cb_pop_front(tt::CBIndex::c_26, 1);
            kvq_rows::write_row(stats, staged, stats_row, KVQ_MT * 32, p);
            noc_async_write_barrier();
        }
    };
#endif
    if (g1 <= g0) {
#if KVQ_STATS && KVQ_PASS == 0
        write_empty();
#endif
        return;
    }
#if KVQ_STATS
    kvq_rows::reduce_scaler(tt::CBIndex::c_2);
#endif
#if KVQ_STATS && KVQ_PASS == 1
    // 1 / L (row 0 of c_6) over every row of c_7, before a problem's first finished tile: face rows 0 copied down their
    // faces.
    uint32_t spread = 0xffffffffu;  // the problem spread
    auto spread_inverse = [&]() {
        constexpr uint32_t cb_inverse = tt::CBIndex::c_6, cb_spread = tt::CBIndex::c_7;
        cb_wait_front(cb_inverse, 1);
        cb_reserve_back(cb_spread, 1);
        const uint32_t from = get_read_ptr(cb_inverse), to = get_write_ptr(cb_spread);
        noc_async_read_one_packet_set_state(get_noc_addr(from), 64);
        for (uint32_t r = 0; r < 32; r++) {
            for (uint32_t half = 0; half < 2; half++) {
                noc_async_read_one_packet_with_state(from + half * 1024, to + face_row(r, half, 64));
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_spread, 1);
        cb_pop_front(cb_inverse, 1);
    };
#endif
    [[maybe_unused]] const uint32_t stage = get_write_ptr(cb_q);

#if KVQ_PASS == 0
    // Problem p's activation into c_1 and its causal position.
    uint32_t act_problem = 0xffffffffu;
    int32_t pos = 0x7fffffff;
    auto activation = [&](uint32_t p) {
        const uint32_t tile_row0 = problem_arg(p, 0);
        cb_reserve_back(cb_q, DT);
        const uint32_t ql1 = get_write_ptr(cb_q), pos_l1 = ql1 + DT * in_tile;
        for (uint32_t d = 0; d < DT; d++) {
            noc_async_read(q.get_noc_addr(tile_row0 + d), ql1 + d * in_tile, in_tile);
        }
        // the 64 bytes holding the stream's position, after q's tiles
        const uint32_t pos_index = problem_arg(p, 1);
        if (pos_addr != 0) {
            noc_async_read(get_noc_addr_from_bank_id<true>(0, pos_addr + pos_index * 4 / 64 * 64), pos_l1, 64);
        }
        cb_reserve_back(cb_act, KT);
        const uint32_t a = get_write_ptr(cb_act);
        noc_async_read_one_packet_set_state(get_noc_addr(MEM_ZEROS_BASE), MEM_ZEROS_SIZE);
        for (uint32_t at = 0; at < KT * in_tile; at += MEM_ZEROS_SIZE) {
            noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, a + at);
        }
        noc_async_read_barrier();
        // a head's G rows are contiguous within each face of a 16-row group
        for (uint32_t t = 0; t < KT; t++) {
            const uint32_t h = t / DT, d = t % DT;
            const uint32_t r0 = G * h, r1 = G * h + G < 32 ? G * h + G : 32;
            for (uint32_t r = r0; r < r1;) {
                const uint32_t end = (r / 16 + 1) * 16 < r1 ? (r / 16 + 1) * 16 : r1;
                for (uint32_t half = 0; half < 2; half++) {
                    const uint32_t at = face_row(r, half, 32);
                    noc_async_read(get_noc_addr(ql1 + d * in_tile + at), a + t * in_tile + at, (end - r) * 32);
                }
                r = end;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_act, KT);
        if (pos_addr != 0) {
            pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_l1)[pos_index % 16];
        }
        act_problem = p;
    };
    activation((g1 - 1) / kn / np);
#if KVQ_STATS
    write_empty();
#endif
#endif

    const uint32_t n_first = g0 / kn;
    for (uint32_t n = (g1 - 1) / kn + 1; n-- > n_first;) {
        const uint32_t k0 = g0 > n * kn ? g0 - n * kn : 0;
        const uint32_t k1 = g1 < (n + 1) * kn ? g1 - n * kn : kn;
        const uint32_t p = n / np, nl = n - p * np;
        [[maybe_unused]] const uint32_t h = nl / DT;
#if KVQ_PASS == 0
        if (p != act_problem) {
            activation(p);
        }
#endif
#if KVQ_PASS == 1
        // The weights' transposed tile k a unit, only its two faces holding the head's columns (the other columns'
        // products are not kept); a push never crosses c_1's end (the write pointer wraps only when it lands on it).
        const auto& act_cb = get_local_cb_interface(cb_act);
        const uint32_t half0 = G * h / 16, half1 = (G * h + G - 1) / 16;
        for (uint32_t k = k0; k < k1;) {
            const uint32_t to_end = (act_cb.fifo_limit - act_cb.fifo_wr_ptr) / in_tile;
            uint32_t count = k1 - k < ACT_DEPTH ? k1 - k : ACT_DEPTH;
            count = count < to_end ? count : to_end;
            cb_reserve_back(cb_act, count);
            for (uint32_t i = 0; i < count; i++) {
                const uint32_t a = act_cb.fifo_wr_ptr + i * in_tile;
                for (uint32_t half = half0; half <= half1; half++) {
                    noc_async_read(q.get_noc_addr(p * kn + k + i, half * 512), a + half * 512, 512);
                    noc_async_read(q.get_noc_addr(p * kn + k + i, half * 512 + 1024), a + half * 512 + 1024, 512);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_act, count);
            k += count;
        }
#endif
        if (k1 < kn) {
            cb_wait_front(cb_part, 1);
            const uint64_t to = get_noc_addr(fx, fy, get_write_ptr(cb_remote) + slot * part_tile);
            noc_async_write(get_read_ptr(cb_part), to, part_tile);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(fx, fy, part_sem), 1);
            cb_pop_front(cb_part, 1);
            continue;
        }
        if (k0 > 0) {
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(part_sem), parts_first);
            cb_reserve_back(cb_remote, parts_first);
            cb_push_back(cb_remote, parts_first);
        }
#if KVQ_STATS && KVQ_PASS == 1
        if (spread != p) {
            spread_inverse();
            spread = p;
        }
#endif
        cb_wait_front(cb_out, 1);
        const uint32_t l1 = get_read_ptr(cb_out);
#if KVQ_PASS == 0
        if (static_cast<int32_t>(32 * nl + 31) > pos) {
            auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
            const int32_t from = pos < static_cast<int32_t>(32 * nl) ? 0 : pos - static_cast<int32_t>(32 * nl) + 1;
            for (uint32_t r = 0; r < 32; r++) {
                for (uint32_t c = from; c < 32; c++) {
                    tile[face_row(r, c / 16, 64) / 4 + c % 16] = 0xff800000u;
                }
            }
        }
#if KVQ_MASK
        {
            // each half row lands at its DRAM offset's 64-byte phase
            constexpr uint32_t row_bytes = 16 * KVQ_MASK;
            const uint32_t mask_tile0 = problem_arg(p, 2), mask_row = problem_arg(p, 3);
            const uint32_t m = get_write_ptr(tt::CBIndex::c_21), phase = face_row(mask_row, 0, row_bytes) % 64;
            for (uint32_t half = 0; half < 2; half++) {
                noc_async_read(mask.get_noc_addr(mask_tile0 + nl, face_row(mask_row, half, row_bytes)),
                               m + half * 128 + phase, row_bytes);
            }
            noc_async_read_barrier();
            auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
            for (uint32_t c = 0; c < 32; c++) {
                const uint32_t at = m + c / 16 * 128 + phase + c % 16 * KVQ_MASK;
                bool masked;
                if constexpr (KVQ_MASK == 2) {
                    const uint32_t v = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(at);
                    masked = (v & 0x8000u) && ((v >> 7) & 0xffu) >= 227;
                } else {
                    const uint32_t v = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
                    masked = (v & 0x80000000u) && ((v >> 23) & 0xffu) >= 227;
                }
                if (masked) {
                    for (uint32_t r = 0; r < 32; r++) {
                        tile[face_row(r, c / 16, 64) / 4 + c % 16] = 0xff800000u;
                    }
                }
            }
        }
#endif
        noc_async_write(l1, out.get_noc_addr(n), out_tile);
#if KVQ_STATS
        // the masked tile, for the compute kernel's row maxima
        cb_reserve_back(tt::CBIndex::c_24, 1);
        noc_async_read(get_noc_addr(l1), get_write_ptr(tt::CBIndex::c_24), out_tile);
        noc_async_read_barrier();
        cb_push_back(tt::CBIndex::c_24, 1);
#endif
#else
        const uint32_t rows = stage, tile = problem_arg(p, 0) + nl % DT;
        transpose_part(l1, rows, 0, 32, G * h, G * h + G);
        for (uint32_t r = G * h; r < G * h + G; r++) {
            for (uint32_t half = 0; half < 2; half++) {
                const uint32_t at = face_row(r, half, 32);
                noc_async_write(rows + at, out.get_noc_addr(tile, at), 32);
            }
        }
        if (h + 1 == KT / DT) {
            for (uint32_t r = q_heads; r < 32; r++) {
                for (uint32_t half = 0; half < 2; half++) {
                    noc_async_write(MEM_ZEROS_BASE, out.get_noc_addr(tile, face_row(r, half, 32)), 32);
                }
            }
        }
#endif
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
#if KVQ_STATS && KVQ_PASS == 0
    write_maxima();
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
