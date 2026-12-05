// SPDX-License-Identifier: MIT

// Activation ring and output mover of the multi-row GGUF linear (ttggml::gguf_linear_rows). The activation (row blocks
// x KT bf16 tiles) streams through every compute core in chunks of CH tiles, R chunks deep in c_1 (the same L1 address
// on every core), PASSES times over. Collector (runtime arg 0 = 1): a core with no compute at the multicast rectangle's
// NoC 0 start corner (a multicast from inside the rectangle wraps the torus and is slow). Its activation reader fills
// c_1 from DRAM; for each chunk this kernel waits until every compute core has the slot free, multicasts the chunk,
// sets the slot's semaphore to c + 1 with a multicast ordered behind the data, and frees the slot once the data has
// left. Each slot has its own free count: with one count for all, a core running ahead could stand in for one that has
// not freed the slot yet. Compute cores count each slot free on the collector as soon as their compute is done with it,
// up to R chunks ahead, wait for the slot's value and push the chunk to the compute kernel.
// Output tiles (c_16) go out as they come: row block m, this core's N tile j -> output page m * OUT_NT + N0 + j.
// GGUF_LK_SPLIT = 1 (codebook formats): every wait on a compute core serves the reader's lookups (pages GGUF_LK_NC ..
// GGUF_LK_P - 1 of each group posted to c_8, answered on c_9), as gguf_linear_writer.cpp. GGUF_ROWS_SPLIT = 1 (K split):
// NL = output N tiles per row block, the whole ones then the head, and c_16 holds row block 0's whole tiles, then per
// row block m >= 1 its whole tiles and row block m - 1's head, then the last head. A core with a head offers the next
// core each free slot of its 2-page c_18 and pushes a slot to the compute kernel once the partial has landed; a core
// with a tail sends each partial of c_17 into the previous core's c_18 slot (row block % 2) once offered.
// GGUF_ROWS_KPAIR = 1 (with GGUF_ROWS_KBLK, K-paired): the partner is both the next and the previous core: this core
// receives its partner's partials of the row blocks it finishes (m % 2 == HALF), NL a row block, and sends its own of
// the others; its outputs are the row blocks it finishes. Several collectors: each multicasts to its own block; a
// collector with N tiles of its own (runtime arg 0 = 2) is also a compute core and reads its half's chunks itself (after
// the other args: MC, KB, the input's K tiles a row block, the half's first K tile).
// Runtime args: 0 = collector (1), compute core (0) or both (2), 1 = input address (collectors only), 2 = output
// address, 3..6 = multicast rectangle (NoC 0 x / y start, x / y end), 7 = cores in it, 8 = compute cores, 9 / 10 =
// collector NoC 0 x / y, 11 = row blocks, 12 = NL, 13 = N0, 14 = OUT_NT, then (GGUF_ROWS_SPLIT) head, next core x / y,
// tail, previous core x / y, then (GGUF_ROWS_KBLK) the core's first and end row block (its outputs: those row blocks'
// NL tiles, row block major), then (GGUF_ROWS_KPAIR) HALF, partner x / y, then (GGUF_LK_SPLIT) the level table address
// and a DRAM bank. Compile args: 0 = K tiles, 1 = CH, 2 = R, 3 = first free semaphore id, 4 = first slot semaphore id
// (R of each), 5 = NP, 6 = PASSES, then the input and output TensorAccessorArgs.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "gguf/gguf_iq_lookup.h"

#ifndef GGUF_LK_SPLIT
#define GGUF_LK_SPLIT 0
#endif
#ifndef GGUF_LK_VARIANT
#define GGUF_LK_VARIANT 1
#endif
#ifndef GGUF_LK_TABLE
#define GGUF_LK_TABLE 256
#endif
#ifndef GGUF_ROWS_SPLIT
#define GGUF_ROWS_SPLIT 0
#endif
#ifndef GGUF_ROWS_KBLK
#define GGUF_ROWS_KBLK 0
#endif
#ifndef GGUF_ROWS_KPAIR
#define GGUF_ROWS_KPAIR 0
#endif
#ifndef GGUF_ROWS_PART_SEM
#define GGUF_ROWS_PART_SEM 0
#endif

#if GGUF_LK_SPLIT
constexpr std::uint32_t lk_bytes = GGUF_LK_TABLE * 2;
constexpr bool lk_local = lk_bytes <= lk_local_max_bytes;
alignas(4) std::uint16_t level_table[lk_local ? GGUF_LK_TABLE : 2];  // local data RAM, else c_10
#endif

void kernel_main() {
    const std::uint32_t role = get_arg_val<std::uint32_t>(0);  // 0 compute core, 1 collector, 2 both (K-paired)
    const bool collector = role == 1;
    const std::uint32_t out_addr = get_arg_val<std::uint32_t>(2);
    const std::uint32_t mc_x0 = get_arg_val<std::uint32_t>(3);
    const std::uint32_t mc_y0 = get_arg_val<std::uint32_t>(4);
    const std::uint32_t mc_x1 = get_arg_val<std::uint32_t>(5);
    const std::uint32_t mc_y1 = get_arg_val<std::uint32_t>(6);
    const std::uint32_t mc_cores = get_arg_val<std::uint32_t>(7);
    const std::uint32_t others = get_arg_val<std::uint32_t>(8);
    const std::uint32_t col_x = get_arg_val<std::uint32_t>(9);
    const std::uint32_t col_y = get_arg_val<std::uint32_t>(10);
    const std::uint32_t rows = get_arg_val<std::uint32_t>(11);
    const std::uint32_t nl = get_arg_val<std::uint32_t>(12);
    const std::uint32_t n0 = get_arg_val<std::uint32_t>(13);
    const std::uint32_t out_nt = get_arg_val<std::uint32_t>(14);
    constexpr std::uint32_t KT = get_compile_time_arg_val(0);
    constexpr std::uint32_t CH = get_compile_time_arg_val(1);
    constexpr std::uint32_t R = get_compile_time_arg_val(2);
    constexpr std::uint32_t free_id0 = get_compile_time_arg_val(3);
    constexpr std::uint32_t slot_id0 = get_compile_time_arg_val(4);
    constexpr std::uint32_t NP = get_compile_time_arg_val(5);
    constexpr std::uint32_t PASSES = get_compile_time_arg_val(6);
    constexpr auto in_args = TensorAccessorArgs<7>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr std::uint32_t tile_bytes = 2048;
    static_assert(KT % CH == 0, "whole chunks per row block");

    Noc noc;
    CircularBuffer act(tt::CBIndex::c_1);
    const std::uint32_t chunks = PASSES * rows * (KT / CH);

    if (collector) {
        // c_1 holds the chunks this core's activation reader (gguf_linear_rows_act_reader.cpp) has read. Each goes out
        // once every compute core has its slot free; its slot goes back to the reader once the data has left.
        const MulticastEndpoint grid;
        for (std::uint32_t c = 0; c < chunks; c++) {
            act.wait_front(CH);
            const std::uint32_t slot_addr = act.get_read_ptr();
            Semaphore slot(slot_id0 + c % R);
            Semaphore freed(free_id0 + c % R);
            while (freed.value() < (c / R + 1) * others) {
            }
            noc.async_writes_flushed();  // the slot semaphore's previous value has left this core
            noc.async_write_multicast(
                CoreLocalMem<std::uint32_t>(slot_addr),
                grid,
                CH * tile_bytes,
                mc_cores - 1,
                {},
                {.noc_x_start = mc_x0, .noc_y_start = mc_y0, .noc_x_end = mc_x1, .noc_y_end = mc_y1,
                 .addr = slot_addr},
                true);
            slot.set(c + 1);
            slot.set_multicast(noc, mc_x0, mc_y0, mc_x1, mc_y1, mc_cores - 1);
            noc.async_writes_flushed();
            act.pop_front(CH);
        }
        noc.async_write_barrier();
        return;
    }

    CircularBuffer out(tt::CBIndex::c_16);
    const auto dst = TensorAccessor(out_args, out_addr);
#if GGUF_LK_SPLIT
    const std::uint16_t* lk_l1 = level_table;
    {
        CircularBuffer table(tt::CBIndex::c_10);
        const AllocatorBank<AllocatorBankType::DRAM> dram;
        constexpr std::uint32_t at = 15 + 6 * GGUF_ROWS_SPLIT + 2 * GGUF_ROWS_KBLK + 3 * GGUF_ROWS_KPAIR;
        const std::uint32_t table_addr = get_arg_val<std::uint32_t>(at);
        const std::uint32_t bank = get_arg_val<std::uint32_t>(at + 1);
        noc.async_read(dram, table, lk_bytes, {.bank_id = bank, .addr = table_addr}, {});
        noc.async_read_barrier();
        if constexpr (lk_local) {
            const auto* t = reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(table.get_write_ptr());
            auto* l = reinterpret_cast<std::uint32_t*>(level_table);
            for (std::uint32_t i = 0; i < lk_bytes / 4; i++) {
                l[i] = t[i];
            }
        } else {
            invalidate_l1_cache();
            lk_l1 = reinterpret_cast<const std::uint16_t*>(table.get_write_ptr());
        }
    }
    CircularBuffer lk_req(tt::CBIndex::c_8), lk_ack(tt::CBIndex::c_9);
    auto serve = [&]() {
        if (lk_req.pages_available_at_front(1)) {
            const std::uint32_t at0 = *reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(lk_req.get_read_ptr());
            lk_req.pop_front(1);
            asm volatile("" ::: "memory");
            for (std::uint32_t q = GGUF_LK_NC; q < GGUF_LK_P; q++) {
                const std::uint32_t at = at0 + q / GGUF_LK_PARTS * GGUF_LK_PAGE;
                lookup_tile<GGUF_LK_VARIANT>(
                    reinterpret_cast<const std::uint8_t*>(at + GGUF_LK_REC),
                    lk_l1,
                    reinterpret_cast<volatile std::uint32_t*>(at),
                    q % GGUF_LK_PARTS,
                    GGUF_LK_PARTS);
            }
            lk_ack.reserve_back(1);
            lk_ack.push_back(1);
        }
    };
#else
    auto serve = []() {};
#endif

#if GGUF_ROWS_KBLK
    // K-blocked: this core's row blocks m0 .. m1 - 1 (args 15 / 16), its NL tiles of each, row block major
    const std::uint32_t m0 = get_arg_val<std::uint32_t>(15), m1 = get_arg_val<std::uint32_t>(16);
#if GGUF_ROWS_KPAIR
    // K-paired: of those, the ones of this half's parity (from `first`, every second)
    const std::uint32_t half = get_arg_val<std::uint32_t>(17);
    const std::uint32_t first = m0 + (m0 % 2 != half);
    const std::uint32_t mine = first < m1 ? (m1 - first + 1) / 2 : 0;
    const std::uint32_t outs = mine * nl;
#else
    const std::uint32_t outs = (m1 - m0) * nl;
#endif
#else
    const std::uint32_t outs = rows * nl;
#endif
    std::uint32_t written = 0;
    std::uint32_t j0 = 0, m = 0, j = 0;  // next output: pass's first N tile, row block, tile in the pass
    const std::uint32_t head = GGUF_ROWS_SPLIT ? get_arg_val<std::uint32_t>(15) : 0;
    const std::uint32_t whole = nl - head;
    auto drain = [&]() {
        while (written < outs && out.pages_available_at_front(1)) {
            std::uint32_t page = m * out_nt + n0 + j0 + j;
#if GGUF_ROWS_KPAIR
            page = (first + 2 * (written / nl)) * out_nt + n0 + written % nl;
#elif GGUF_ROWS_KBLK
            page = (m0 + written / nl) * out_nt + n0 + written % nl;
#endif
            if constexpr (GGUF_ROWS_SPLIT) {
                // after row block 0's whole tiles, groups of NL: row block qm's whole tiles, row block qm - 1's head
                const std::uint32_t q = written < whole ? 0 : written - whole;
                const std::uint32_t qm = 1 + q / nl, r = q % nl;
                if (written < whole) {
                    page = n0 + written;
                } else if (qm == rows) {
                    page = (rows - 1) * out_nt + n0 + whole;  // the last head
                } else {
                    page = (r < whole ? qm : qm - 1) * out_nt + n0 + r;
                }
            }
            noc.async_write(out, dst, tile_bytes, {}, {.page_id = page});
            noc.async_writes_flushed();
            out.pop_front(1);
            written++;
            const std::uint32_t np = nl - j0 < NP ? nl - j0 : NP;
            if (++j == np) {
                j = 0;
                if (++m == rows) {
                    m = 0;
                    j0 += NP;
                }
            }
        }
    };
#if GGUF_ROWS_SPLIT || GGUF_ROWS_KPAIR
#if GGUF_ROWS_SPLIT
    // a partial a row block from the next core (head), to the previous core (tail)
    const std::uint32_t recv_n = head ? rows : 0, send_n = get_arg_val<std::uint32_t>(18) != 0 ? rows : 0;
    const std::uint32_t next_x = get_arg_val<std::uint32_t>(16), next_y = get_arg_val<std::uint32_t>(17);
    const std::uint32_t prev_x = get_arg_val<std::uint32_t>(19), prev_y = get_arg_val<std::uint32_t>(20);
#else
    // the partner's partials of this core's row blocks in, this core's of the partner's out
    const std::uint32_t recv_n = outs, send_n = (m1 - m0 - mine) * nl;
    const std::uint32_t next_x = get_arg_val<std::uint32_t>(18), next_y = get_arg_val<std::uint32_t>(19);
    const std::uint32_t prev_x = next_x, prev_y = next_y;
#endif
    constexpr std::uint32_t part_bytes = 4096;  // a 32 x 32 fp32 tile
    CircularBuffer part(tt::CBIndex::c_17), remote(tt::CBIndex::c_18);
    Semaphore landed(GGUF_ROWS_PART_SEM), offered(GGUF_ROWS_PART_SEM + 1);
    const std::uint32_t remote_base = remote.get_write_ptr();  // c_18's first slot, the same on every core
    const UnicastEndpoint previous;
    std::uint32_t promised = 0, received = 0, sent = 0;  // slots offered, partials in, partials out
    auto exchange = [&]() {
        while (promised < recv_n && remote.pages_reservable_at_back(promised - received + 1)) {
            offered.up(noc, next_x, next_y, 1);
            promised++;
        }
        while (received < promised && landed.value() > received) {
            remote.reserve_back(1);
            remote.push_back(1);
            received++;
        }
        if (sent < send_n && part.pages_available_at_front(1) && offered.value() > sent) {
            noc.async_write(
                part,
                previous,
                part_bytes,
                {},
                {.noc_x = prev_x, .noc_y = prev_y, .addr = remote_base + sent % 2 * part_bytes});
            noc.async_write_barrier();  // the partial has landed before it is counted
            landed.up(noc, prev_x, prev_y, 1);
            part.pop_front(1);
            sent++;
        }
    };
    auto exchanged = [&]() { return received == recv_n && sent == send_n; };
#else
    auto exchange = []() {};
    auto exchanged = []() { return true; };
#endif
    auto idle = [&]() {
        serve();
        drain();
        exchange();
    };

    // chunks this core has counted free on the collector
    std::uint32_t posted = 0;
    auto post_frees = [&](std::uint32_t c) {  // c: the chunk reserved (free) and waited for
        while (posted < chunks && posted < c + R && act.pages_reservable_at_back((posted - c + 1) * CH)) {
            Semaphore(free_id0 + posted % R).up(noc, col_x, col_y, 1);
            posted++;
        }
    };
#if GGUF_ROWS_KPAIR
    if (role == 2) {
        // A sender that also computes: it reads its half's chunks (the activation reader's order) into the ring itself,
        // each one chunk ahead of the multicast, once its compute kernel and the block's other cores have the slot free;
        // after a chunk's multicast it pushes the chunk to its own compute kernel.
        constexpr std::uint32_t at = 15 + 2 + 3 + 2 * GGUF_LK_SPLIT;
        const std::uint32_t mc = get_arg_val<std::uint32_t>(at), kb = get_arg_val<std::uint32_t>(at + 1);
        const std::uint32_t row = get_arg_val<std::uint32_t>(at + 2), k_lo = get_arg_val<std::uint32_t>(at + 3);
        const auto in = TensorAccessor(in_args, get_arg_val<std::uint32_t>(1));
        const MulticastEndpoint grid;
        const std::uint32_t base = act.get_write_ptr();  // slot s at base + s CH tiles on every core of the block
        std::uint32_t cs = m0, k0 = 0, mm = m0, kk = 0;  // the next chunk to read: M chunk, K block, row block, K tile
        auto issue = [&](std::uint32_t c) {
            Semaphore freed(free_id0 + c % R);
            // chunk c - 1 (if any) is reserved but not yet pushed: slots c - 1 and c free from the write pointer
            while (!act.pages_reservable_at_back((c > 0 ? 2 : 1) * CH) || freed.value() < (c / R + 1) * others) {
                idle();
            }
            const std::uint32_t addr = base + c % R * CH * tile_bytes;
            for (std::uint32_t i = 0; i < CH; i++) {
                noc.async_read(in, CoreLocalMem<std::uint32_t>(addr + i * tile_bytes), tile_bytes,
                               {.page_id = mm * row + k_lo + kk + i}, {});
            }
            const std::uint32_t ce = m1 - cs < mc ? m1 : cs + mc, k1 = KT - k0 < kb ? KT : k0 + kb;
            if ((kk += CH) == k1) {
                kk = k0;
                if (++mm == ce) {
                    mm = cs;
                    if ((k0 = kk = k1) == KT) {
                        k0 = kk = 0;
                        mm = cs = ce;
                    }
                }
            }
        };
        issue(0);
        for (std::uint32_t c = 0; c < chunks; c++) {
            noc.async_read_barrier();  // chunk c (the only reads in flight)
            const std::uint32_t addr = base + c % R * CH * tile_bytes;
            Semaphore slot(slot_id0 + c % R);
            noc.async_writes_flushed();  // the slot semaphore's previous value has left this core
            noc.async_write_multicast(
                CoreLocalMem<std::uint32_t>(addr),
                grid,
                CH * tile_bytes,
                mc_cores - 1,
                {},
                {.noc_x_start = mc_x0, .noc_y_start = mc_y0, .noc_x_end = mc_x1, .noc_y_end = mc_y1, .addr = addr},
                true);
            slot.set(c + 1);
            slot.set_multicast(noc, mc_x0, mc_y0, mc_x1, mc_y1, mc_cores - 1);
            if (c + 1 < chunks) {
                issue(c + 1);
            }
            noc.async_writes_flushed();
            act.reserve_back(CH);
            act.push_back(CH);
            idle();
        }
    } else
#endif
    for (std::uint32_t c = 0; c < chunks; c++) {
        while (!act.pages_reservable_at_back(CH)) {
            idle();
        }
        act.reserve_back(CH);
        Semaphore slot(slot_id0 + c % R);
        post_frees(c);
        while (slot.value() < c + 1) {
            idle();
            post_frees(c);
        }
        act.push_back(CH);
        idle();
    }
    while (written < outs || !exchanged()) {
        idle();
    }
    noc.async_write_barrier();
    noc.async_atomic_barrier();
}
