// SPDX-License-Identifier: MIT

// Activation and output mover of the GGUF linear op (ttggml::gguf_linear). Every compute core holds the whole
// activation row block (KT bf16 tiles in c_1, same L1 address on every core; GGUF_ACT_PAGE = 1024: the upper two
// faces of each tile). One collector core reads it from the input tensor (any TensorAccessor layout) chunk by chunk,
// multicasts each chunk and raises the chunk count in the grid's semaphore with a multicast set ordered behind the
// data; the other cores push each chunk to the compute kernel once the count reaches it. Per segment of this core
// (gguf_linear_compute.cpp): role 0 writes the bf16 output tile (c_16); role 1 sends the fp32 partial (c_17) into its
// slot of the finishing core's c_18 and counts it on that core's partial semaphore; role 2 copies its fp32 partial
// into this core's c_20; role 3 waits for its partials, hands them in c_18 to the compute kernel and writes the
// finished output tile.
// GGUF_LK_SPLIT = 1 (codebook formats): while waiting, this core looks up parts GGUF_LK_NC .. GGUF_LK_P - 1 of each
// group the reader posts to c_8 and answers on c_9; every wait polls. The level table comes through c_10.
// GGUF_PREP_W = 1 (prepared formats): the same waits prepare each scale block the reader posts to c_8 and answer on
// c_9. The collector also serves them during its activation reads and multicasts.
// GGUF_ACT_COLS = 2 (dense op): two collectors, one writer per NoC; collector 1 streams the even chunks (semaphore of
// compile arg 2), collector 2 the odd ones (GGUF_ACT_SEM2).
// Runtime args: 0 = collector (0, 1, or 2 for the second), 1 = input address, 2 = output address, 3..6 = multicast
// rectangle (NoC x / y start, x / y end, in the collector's NoC order), 7 = cores in it, 8 = segments, then per segment
// four words: role 1 = c_18 slot, 1, finishing core NoC x, y; else output page, role, partials (role 3), 0; then
// (GGUF_LK_SPLIT) the level table address and this core's DRAM bank.
// Compile args: 0 = K tiles, 1 = tiles per chunk, 2 = activation semaphore id, 3 = partial semaphore id, then the
// input and output TensorAccessorArgs.
// GGUF_GROUPS = 1 (an expert stack, ttggml::gguf_linear_experts): the above once per group whose stick is not 0xFFFF,
// in group order, on the group's row block of the input (GGUF_SHARED = 1: one block for every group, streamed once)
// into output row block g. c_1 holds two row blocks: the collector waits for the free count (raised by each core)
// before streaming a group's. A finishing core takes room for a group's partials in c_18 (two groups' worth of
// GGUF_PMAX pages) before the sending cores go on (credit count on each). GGUF_RESIDENT = 1: all row blocks and
// partials fit L1, so the blocks stream first and each segment then runs for every group, with no free or credit
// counts. After the level table words: sticks address, its row, groups per call, output N tiles, the collector's NoC
// x / y, the compute cores other than the collector, then per role 3 segment its partials' cores' NoC x / y.
// Compile args after the accessors: free semaphore id, credit semaphore id, the sticks' TensorAccessorArgs.
// GGUF_ADDEND = 1 (one weight): for each output tile this core finishes (roles 0 and 3), the addend's tile into c_21
// before the output is waited for; its TensorAccessorArgs after the output's, its address the last runtime arg (after the
// level table words).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "gguf/gguf_fmt_prep.h"
#include "gguf/gguf_iq_lookup.h"

#ifndef GGUF_LK_SPLIT
#define GGUF_LK_SPLIT 0
#endif

#ifndef GGUF_PREP_W
#define GGUF_PREP_W 0
#endif

#ifndef GGUF_LK_VARIANT
#define GGUF_LK_VARIANT 1  // gguf_iq_lookup.h variant
#endif
#ifndef GGUF_LK_TABLE
#define GGUF_LK_TABLE 256  // level table entries
#endif

#ifndef GGUF_ACT_COLS
#define GGUF_ACT_COLS 1
#endif
#ifndef GGUF_ADDEND
#define GGUF_ADDEND 0
#endif

#ifndef GGUF_ACT_PAGE
#define GGUF_ACT_PAGE 2048  // activation bytes a tile in c_1
#endif

#ifndef GGUF_GROUPS
#define GGUF_GROUPS 0
#endif
#ifndef GGUF_SHARED
#define GGUF_SHARED 0
#endif
#ifndef GGUF_PMAX
#define GGUF_PMAX 1  // GGUF_GROUPS: c_18 pages per group
#endif
#ifndef GGUF_RESIDENT
#define GGUF_RESIDENT 0
#endif
#ifndef GGUF_STACKED
#define GGUF_STACKED 0  // one token's k slots side by side: the one row block, the segments once, rows by slot
#endif
#ifndef GGUF_DIAG
#define GGUF_DIAG 0  // GGUF_STACKED: slot q's result is row q of its tile (the block holds one row a slot), else row 0
#endif
#ifndef GGUF_GLU
#define GGUF_GLU 0  // GGUF_STACKED: the GLU epilogue; a partial is two fp32 tiles (gate, up)
#endif

#if GGUF_LK_SPLIT
constexpr std::uint32_t lk_bytes = GGUF_LK_TABLE * 2;
constexpr bool lk_local = lk_bytes <= lk_local_max_bytes;
alignas(4) std::uint16_t level_table[lk_local ? GGUF_LK_TABLE : 2];  // local data RAM, else c_10
#endif

#ifndef GGUF_DYN_NOC
#define GGUF_DYN_NOC 0
#endif

// GGUF_DYN_NOC = 1 (DM_DYNAMIC_NOC): the NoC the reader (gguf_linear_reader.cpp) does not use on this core.
Noc writer_noc() { return GGUF_DYN_NOC ? Noc(1 - get_absolute_logical_x() % 2) : Noc(); }

void kernel_main() {
    const std::uint32_t col_id = get_arg_val<std::uint32_t>(0);
    const bool collector = col_id == 1;
    const std::uint32_t in_addr = get_arg_val<std::uint32_t>(1);
    const std::uint32_t out_addr = get_arg_val<std::uint32_t>(2);
    const std::uint32_t mc_x0 = get_arg_val<std::uint32_t>(3);
    const std::uint32_t mc_y0 = get_arg_val<std::uint32_t>(4);
    const std::uint32_t mc_x1 = get_arg_val<std::uint32_t>(5);
    const std::uint32_t mc_y1 = get_arg_val<std::uint32_t>(6);
    const std::uint32_t mc_cores = get_arg_val<std::uint32_t>(7);
    const std::uint32_t segments = get_arg_val<std::uint32_t>(8);
    constexpr std::uint32_t KT = get_compile_time_arg_val(0);
    constexpr std::uint32_t CH = get_compile_time_arg_val(1);
    constexpr std::uint32_t sem_id = get_compile_time_arg_val(2);
    constexpr std::uint32_t part_sem_id = get_compile_time_arg_val(3);
    constexpr auto in_args = TensorAccessorArgs<4>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr std::uint32_t tile_bytes = 2048;

    Noc noc = writer_noc();
    CircularBuffer act(tt::CBIndex::c_1);
    CircularBuffer out(tt::CBIndex::c_16);
    CircularBuffer part(tt::CBIndex::c_17);
    CircularBuffer remote(tt::CBIndex::c_18);
    CircularBuffer own(tt::CBIndex::c_20);
    Semaphore chunks(sem_id);
#if GGUF_ACT_COLS == 2
    Semaphore chunks2(GGUF_ACT_SEM2);
#endif
    Semaphore partials(part_sem_id);
    constexpr std::uint32_t part_tiles = GGUF_GLU ? 2 : 1;
    constexpr std::uint32_t part_bytes = 4096 * part_tiles;
    const std::uint32_t remote_addr = remote.get_write_ptr();  // the same L1 address on every compute core
    const std::uint32_t me_x = my_x[noc.get_noc_id()], me_y = my_y[noc.get_noc_id()];
    const auto in = TensorAccessor(in_args, in_addr);
    const auto dst = TensorAccessor(out_args, out_addr);
#if GGUF_ADDEND
    static_assert(!GGUF_GROUPS && !GGUF_STACKED, "an addend needs one weight");
    constexpr auto add_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto addend = TensorAccessor(add_args, get_arg_val<std::uint32_t>(9 + 4 * segments + (GGUF_LK_SPLIT ? 2 : 0)));
    CircularBuffer add_cb(tt::CBIndex::c_21);
#endif

#if GGUF_LK_SPLIT
    const std::uint16_t* lk_l1 = level_table;
    {
        CircularBuffer table(tt::CBIndex::c_10);
        const AllocatorBank<AllocatorBankType::DRAM> dram;
        const std::uint32_t table_addr = get_arg_val<std::uint32_t>(9 + 4 * segments);
        const std::uint32_t bank = get_arg_val<std::uint32_t>(10 + 4 * segments);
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
#elif GGUF_PREP_W
    CircularBuffer prep_req(tt::CBIndex::c_8), prep_ack(tt::CBIndex::c_9);
    auto serve = [&]() {
        if (prep_req.pages_available_at_front(1)) {
            invalidate_l1_cache();  // the address word, and the scale page the NoC wrote into a reused buffer
            const std::uint32_t at = *reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(prep_req.get_read_ptr());
            prep_req.pop_front(1);
            gguf_prep::prepare<GGUF_PREP_RAW, GGUF_PREP_F16>(reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(at));
            asm volatile("fence" ::: "memory");  // the block before the answer the reader copies it on
            prep_ack.reserve_back(1);
            prep_ack.push_back(1);
        }
    };
#else
    auto serve = []() {};
#endif
    // The collector's waits on its activation reads and multicast. Without preps or lookups to serve they are plain
    // barriers: the polling form alone grows the kernel and slows iq4_xs on wide grids.
#if GGUF_LK_SPLIT || GGUF_PREP_W
    auto reads_done = [&]() {
        while (!(noc_mode == DM_DYNAMIC_NOC ? (invalidate_l1_cache(), ncrisc_dynamic_noc_reads_flushed(noc.get_noc_id()))
                                            : ncrisc_noc_reads_flushed(noc.get_noc_id()))) {
            serve();
        }
        noc.async_read_barrier();
    };
    auto writes_sent = [&]() {
        while (!(noc_mode == DM_DYNAMIC_NOC
                     ? (invalidate_l1_cache(), ncrisc_dynamic_noc_nonposted_writes_sent(noc.get_noc_id()))
                     : ncrisc_noc_nonposted_writes_sent(noc.get_noc_id()))) {
            serve();
        }
        noc.async_writes_flushed();
    };
#define GGUF_READS_DONE() reads_done()
#define GGUF_WRITES_SENT() writes_sent()
#else
#define GGUF_READS_DONE() noc.async_read_barrier()
#define GGUF_WRITES_SENT() noc.async_writes_flushed()
#endif
    auto wait_front = [&](CircularBuffer& cb, std::uint32_t pages = 1) {
        while (!cb.pages_available_at_front(pages)) {
            serve();
        }
    };
    auto reserve = [&](CircularBuffer& cb, std::uint32_t pages) {
        while (!cb.pages_reservable_at_back(pages)) {
            serve();
        }
        cb.reserve_back(pages);
    };

    // The groups that run (GGUF_GROUPS), else one: the output row block of each, in order; the count to the compute
    // kernel through c_4.
    std::uint32_t runs = 1, nt_out = 0;
    volatile tt_l1_ptr std::uint16_t* row_of = nullptr;
#if GGUF_GROUPS
    const std::uint32_t ga = 9 + 4 * segments + (GGUF_LK_SPLIT ? 2 : 0);
    {
        constexpr auto sticks_args = TensorAccessorArgs<out_args.next_compile_time_args_offset() + 2>();
        CircularBuffer ids(tt::CBIndex::c_5), count(tt::CBIndex::c_4);  // c_3 is the reader's
        const std::uint32_t per_call = get_arg_val<std::uint32_t>(ga + 2);
        noc.async_read(
            TensorAccessor(sticks_args, get_arg_val<std::uint32_t>(ga)),
            CoreLocalMem<std::uint32_t>(ids.get_write_ptr()),
            2 * per_call,
            {.page_id = get_arg_val<std::uint32_t>(ga + 1)},
            {});
        noc.async_read_barrier();
        invalidate_l1_cache();
        row_of = reinterpret_cast<volatile tt_l1_ptr std::uint16_t*>(ids.get_write_ptr());
        runs = 0;
        for (std::uint32_t g = 0; g < per_call; g++) {
            if (row_of[g] != 0xFFFF) {
                row_of[runs++] = g;
            }
        }
        count.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(count.get_write_ptr()) = runs;
        count.push_back(1);
        nt_out = get_arg_val<std::uint32_t>(ga + 3);
    }
    constexpr std::uint32_t free_sem_id = get_compile_time_arg_val(out_args.next_compile_time_args_offset());
    constexpr std::uint32_t credit_sem_id = get_compile_time_arg_val(out_args.next_compile_time_args_offset() + 1);
    Semaphore free_slots(free_sem_id), credits(credit_sem_id);
    const std::uint32_t col_x = get_arg_val<std::uint32_t>(ga + 4), col_y = get_arg_val<std::uint32_t>(ga + 5);
    const std::uint32_t others = get_arg_val<std::uint32_t>(ga + 6);  // compute cores other than the collector
    // The cores whose partials role 3 segment s adds: args from ga + 7 on, in segment order.
    auto senders = [&](std::uint32_t s) {
        std::uint32_t at = ga + 7;
        for (std::uint32_t q = 0; q < s; q++) {
            if (get_arg_val<std::uint32_t>(10 + 4 * q) == 3) {
                at += 2 * get_arg_val<std::uint32_t>(11 + 4 * q);
            }
        }
        return at;
    };
#endif
    std::uint32_t c = 0;  // chunks streamed so far
    // Group r's row block into c_1, chunk by chunk (GGUF_SHARED: the one block, once).
    auto stream = [&](std::uint32_t r) {
        const std::uint32_t row = GGUF_GROUPS ? row_of[r] : r;
        reserve(act, KT);  // chunks are pushed as they land
        const std::uint32_t base = act.get_write_ptr();
#if GGUF_GROUPS && !GGUF_RESIDENT
        if (!GGUF_SHARED && !collector) {
            free_slots.up(noc, col_x, col_y, 1);
        } else if (!GGUF_SHARED) {
            while (free_slots.value() < (r + 1) * others) {
                serve();
            }
        }
#endif
        const std::uint32_t first = (GGUF_SHARED ? 0 : row) * KT;
        // Reads and writes are tracked apart, so the read barrier covers only the chunk about to go out.
        auto issue_reads = [&](std::uint32_t k0) {
            const std::uint32_t n = KT - k0 < CH ? KT - k0 : CH;
            for (std::uint32_t kt = k0; kt < k0 + n; kt++) {
                const CoreLocalMem<std::uint32_t> to(base + kt * GGUF_ACT_PAGE);
                noc.async_read(in, to, GGUF_ACT_PAGE, {.page_id = first + kt}, {});
            }
        };
#if GGUF_ACT_COLS == 2
        constexpr std::uint32_t NCH = (KT + CH - 1) / CH;
        if (col_id && col_id - 1 < NCH) {
            issue_reads((col_id - 1) * CH);
        }
        for (std::uint32_t q = 0; q < NCH; q++) {
            const std::uint32_t k0 = q * CH, n = KT - k0 < CH ? KT - k0 : CH;
            auto& sem = q % 2 ? chunks2 : chunks;
            if (col_id == 1 + q % 2) {
                GGUF_READS_DONE();
                GGUF_WRITES_SENT();
                const MulticastEndpoint grid;
                noc.async_write_multicast(
                    CoreLocalMem<std::uint32_t>(base + k0 * GGUF_ACT_PAGE),
                    grid,
                    n * GGUF_ACT_PAGE,
                    mc_cores - 1,
                    {},
                    {.noc_x_start = mc_x0, .noc_y_start = mc_y0, .noc_x_end = mc_x1, .noc_y_end = mc_y1,
                     .addr = base + k0 * GGUF_ACT_PAGE},
                    true);
                sem.set(q / 2 + 1);
                sem.set_multicast(noc, mc_x0, mc_y0, mc_x1, mc_y1, mc_cores - 1);
                if (q + 2 < NCH) {
                    issue_reads(k0 + 2 * CH);
                }
            } else {
                while (sem.value() < q / 2 + 1) {
                    serve();
                }
            }
            act.push_back(n);
        }
        return;
#endif
        if (collector) {
            issue_reads(0);
        }
        for (std::uint32_t k0 = 0; k0 < KT; k0 += CH) {
            const std::uint32_t n = KT - k0 < CH ? KT - k0 : CH;
            c++;
            if (collector) {
                GGUF_READS_DONE();
                if (mc_cores > 1) {
                    GGUF_WRITES_SENT();  // the previous count has left this core before it is overwritten
                    const MulticastEndpoint grid;
                    noc.async_write_multicast(
                        CoreLocalMem<std::uint32_t>(base + k0 * GGUF_ACT_PAGE),
                        grid,
                        n * GGUF_ACT_PAGE,
                        mc_cores - 1,
                        {},
                        {.noc_x_start = mc_x0, .noc_y_start = mc_y0, .noc_x_end = mc_x1, .noc_y_end = mc_y1,
                         .addr = base + k0 * GGUF_ACT_PAGE},
                        true);
                    chunks.set(c);
                    chunks.set_multicast(noc, mc_x0, mc_y0, mc_x1, mc_y1, mc_cores - 1);
                }
                if (k0 + CH < KT) {
                    issue_reads(k0 + CH);
                }
            } else {
                while (chunks.value() < c) {
                    serve();
                }
            }
            act.push_back(n);
        }
    };
#if GGUF_GLU && (!GGUF_STACKED || GGUF_GROUPS)
#error "GGUF_GLU runs on the stacked form only"
#endif
#if GGUF_STACKED
    // after the level table words: N tiles a slot and slots; c_6 is zeros (the output rows past the slots)
    const std::uint32_t slot_tiles = get_arg_val<std::uint32_t>(9 + 4 * segments + (GGUF_LK_SPLIT ? 2 : 0));
    const std::uint32_t slots = get_arg_val<std::uint32_t>(10 + 4 * segments + (GGUF_LK_SPLIT ? 2 : 0));
    CircularBuffer zeros(tt::CBIndex::c_6);
    {
        auto* z = reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(zeros.get_read_ptr());
        for (std::uint32_t i = 0; i < 1024 / 4; i++) {
            z[i] = 0;
        }
    }
#endif
    // Segment s of group r: c_18 holds GGUF_PMAX pages a group, two groups' worth (every group's: GGUF_RESIDENT).
    auto segment = [&](std::uint32_t s, std::uint32_t r) {
        const std::uint32_t row = GGUF_GROUPS ? row_of[r] : 0;
        const std::uint32_t slab = GGUF_GROUPS ? (GGUF_RESIDENT ? r : r % 2) * GGUF_PMAX : 0;
        const std::uint32_t n = get_arg_val<std::uint32_t>(9 + 4 * s);
        const std::uint32_t role = get_arg_val<std::uint32_t>(10 + 4 * s);
        if (role == 1) {
            const std::uint32_t slot = slab + n;
            const std::uint32_t fx = get_arg_val<std::uint32_t>(11 + 4 * s);
            const std::uint32_t fy = get_arg_val<std::uint32_t>(12 + 4 * s);
            const UnicastEndpoint finisher;
            wait_front(part, part_tiles);
#if GGUF_GROUPS && !GGUF_RESIDENT
            while (credits.value() < r + 1) {
                serve();
            }
#endif
            const std::uint32_t to = remote_addr + slot * part_bytes;
            noc.async_write(part, finisher, part_bytes, {}, {.noc_x = fx, .noc_y = fy, .addr = to});
            noc.async_write_barrier();  // the partial has landed before it is counted
            partials.up(noc, fx, fy, 1);
            part.pop_front(part_tiles);
            return;
        }
        if (role == 2) {
            const UnicastEndpoint self;
            wait_front(part, part_tiles);
            reserve(own, part_tiles);
            const std::uint32_t to = own.get_write_ptr();
            noc.async_write(part, self, part_bytes, {}, {.noc_x = me_x, .noc_y = me_y, .addr = to});
            noc.async_write_barrier();
            own.push_back(part_tiles);
            part.pop_front(part_tiles);
            return;
        }
#if GGUF_ADDEND
        reserve(add_cb, 1);
        noc.async_read(addend, CoreLocalMem<std::uint32_t>(add_cb.get_write_ptr()), tile_bytes, {.page_id = n}, {});
        GGUF_READS_DONE();
        add_cb.push_back(1);
#endif
        if (role == 3) {
            const std::uint32_t parts = get_arg_val<std::uint32_t>(11 + 4 * s);
            while (partials.value() < (GGUF_RESIDENT ? runs : r + 1) * parts) {
                serve();
            }
            if constexpr (!GGUF_GROUPS || GGUF_RESIDENT) {
                reserve(remote, GGUF_GROUPS ? GGUF_PMAX : parts * part_tiles);
            }
            remote.push_back(GGUF_GROUPS ? GGUF_PMAX : parts * part_tiles);
        }
        wait_front(out);
#if GGUF_STACKED
        // Stacked N tile n is slot q's N tile n % slot_tiles: its result goes into row q of that output tile (two
        // 32-byte face halves); slot 0 also writes zeros to the rows past the slots.
        const std::uint32_t q = n / slot_tiles, from = GGUF_DIAG ? q : 0;
        auto face_row = [](std::uint32_t r, std::uint32_t half) { return (r / 16 * 2 + half) * 512 + r % 16 * 32; };
        for (std::uint32_t half = 0; half < 2; half++) {
            noc.async_write(out, dst, 32, {.offset_bytes = face_row(from, half)},
                            {.page_id = n % slot_tiles, .offset_bytes = face_row(q, half)});
        }
        if (q == 0) {
            for (std::uint32_t r = slots; r < 32; r = r < 16 ? 16 : 32) {  // the upper faces' rest, then the lower
                const std::uint32_t end = r < 16 ? 16 : 32;
                for (std::uint32_t half = 0; half < 2; half++) {
                    noc.async_write(zeros, dst, (end - r) * 32, {},
                                    {.page_id = n % slot_tiles, .offset_bytes = face_row(r, half)});
                }
            }
        }
#else
        noc.async_write(out, dst, tile_bytes, {}, {.page_id = row * nt_out + n});
#endif
        noc.async_writes_flushed();
        out.pop_front(1);
    };
#if GGUF_STACKED
    stream(0);
    for (std::uint32_t s = 0; s < segments; s++) {
        segment(s, 0);
    }
#elif GGUF_RESIDENT
    for (std::uint32_t r = 0; r < (GGUF_SHARED && runs > 0 ? 1 : runs); r++) {
        stream(r);
    }
    for (std::uint32_t s = 0; s < segments; s++) {
        for (std::uint32_t r = 0; r < runs; r++) {
            segment(s, r);
        }
    }
#else
    for (std::uint32_t r = 0; r < runs; r++) {
        if (!(GGUF_GROUPS && GGUF_SHARED && r > 0)) {
            stream(r);
        }
#if GGUF_GROUPS
        // Room for this group's partials, then the cores sending them may go on.
        for (std::uint32_t s = 0; s < segments; s++) {
            if (get_arg_val<std::uint32_t>(10 + 4 * s) == 3) {
                reserve(remote, GGUF_PMAX);
                const std::uint32_t at = senders(s);
                for (std::uint32_t q = 0; q < get_arg_val<std::uint32_t>(11 + 4 * s); q++) {
                    const std::uint32_t x = get_arg_val<std::uint32_t>(at + 2 * q);
                    credits.up(noc, x, get_arg_val<std::uint32_t>(at + 2 * q + 1), 1);
                }
            }
        }
#endif
        for (std::uint32_t s = 0; s < segments; s++) {
            segment(s, r);
        }
    }
#endif
    noc.async_write_barrier();
    noc.async_atomic_barrier();
}
