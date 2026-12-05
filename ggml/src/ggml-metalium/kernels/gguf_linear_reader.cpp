// SPDX-License-Identifier: MIT

// Weight reader of the GGUF linear op (ttggml::gguf_linear): streams this core's groups from its bank into c_0. Per
// group P pages, each a code page with the group's scale fields from byte SOFF on. One-page groups are stored code page
// first and arrive with one read each (GGUF_RD_WIDE = 1: back to back in c_0, one read a unit), BATCH groups per
// unit; larger groups read the scale page once into a 3-deep
// staging ring (c_2), optionally extend it (gguf_fmt_prep.h) and copy it into each page from local L1. The reads of
// unit k + 1 go out right after unit k is pushed (GGUF_RD_DEPTH = n: units k + 1 .. k + n - 1 are already in flight).
// c_0 holds 4 units as a ring. Codebook formats (LOOKUP = 1: IQ2_XXS, 6: IQ1_S, 7: IQ2_S, 5: IQ3_S): code pages land
// CODE_OFF bytes into their pages, and while this core looks the group's grid indices up into the bytes before
// CODE_OFF, the next group's pages are filled; with GGUF_LK_SPLIT = 1 the writer
// (gguf_linear_writer.cpp) takes pages GGUF_LK_NC .. P - 1 through c_8 / c_9 (the shares count GGUF_LK_PARTS parts of
// pages, gguf_iq_lookup.h), or with GGUF_LK_TC = n the pages after TRISC2's n, with GGUF_LK_T0 = n those after TRISC0's
// n, which follow TRISC2's, and with GGUF_LK_T1 = n those after TRISC1's n, which follow TRISC0's (gguf_lk_trisc.h;
// level table and mailboxes in c_12). Runtime args: 0 = bank, 1 = records address, 2 = groups, 3 = level table address
// (LOOKUP; the same in every bank). GGUF_RD_RUNS = 1 (the rows op): the groups come from a list of runs instead, 4 =
// runs, then per run bank, records address, groups (args 0 / 1 unused; the level table is read from the first run's
// bank); GGUF_RD_RUNS = 2 (an expert stack's k slots side by side, ttggml::gguf_linear_experts): per run also its slot,
// whose expert's page (expert 0's address plus the expert times the stride) it reads, and after the runs the sticks
// address, its row, slots, the stride; compile args 11.. = the sticks' TensorAccessorArgs; GGUF_RD_TOKENS = 1 (the
// embedding gather): the groups are those of tokens' N tiles in an N-tile-paged table (one DRAM interleaved page per N
// tile), 0 = DRAM banks, 1 = table address, 2 = groups (token, group pairs), 4 = token
// tensor address, 5 = first pair, 6 = groups per N tile, 7 = token bytes; compile args 11.. = the token tensor's
// TensorAccessorArgs. GGUF_RD_KBLK = 1 (with GGUF_RD_RUNS = 1, the K-blocked rows op): after the runs, NL, groups per K
// block, groups per N tile (kblk_group). GGUF_RD_GROUPS = 1 (an expert stack, ttggml::gguf_linear_experts): this core's groups of the
// expert of each group of the call whose stick is not 0xFFFF, in group order; each expert's records at the decode
// plan's place, expert e's region e regions of the stack after expert 0's: 2 = this core's groups per expert, 4 =
// sticks tensor address, 5 = its row (the call), 6 = groups per call, 7 = bytes from one expert's region to the next;
// compile args 11.. = the sticks tensor's TensorAccessorArgs (UINT16 rows). GGUF_RD_GROUPS = 2 (the resident order):
// segment by segment, each group's groups of it in turn: 8 = segments, then per segment its groups. Compile
// args: 0 = P, 1 = code bytes, 2 = scale bytes, 3 = page bytes, 4 = scale offset in a page, 5 = staging buffer bytes, 6
// = BATCH, 7 / 8 = raw / fp16 rows of a prepared scale page (0 / 0: native page, copied as is), 9 = CODE_OFF, 10 =
// LOOKUP. GGUF_PREP_W = 1 (prepared formats, LOOKUP = 0): the writer prepares the scale blocks; each scale page is read
// three groups ahead into a 4-deep staging ring and posted to the writer on c_8 two groups ahead, answered on c_9.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "gguf/gguf_fmt_prep.h"
#include "gguf/gguf_iq_lookup.h"

#ifndef GGUF_LK_SPLIT
#define GGUF_LK_SPLIT 0  // LOOKUP: 1 = the writer looks up pages GGUF_LK_NC .. P - 1 of each group
#endif
#ifndef GGUF_LK_NC
#define GGUF_LK_NC 3
#endif

#ifndef GGUF_RD_KBLK
#define GGUF_RD_KBLK 0
#endif
#ifndef GGUF_RD_RUNS
#define GGUF_RD_RUNS 0
#endif
#ifndef GGUF_RD_STICKS
#define GGUF_RD_STICKS 1  // GGUF_RD_RUNS = 2: 0 = one weight's stacked call (no sticks; every slot reads expert 0)
#endif
#ifndef GGUF_RD_TOKENS
#define GGUF_RD_TOKENS 0
#endif
#ifndef GGUF_RD_GROUPS
#define GGUF_RD_GROUPS 0
#endif
#ifndef GGUF_LK_TABLE
#define GGUF_LK_TABLE 256  // LOOKUP: level table entries (IQ1_S: 2048)
#endif
#ifndef GGUF_LK_TC
#define GGUF_LK_TC 0  // GGUF_LK_SPLIT: pages per group TRISC2 looks up, after this core's
#endif
#ifndef GGUF_LK_T0
#define GGUF_LK_T0 0  // GGUF_LK_SPLIT: pages per group TRISC0 looks up, after TRISC2's
#endif
#ifndef GGUF_LK_T1
#define GGUF_LK_T1 0  // GGUF_LK_SPLIT: pages per group TRISC1 looks up, after TRISC0's
#endif
#ifndef GGUF_PREP_SPLIT
#define GGUF_PREP_SPLIT 0  // GGUF_PREP_W: the writer prepares the even groups' scale blocks, this core the odd ones
#endif
#ifndef GGUF_RD_DEPTH
#define GGUF_RD_DEPTH 1  // units (staged: groups) of DRAM reads in flight, each under its own transaction id
#endif
#ifndef GGUF_PREP_W
#define GGUF_PREP_W 0
#endif
#ifndef GGUF_RD_WIDE
#define GGUF_RD_WIDE 0  // one-page groups back to back in c_0 (page = group bytes): one DRAM read a unit
#endif
#ifndef GGUF_RD_CODES
#define GGUF_RD_CODES 0  // staged: a group's code pages in one DRAM read into the staging ring, then into their pages
#endif
#ifndef GGUF_LK_TOKEN
#define GGUF_LK_TOKEN 0  // GGUF_LK_TC / T0: high half of the mailbox words
#endif

constexpr std::uint32_t lk_bytes = GGUF_LK_TABLE * 2;
constexpr bool lk_local = lk_bytes <= lk_local_max_bytes;
alignas(4) std::uint16_t level_table[lk_local ? GGUF_LK_TABLE : 2];  // LOOKUP: local data RAM, else c_12

#ifndef GGUF_DYN_NOC
#define GGUF_DYN_NOC 0
#endif

// GGUF_DYN_NOC = 1 (DM_DYNAMIC_NOC): NoC 1 on odd columns, NoC 0 on even ones, so one reader kernel spans the grid.
Noc reader_noc() { return GGUF_DYN_NOC ? Noc(get_absolute_logical_x() % 2) : Noc(); }

void kernel_main() {
    std::uint32_t groups = get_arg_val<std::uint32_t>(2);
    constexpr std::uint32_t P = get_compile_time_arg_val(0);
    constexpr std::uint32_t code_bytes = get_compile_time_arg_val(1);
    constexpr std::uint32_t scale_bytes = get_compile_time_arg_val(2);
    constexpr std::uint32_t page = get_compile_time_arg_val(3);
    constexpr std::uint32_t soff = get_compile_time_arg_val(4);
    constexpr std::uint32_t spage = get_compile_time_arg_val(5);
    constexpr std::uint32_t BATCH = get_compile_time_arg_val(6);
    constexpr std::uint32_t NRAW = get_compile_time_arg_val(7);
    constexpr std::uint32_t NF16 = get_compile_time_arg_val(8);
    constexpr std::uint32_t CODE_OFF = get_compile_time_arg_val(9);
    constexpr std::uint32_t LOOKUP = get_compile_time_arg_val(10);
    constexpr bool prep_on = NRAW + NF16 > 0;
    constexpr std::uint32_t pbytes = ((NRAW + NF16 + 3) / 4 * 4 + 8 * NF16) * 64;
    constexpr bool staged = P > 1;
    constexpr std::uint32_t gbytes = scale_bytes + P * code_bytes;
    static_assert(LOOKUP == 0 || P > 1, "the grid lookup runs in the staged reader");
    static_assert(!GGUF_PREP_W || (prep_on && staged && LOOKUP == 0), "the writer prepares staged non-codebook pages");
    static_assert(!GGUF_PREP_W || GGUF_RD_DEPTH == 1, "the writer's prep keeps one unit of code reads in flight");
    constexpr std::uint32_t SR = GGUF_PREP_W ? 4 : 3;  // scale staging buffers
    constexpr std::uint32_t LK_REC = CODE_OFF + (LOOKUP == 3 || LOOKUP == 6 ? 0 : 128);  // grid indices in a page
    volatile tt_l1_ptr std::uint32_t* tokens = nullptr;  // the token ids
    volatile tt_l1_ptr std::uint16_t* experts = nullptr;  // the experts of the call's groups that run, in group order
    constexpr bool by_sticks = GGUF_RD_GROUPS || GGUF_RD_RUNS == 2;
    // the sticks' args: after the runs (stacked slots), else from 4
    const std::uint32_t ids_at = GGUF_RD_RUNS == 2 ? 5 + 4 * get_arg_val<std::uint32_t>(4) : 4;
#if GGUF_RD_TOKENS || GGUF_RD_GROUPS || (GGUF_RD_RUNS == 2 && GGUF_RD_STICKS)
    {  // the token ids, or the call's sticks, into c_3
        CircularBuffer ids_cb(tt::CBIndex::c_3);
        constexpr auto ids_args = TensorAccessorArgs<11>();
        Noc ids_noc = reader_noc();
        const std::uint32_t row = by_sticks ? get_arg_val<std::uint32_t>(ids_at + 1) : 0;
        const std::uint32_t bytes =
            by_sticks ? 2 * get_arg_val<std::uint32_t>(ids_at + 2) : get_arg_val<std::uint32_t>(7);
        ids_noc.async_read(
            TensorAccessor(ids_args, get_arg_val<std::uint32_t>(ids_at)),
            CoreLocalMem<std::uint32_t>(ids_cb.get_write_ptr()),
            bytes,
            {.page_id = row},
            {});
        ids_noc.async_read_barrier();
        invalidate_l1_cache();
        tokens = reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(ids_cb.get_write_ptr());
        experts = reinterpret_cast<volatile tt_l1_ptr std::uint16_t*>(ids_cb.get_write_ptr());
    }
#endif
    std::uint32_t runs = 0;
    if constexpr (GGUF_RD_GROUPS) {  // the experts that run, compacted in place
        for (std::uint32_t g = 0; g < get_arg_val<std::uint32_t>(6); g++) {
            if (experts[g] != 0xFFFF) {
                experts[runs++] = experts[g];
            }
        }
        groups *= runs;
    }
    if (groups == 0) {
        return;
    }

    // Group g's DRAM bank and address.
    struct Loc {
        std::uint32_t bank, addr;
    };
    constexpr std::uint32_t MAX_RUNS = 32;
    std::uint32_t run_bank[MAX_RUNS], run_addr[MAX_RUNS], run_end[MAX_RUNS];
    if constexpr (GGUF_RD_RUNS) {
        constexpr std::uint32_t words = GGUF_RD_RUNS == 2 ? 4 : 3;
        const std::uint32_t runs = get_arg_val<std::uint32_t>(4);
        for (std::uint32_t r = 0, end = 0; r < runs; r++) {  // runs <= MAX_RUNS (host)
            run_bank[r] = get_arg_val<std::uint32_t>(5 + words * r);
            run_addr[r] = get_arg_val<std::uint32_t>(6 + words * r);
            if constexpr (GGUF_RD_RUNS == 2 && GGUF_RD_STICKS) {  // the slot's expert's page
                const std::uint32_t slot = get_arg_val<std::uint32_t>(8 + words * r);
                run_addr[r] += experts[slot] * get_arg_val<std::uint32_t>(ids_at + 3);
            }
            end += get_arg_val<std::uint32_t>(7 + words * r);
            run_end[r] = end;
        }
    } else {
        run_bank[0] = get_arg_val<std::uint32_t>(0);
        run_addr[0] = get_arg_val<std::uint32_t>(1);
    }
    const std::uint32_t bank = GGUF_RD_TOKENS ? 0 : run_bank[0];
#if GGUF_RD_KBLK
    // K-blocked rows op: the runs are NL N tiles of GPU groups each, one after another; the stream takes them per K block
    // of KBG groups (the last fewer), N tile major within a block, and again for each M chunk (groups, arg 2, counts all).
    const std::uint32_t kb_at = 5 + 3 * get_arg_val<std::uint32_t>(4);
    const std::uint32_t kb_nl = get_arg_val<std::uint32_t>(kb_at), kb_g = get_arg_val<std::uint32_t>(kb_at + 1);
    const std::uint32_t kb_gpu = get_arg_val<std::uint32_t>(kb_at + 2);
    auto kblk_group = [&](std::uint32_t s) {
        const std::uint32_t r = s % (kb_gpu * kb_nl);
        const std::uint32_t start = r / (kb_g * kb_nl) * kb_g;
        const std::uint32_t len = kb_gpu - start < kb_g ? kb_gpu - start : kb_g;
        const std::uint32_t off = r - start * kb_nl;
        return off / len * kb_gpu + start + off % len;
    };
#endif
    auto loc = [&](std::uint32_t g) {
        if constexpr (GGUF_RD_TOKENS) {
            const std::uint32_t banks = run_bank[0], per_tile = get_arg_val<std::uint32_t>(6);
            const std::uint32_t pair = get_arg_val<std::uint32_t>(5) + g;
            const std::uint32_t nt = tokens[pair / per_tile] / 32;
            return Loc{nt % banks, run_addr[0] + nt / banks * per_tile * gbytes + pair % per_tile * gbytes};
        } else if constexpr (GGUF_RD_GROUPS == 1) {
            const std::uint32_t per = get_arg_val<std::uint32_t>(2);
            return Loc{bank, run_addr[0] + experts[g / per] * get_arg_val<std::uint32_t>(7) + g % per * gbytes};
        } else if constexpr (GGUF_RD_GROUPS == 2) {
            std::uint32_t s = 0, first = 0, item = 0;  // segment s's first stream index and first item
            while (g >= first + get_arg_val<std::uint32_t>(9 + s) * runs) {
                first += get_arg_val<std::uint32_t>(9 + s) * runs;
                item += get_arg_val<std::uint32_t>(9 + s++);
            }
            const std::uint32_t width = get_arg_val<std::uint32_t>(9 + s);
            const std::uint32_t r = (g - first) / width, i = (g - first) % width;
            return Loc{bank, run_addr[0] + experts[r] * get_arg_val<std::uint32_t>(7) + (item + i) * gbytes};
        } else if constexpr (!GGUF_RD_RUNS) {
            return Loc{bank, run_addr[0] + g * gbytes};
        } else {
#if GGUF_RD_KBLK
            g = kblk_group(g);
#endif
            std::uint32_t r = 0, start = 0;
            while (g >= run_end[r]) {
                start = run_end[r++];
            }
            return Loc{run_bank[r], run_addr[r] + (g - start) * gbytes};
        }
    };

    Noc noc = reader_noc();
    const AllocatorBank<AllocatorBankType::DRAM> dram;
    CircularBuffer codes(tt::CBIndex::c_0);
    CircularBuffer stage(tt::CBIndex::c_2);
    const UnicastEndpoint self;
    const std::uint32_t me_x = my_x[noc.get_noc_id()], me_y = my_y[noc.get_noc_id()];

    // c_0 is a ring of RING pages; idx counts pages from the current write pointer (wp pages into the ring).
    constexpr std::uint32_t UNIT = staged ? P : BATCH;
    constexpr std::uint32_t RING = 4 * UNIT;
    std::uint32_t wp = 0;
    auto off = [&](std::uint32_t idx) { return (((wp + idx) % RING) - (wp % RING)) * page; };
    auto read = [&](Loc from, std::uint32_t bytes, std::uint32_t dst_off) {
        noc.async_read(dram, codes, bytes, {.bank_id = from.bank, .addr = from.addr}, {.offset_bytes = dst_off});
    };
    auto read_tagged = [&](auto& dst, Loc from, std::uint32_t bytes, std::uint32_t dst_off, std::uint32_t trid) {
        noc.async_read<NocOptions::TXN_ID>(
            dram, dst, bytes, {.bank_id = from.bank, .addr = from.addr}, {.offset_bytes = dst_off}, {.trid = trid});
    };
    auto wait_tagged = [&](std::uint32_t trid) {
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = trid});
    };
    if constexpr (staged) {
        stage.reserve_back(SR);  // private: SR scale buffers, never pushed
        const std::uint32_t stage_addr = stage.get_write_ptr();
        auto prepare = [&](std::uint32_t buf) {
            if constexpr (prep_on) {
                gguf_prep::prepare<NRAW, NF16>(
                    reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(stage_addr + buf * spage));
            }
        };
        constexpr std::uint32_t block = prep_on ? pbytes : scale_bytes;
        auto stage_read = [&](std::uint32_t g) {
            const Loc from = loc(g);
            noc.async_read(
                dram, stage, scale_bytes, {.bank_id = from.bank, .addr = from.addr}, {.offset_bytes = (g % SR) * spage});
        };
        // Code pages that are not whole 64-byte DRAM read units (NOC_DRAM_READ_ALIGNMENT_BYTES; IQ3_S: 432 bytes),
        // and with GGUF_RD_CODES all code pages, arrive a group at a time (one read) in a staging ring of CS slots
        // (c_11, P code pages per slot) and go into their pages over the NoC from local L1, before the group's barrier.
        constexpr bool code_staged = code_bytes % 64 != 0 || GGUF_RD_CODES;
        constexpr std::uint32_t CS = GGUF_RD_DEPTH > 2 ? GGUF_RD_DEPTH : 2;
        CircularBuffer cstage(tt::CBIndex::c_11);
        std::uint32_t cstage_addr = 0;
        if constexpr (code_staged) {
            cstage.reserve_back(1);  // private, never pushed
            cstage_addr = cstage.get_write_ptr();
        }
        auto read_codes = [&](std::uint32_t first, std::uint32_t g) {
            const Loc at = loc(g);
            if constexpr (code_staged) {
                noc.async_read(
                    dram,
                    cstage,
                    P * code_bytes,
                    {.bank_id = at.bank, .addr = at.addr + scale_bytes},
                    {.offset_bytes = (g % CS) * P * code_bytes});
            } else {
                for (std::uint32_t i = 0; i < P; i++) {
                    read({at.bank, at.addr + scale_bytes + i * code_bytes}, code_bytes, off(first + i) + CODE_OFF);
                }
            }
        };
        // Staged codes: group g's code pages from its staging slot into its pages at idx first .. (after its read)
        auto copy_codes = [&](std::uint32_t first, std::uint32_t g) {
            if constexpr (code_staged) {
                for (std::uint32_t i = 0; i < P; i++) {
                    noc.async_read(
                        self,
                        codes,
                        code_bytes,
                        {.noc_x = me_x, .noc_y = me_y, .addr = cstage_addr + ((g % CS) * P + i) * code_bytes},
                        {.offset_bytes = off(first + i) + CODE_OFF});
                }
            }
        };
        CircularBuffer lk_tc(tt::CBIndex::c_12);
        auto* const lk_mbox =
            reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(lk_tc.get_write_ptr() + lk_bytes);
        constexpr std::uint32_t trisc_pages[3] = {GGUF_LK_TC, GGUF_LK_T0, GGUF_LK_T1};  // mailboxes at words 0, 4, 8
        const std::uint16_t* table = level_table;
        if constexpr (LOOKUP) {
            // The level table, through the code ring (before its first use), into local data RAM; into c_12 for the
            // TRISCs, and for this core when it is too large for local data RAM.
            if constexpr (lk_local) {
                noc.async_read(dram, codes, lk_bytes, {.bank_id = bank, .addr = get_arg_val<std::uint32_t>(3)}, {});
            }
            if constexpr (!lk_local || (GGUF_LK_SPLIT && GGUF_LK_TC + GGUF_LK_T0 + GGUF_LK_T1)) {
                noc.async_read(dram, lk_tc, lk_bytes, {.bank_id = bank, .addr = get_arg_val<std::uint32_t>(3)}, {});
            }
            noc.async_read_barrier();
            if constexpr (lk_local) {
                const auto* t = reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(codes.get_write_ptr());
                auto* l = reinterpret_cast<std::uint32_t*>(level_table);
                for (std::uint32_t i = 0; i < lk_bytes / 4; i++) {
                    l[i] = t[i];
                }
            } else {
                invalidate_l1_cache();
                table = reinterpret_cast<const std::uint16_t*>(lk_tc.get_write_ptr());
            }
        }
        // Grid lookup of the group just landed: indices in each page's last 128 bytes -> level words. The writer's
        // pages are posted first (a group's pages are contiguous: the ring holds whole groups).
        CircularBuffer lk_req(tt::CBIndex::c_8), lk_ack(tt::CBIndex::c_9);
        auto post_lookup = [&](std::uint32_t g) {
            if constexpr (GGUF_LK_SPLIT) {
                lk_req.reserve_back(1);
                *reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(lk_req.get_write_ptr()) =
                    codes.get_write_ptr() + off(0);
                lk_req.push_back(1);
            }
            for (std::uint32_t b = 0; b < 3; b++) {
                if (GGUF_LK_SPLIT && trisc_pages[b]) {
                    lk_mbox[4 * b + 2] = codes.get_write_ptr() + off(0);
                    asm volatile("fence" ::: "memory");
                    lk_mbox[4 * b] = (GGUF_LK_TOKEN << 16) | (g + 1);
                }
            }
        };
        auto lookup_own = [&]() {
            asm volatile("" ::: "memory");  // the pages were written by the NoC
            for (std::uint32_t q = 0; q < (GGUF_LK_SPLIT ? GGUF_LK_NC : P * GGUF_LK_PARTS); q++) {
                const std::uint32_t at = codes.get_write_ptr() + off(q / GGUF_LK_PARTS);
                lookup_tile<LOOKUP ? LOOKUP : 1>(
                    reinterpret_cast<const std::uint8_t*>(at + LK_REC),
                    table,
                    reinterpret_cast<volatile std::uint32_t*>(at),
                    q % GGUF_LK_PARTS,
                    GGUF_LK_PARTS);
            }
        };
        auto wait_lookup = [&](std::uint32_t g) {
            if constexpr (GGUF_LK_SPLIT) {
                lk_ack.wait_front(1);
                lk_ack.pop_front(1);
            }
            for (std::uint32_t b = 0; b < 3; b++) {
                if (GGUF_LK_SPLIT && trisc_pages[b]) {
                    do {
                        invalidate_l1_cache();
                    } while (lk_mbox[4 * b + 1] != ((GGUF_LK_TOKEN << 16) | (g + 1)));
                    // Both words back to 0: the program runs again with the same token (every decode step).
                    lk_mbox[4 * b] = 0;
                    lk_mbox[4 * b + 1] = 0;
                }
            }
        };
        // The scale block of group g (staging buffer g % SR) into its pages at idx first ..
        auto copy_scales = [&](std::uint32_t first, std::uint32_t g) {
            for (std::uint32_t i = 0; i < P; i++) {
                noc.async_read(
                    self,
                    codes,
                    block,
                    {.noc_x = me_x, .noc_y = me_y, .addr = stage_addr + (g % SR) * spage},
                    {.offset_bytes = off(first + i) + soff});
            }
        };
        codes.reserve_back(P);
        stage_read(0);
        read_codes(0, 0);
        if (groups > 1) {
            stage_read(1);
        }
        if constexpr (LOOKUP) {
            // Group g + 1's pages are filled while the engines look group g up; its staged codes are read a group
            // earlier, into staging slot (g + 1) % 2 (unstaged codes go straight into its pages then).
            if (code_staged && groups > 1) {
                read_codes(0, 1);
            }
            noc.async_read_barrier();
            prepare(0);
            copy_codes(0, 0);
            copy_scales(0, 0);
            for (std::uint32_t g = 0; g < groups; g++) {
                noc.async_read_barrier();  // group g's pages; group g + 1's codes and scale page are older
                post_lookup(g);
                if (g + 1 < groups) {
                    codes.reserve_back(2 * P);
                    prepare((g + 1) % SR);
                    copy_codes(P, g + 1);
                    if constexpr (!code_staged) {
                        read_codes(P, g + 1);
                    }
                    copy_scales(P, g + 1);
                    if (g + 2 < groups) {
                        if constexpr (code_staged) {
                            read_codes(0, g + 2);  // slot g % 2: group g's copies are done
                        }
                        stage_read(g + 2);  // buffer (g + 2) % 3: group g - 1's copies are done
                    }
                }
                lookup_own();
                wait_lookup(g);
                codes.push_back(P);
                wp += P;
            }
        } else if constexpr (GGUF_RD_DEPTH > 1) {
            // Up to DEPTH groups' code reads in flight (transaction id 1 + g % DEPTH; staged codes: slot g % CS), the
            // scale pages two groups ahead (5 + g % 3), the local code and scale copies under id 9.
            constexpr std::uint32_t D = GGUF_RD_DEPTH, LOCAL = 9;
            // The prologue above left group 0's codes and groups 0 / 1's scale pages untagged: drain them.
            noc.async_read_barrier();
            std::uint32_t issued = 1;
            auto codes_rd = [&](std::uint32_t first, std::uint32_t g) {
                const Loc at = loc(g);
                if constexpr (code_staged) {
                    read_tagged(cstage, {at.bank, at.addr + scale_bytes}, P * code_bytes, (g % CS) * P * code_bytes,
                                1 + g % D);
                    return;
                }
                for (std::uint32_t i = 0; i < P; i++) {
                    read_tagged(
                        codes, {at.bank, at.addr + scale_bytes + i * code_bytes}, code_bytes,
                        off(first + i) + CODE_OFF, 1 + g % D);
                }
            };
            for (; issued < groups && issued < D; issued++) {
                codes.reserve_back((issued + 1) * P);
                codes_rd(issued * P, issued);
            }
            for (std::uint32_t g = 0; g < groups; g++) {
                if (g >= 2) {
                    wait_tagged(5 + g % 3);
                }
                prepare(g % 3);
                if (g >= 1) {
                    wait_tagged(1 + g % D);
                }
                for (std::uint32_t i = 0; i < P; i++) {
                    if constexpr (code_staged) {
                        noc.async_read<NocOptions::TXN_ID>(
                            self,
                            codes,
                            code_bytes,
                            {.noc_x = me_x, .noc_y = me_y, .addr = cstage_addr + ((g % CS) * P + i) * code_bytes},
                            {.offset_bytes = off(i) + CODE_OFF},
                            {.trid = LOCAL});
                    }
                    noc.async_read<NocOptions::TXN_ID>(
                        self,
                        codes,
                        block,
                        {.noc_x = me_x, .noc_y = me_y, .addr = stage_addr + (g % 3) * spage},
                        {.offset_bytes = off(i) + soff},
                        {.trid = LOCAL});
                }
                wait_tagged(LOCAL);
                codes.push_back(P);
                wp += P;
                if (g + 2 < groups) {  // buffer (g + 2) % 3: group g - 1's copies are done
                    read_tagged(stage, loc(g + 2), scale_bytes, ((g + 2) % 3) * spage, 5 + (g + 2) % 3);
                }
                if (issued < groups) {  // groups g + 1 .. issued - 1 are in flight
                    codes.reserve_back((issued - g) * P);
                    codes_rd((issued - g - 1) * P, issued);
                    issued++;
                }
            }
            noc_async_read_set_trid(0, noc.get_noc_id());
        } else if constexpr (GGUF_PREP_W) {
            CircularBuffer prep_req(tt::CBIndex::c_8), prep_ack(tt::CBIndex::c_9);
            auto post = [&](std::uint32_t g) {
                prep_req.reserve_back(1);
                *reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(prep_req.get_write_ptr()) =
                    stage_addr + (g % SR) * spage;
                prep_req.push_back(1);
            };
            if (groups > 2) {
                stage_read(2);
            }
            noc.async_read_barrier();
            post(0);
            if (groups > 1 && !GGUF_PREP_SPLIT) {
                post(1);
            }
            for (std::uint32_t g = 0; g < groups; g++) {
                if constexpr (code_staged) {
                    noc.async_read_barrier();
                }
                copy_codes(0, g);
                if (GGUF_PREP_SPLIT && g % 2 == 1) {
                    // this core's own block, while the group's code reads are in flight (its scale page landed before
                    // an earlier barrier)
                    invalidate_l1_cache();  // the scale page the NoC wrote into a reused buffer
                    prepare(g % SR);
                    asm volatile("fence" ::: "memory");  // the block before the local copies read it
                } else {
                    prep_ack.wait_front(1);  // group g's block prepared
                    prep_ack.pop_front(1);
                }
                copy_scales(0, g);
                noc.async_read_barrier();  // the local copies; group g + 2's scale page and group g's codes are older
                codes.push_back(P);
                wp += P;
                if (g + 2 < groups && !(GGUF_PREP_SPLIT && g % 2 == 1)) {
                    post(g + 2);
                }
                if (g + 1 < groups) {
                    codes.reserve_back(P);
                    read_codes(0, g + 1);
                    if (g + 3 < groups) {
                        stage_read(g + 3);  // buffer (g + 3) % 4: group g - 1's copies are done
                    }
                }
            }
        } else {
            noc.async_read_barrier();
            prepare(0);
            // Group g's pages: codes read one iteration earlier, scale block copied in this one.
            for (std::uint32_t g = 0; g < groups; g++) {
                if constexpr (code_staged) {
                    noc.async_read_barrier();  // the group's DRAM read
                }
                copy_codes(0, g);
                copy_scales(0, g);
                noc.async_read_barrier();  // the local copies; group g + 1's scale and group g's codes are older
                codes.push_back(P);
                wp += P;
                if (g + 1 < groups) {
                    codes.reserve_back(P);
                    read_codes(0, g + 1);
                    if (g + 2 < groups) {
                        stage_read(g + 2);  // buffer (g + 2) % 3: group g - 1's copies are done
                    }
                    prepare((g + 1) % SR);  // its scale page landed before the barrier above
                }
            }
        }
    } else if constexpr (GGUF_RD_DEPTH > 1) {
        // Up to DEPTH units in flight, unit u under transaction id 1 + u % DEPTH.
        constexpr std::uint32_t D = GGUF_RD_DEPTH;
        std::uint32_t issued = 0, pending = 0, u_issued = 0, u_done = 0, sizes[D];
        auto issue = [&]() {
            const std::uint32_t n = groups - issued < BATCH ? groups - issued : BATCH;
            codes.reserve_back(pending + n);
            if constexpr (GGUF_RD_WIDE) {  // the unit's groups are contiguous in DRAM and in c_0 (units never wrap)
                read_tagged(codes, loc(issued), n * gbytes, off(pending), 1 + u_issued % D);
            } else {
                for (std::uint32_t j = 0; j < n; j++) {
                    read_tagged(codes, loc(issued + j), gbytes, off(pending + j), 1 + u_issued % D);
                }
            }
            sizes[u_issued % D] = n;
            pending += n;
            issued += n;
            u_issued++;
        };
        while (u_issued < D && issued < groups) {
            issue();
        }
        while (u_done < u_issued) {
            wait_tagged(1 + u_done % D);
            const std::uint32_t n = sizes[u_done % D];
            codes.push_back(n);
            wp += n;
            pending -= n;
            u_done++;
            if (issued < groups) {
                issue();
            }
        }
        noc_async_read_set_trid(0, noc.get_noc_id());
    } else {
        auto issue_batch = [&](std::uint32_t n, std::uint32_t g0) {
            if constexpr (GGUF_RD_WIDE) {
                read(loc(g0), n * gbytes, off(0));
                return;
            }
            for (std::uint32_t j = 0; j < n; j++) {
                read(loc(g0 + j), gbytes, off(j));  // code page, then scale page: soff == code bytes
            }
        };
        std::uint32_t g = 0;
        std::uint32_t n = groups < BATCH ? groups : BATCH;
        codes.reserve_back(n);
        issue_batch(n, 0);
        while (g < groups) {
            noc.async_read_barrier();
            codes.push_back(n);
            wp += n;
            g += n;
            n = groups - g < BATCH ? groups - g : BATCH;
            if (n) {
                codes.reserve_back(n);
                issue_batch(n, g);
            }
        }
    }
}
