// SPDX-License-Identifier: MIT

// A TRISC's share of a codebook format's grid lookups: pages FIRST .. FIRST + COUNT - 1 of each group (in parts of
// pages, GGUF_LK_PARTS). The pack thread (TRISC2, GGUF_LK_TC pages after the reader's GGUF_LK_NC) serves them while it
// waits on the math thread, the unpack thread (TRISC0, GGUF_LK_T0 pages after TRISC2's) while it waits for the group's
// pages, and in the decode op the math thread (TRISC1, GGUF_LK_T1 pages after TRISC0's) before each group's first page;
// the writer takes the rest. The reader (gguf_linear_reader.cpp) posts the group's first page address to a mailbox
// after the level table in c_12, MB words in (TRISC2 0, TRISC0 4, TRISC1 8), and waits for the answer there. Mailbox
// words: 0 = request, 1 = answer, 2 = page address; requests and answers are GGUF_LK_TOKEN << 16 | group number from 1,
// so words left by another program do not match; the reader sets both words back to 0 after each answer, for the next
// launch of the same program. Level tables up to 1 KiB are copied into local data RAM at the first request. A serving
// thread never waits on the Tensix with a request open, since the others may need that group. Defines: GGUF_LK_PAGE /
// REC / VARIANT / TABLE / TOKEN.
#pragma once

#include <cstdint>

#include "gguf_iq_lookup.h"

#ifndef GGUF_LK_RVV
#define GGUF_LK_RVV 0  // pack thread: 1 = lookups on the vector unit (gguf_iq_lookup.h lookup_tile_rvv), 2 = from L1
#endif
#if GGUF_LK_RVV && defined(TRISC_PACK) && defined(__riscv_vector)
#define GGUF_LK_VEC 1
#else
#define GGUF_LK_VEC 0
#endif

// a TRISC's local data RAM has about 1.7 KiB free
constexpr bool lk_ldm = GGUF_LK_TABLE * 2 <= 1024 && !(GGUF_LK_VEC && GGUF_LK_RVV == 2);
alignas(4) std::uint16_t lk_table_ldm[lk_ldm ? GGUF_LK_TABLE : 2];

template <std::uint32_t MB, std::uint32_t FIRST, std::uint32_t COUNT>
struct GgufLkTrisc {
    // c_12's address (it is never pushed or popped): the unpack thread sets up CB read pointers only, the pack thread
    // write pointers only, and the math thread none (the unpack thread sends it the address by TRISC mailbox)
#if defined(TRISC_UNPACK)
    const std::uint32_t l1 = get_local_cb_interface(static_cast<std::uint32_t>(tt::CBIndex::c_12)).fifo_rd_ptr
                             << cb_addr_shift;
#elif defined(TRISC_MATH)
    const std::uint32_t l1 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
#else
    const std::uint32_t l1 = get_local_cb_interface(static_cast<std::uint32_t>(tt::CBIndex::c_12)).fifo_wr_ptr
                             << cb_addr_shift;
#endif
    volatile std::uint32_t* const mbox = reinterpret_cast<volatile std::uint32_t*>(l1 + GGUF_LK_TABLE * 2) + MB;
    std::uint32_t seq = 0;

    // Answers the open request, if there is one; whether it did.
    bool serve() {
        asm volatile("fence" ::: "memory");  // Blackhole: drops this core's L1 cache lines (mailbox, pages)
        if (mbox[0] != ((GGUF_LK_TOKEN << 16) | (seq + 1))) {
            return false;
        }
        const std::uint16_t* table = reinterpret_cast<const std::uint16_t*>(l1);
        if constexpr (lk_ldm) {
            if (seq == 0) {
                for (std::uint32_t i = 0; i < GGUF_LK_TABLE / 2; i++) {
                    reinterpret_cast<std::uint32_t*>(lk_table_ldm)[i] =
                        reinterpret_cast<const std::uint32_t*>(table)[i];
                }
            }
            table = lk_table_ldm;
        }
        const std::uint32_t base = mbox[2];
        for (std::uint32_t q = FIRST; q < FIRST + COUNT; q++) {  // parts of pages (GGUF_LK_PARTS)
            const std::uint32_t at = base + q / GGUF_LK_PARTS * GGUF_LK_PAGE;
#if GGUF_LK_VEC
            lookup_tile_rvv<GGUF_LK_VARIANT>(
#else
            lookup_tile<GGUF_LK_VARIANT>(
#endif
                reinterpret_cast<const std::uint8_t*>(at + GGUF_LK_REC),
                table,
                reinterpret_cast<volatile std::uint32_t*>(at),
                q % GGUF_LK_PARTS,
                GGUF_LK_PARTS);
        }
        asm volatile("fence" ::: "memory");  // the level words are in L1 before the answer
        seq++;
        mbox[1] = (GGUF_LK_TOKEN << 16) | seq;
        return true;
    }
};
