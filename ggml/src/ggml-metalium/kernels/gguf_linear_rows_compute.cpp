// SPDX-License-Identifier: MIT

// Multi-row GGUF linear (ttggml::gguf_linear_rows, prefill): each weight tile is decoded once and reused for every row
// block.
//   decode: this core's NL N tiles over all KT K tiles, N tile major; per tile the page (c_0) is copied to DEST 1, decoded
//           into DEST 0 and packed into the resident c_24 at k * np + j (K major: one K step's np tiles are one matmul_block);
//   matmul: per row block the activation arrives in chunks of CH tiles (c_1); each activation tile times its K step's NL
//           resident tiles accumulates the row block's NL output tiles in DEST (fp32) over all of K, packed bf16 to c_16.
// When the NL tiles do not fit L1 together they go in PASSES passes of NP (the last may hold fewer): decode a pass's
// tiles, run every row block against them, free them; the activation arrives once per pass on every core. Half-sync DEST
// (fp32: four tiles a half): the decode uses three, so NP <= 4. GGUF_LK_TC / GGUF_LK_T0 = n > 0 (codebook formats): the
// pack / unpack thread also looks up n pages of each group while it waits.
// GGUF_ROWS_SPLIT = 1 (K split): this core's items are a run of (N tile, group) that can start and end inside N tiles.
// DEST slots: the head of its last N tile (first K tiles), its whole N tiles, the tail of its first N tile (last K
// tiles). Resident tiles go by phase (a K range with the same slots active), K major within one, so each K tile is one
// matmul_block over the active slots. Whole tiles pack bf16 to c_16, the head's fp32 partial to c_20 and the tail's to
// c_17 (sent to the previous core's c_18); one row block later the head is finished: c_20 + c_18 added in fp32 on the
// SFPU, bf16 to c_16.
// Runtime args: 0 = NL (this core's N tiles), 1 = row blocks; with GGUF_ROWS_SPLIT: 0 = slots, 1 = row blocks, 2 / 3 = head
// / tail present, each slot's first and end K tile, the phase count and per phase K start, K end, first slot, slots, first
// resident tile. Compile args: 0 = G, 1 = CPP, 2 = K tiles, 3 = CH, 4 = NP, 5 = PASSES. Define: GGUF_FMT.
// GGUF_ROWS_KBLK = 1 (K-blocked): the rows are MG ranges of row blocks (range g: g * rows / MG .. (g + 1) * rows / MG),
// taken in M chunks of MC row blocks within a range; this core computes its NL N tiles for range GRP only. Per M chunk
// of its range and per K block of KB K tiles: decode the block's NL x KB tiles into c_24 (K major), then per row block
// and activation chunk accumulate up to four N tiles at a time in DEST over the chunk's CH K tiles and pack them into
// the row block's fp32 partials in c_25 with packer L1 accumulation (off for the first chunk of the first K block).
// After the last K block the partials go to DEST in fp32 (unpack to DEST) and out bf16 to c_16, row block major. Chunks
// of other ranges are taken and freed without compute. Runtime args: 0 = NL, 1 = row blocks, 2 = MG, 3 = GRP, 4 = MC,
// 5 = KB, 6 / 7 = the tiles of c_24 / c_25.
// GGUF_ROWS_KPAIR = 1 (with GGUF_ROWS_KBLK, K-paired): KT is this core's half of K and a partner core has the other half
// of the same N tiles. At each M chunk's end this core finishes the row blocks m with m % 2 == HALF (runtime arg 8): its
// fp32 partial + the partner's from c_18 (both unpacked to DEST in fp32), added on the SFPU, bf16 to c_16; the other row
// blocks' partials go fp32 to c_17 for the partner. Both cores take the row blocks in the same order.

#include <cstdint>

#ifndef GGUF_LK_TC
#define GGUF_LK_TC 0
#endif
#ifndef GGUF_LK_T0
#define GGUF_LK_T0 0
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

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "gguf/gguf_formats.h"

#if (GGUF_LK_TC && defined(TRISC_PACK)) || (GGUF_LK_T0 && defined(TRISC_UNPACK))
#include "gguf/gguf_lk_trisc.h"
#endif

void kernel_main() {
    constexpr uint32_t G = get_compile_time_arg_val(0);
    constexpr uint32_t CPP = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr uint32_t CH = get_compile_time_arg_val(3);
    constexpr uint32_t NP = get_compile_time_arg_val(4);
    constexpr uint32_t PASSES = get_compile_time_arg_val(5);
    static_assert(KT % CH == 0, "whole activation chunks per row block");
    const uint32_t rows = get_arg_val<uint32_t>(1);

    constexpr auto cb_codes = tt::CBIndex::c_0;
    constexpr auto cb_act = tt::CBIndex::c_1;
    constexpr auto cb_out = tt::CBIndex::c_16;
    constexpr auto cb_part = tt::CBIndex::c_17;
    constexpr auto cb_remote = tt::CBIndex::c_18;
    constexpr auto cb_own = tt::CBIndex::c_20;
    constexpr auto cb_w = tt::CBIndex::c_24;
    CircularBuffer codes(cb_codes), act(cb_act), out(cb_out), w(cb_w);

    compute_kernel_hw_startup(cb_codes, cb_w);
#if GGUF_LK_TC && defined(TRISC_PACK)
    GgufLkTrisc<0, GGUF_LK_NC, GGUF_LK_TC> lk;
#endif
#if GGUF_LK_T0 && defined(TRISC_UNPACK)
    GgufLkTrisc<4, GGUF_LK_NC + GGUF_LK_TC, GGUF_LK_T0> lk;
    // the group's first page has arrived (llk_wait_tiles' test, without the wait)
    auto page_in = [&]() {
        constexpr auto id = static_cast<std::uint32_t>(cb_codes);
        const auto received =
            static_cast<std::uint16_t>(reg_read(reinterpret_cast<std::uint32_t>(get_cb_tiles_received_ptr(id))));
        return static_cast<std::uint16_t>(received - get_local_cb_interface(id).tiles_acked) != 0;
    };
#endif
    // K tile kt (its group's page at c_0's front) decoded and packed to resident tile `at` of c_24
    auto decode = [&](uint32_t kt, uint32_t at) {
        const uint32_t t = kt % G;
        if (t % CPP == 0) {
#if GGUF_LK_T0 && defined(TRISC_UNPACK)
            while (!page_in()) {
                lk.serve();
            }
#endif
            codes.wait_front(1);
        }
        tile_regs_acquire();
        copy_tile(cb_codes, 0, 1);
        gguf_fmt_decode_tile<GGUF_FMT>(0, t);
        tile_regs_commit();
        if (t % CPP == CPP - 1) {
            codes.pop_front(1);
        }
#if GGUF_LK_TC && defined(TRISC_PACK)
        while (ckernel::semaphore_read(ckernel::semaphore::MATH_PACK) == 0) {  // the math thread's decode
            lk.serve();
        }
#endif
        tile_regs_wait();
        pack_tile<true>(0, cb_w, at);
        tile_regs_release();
    };

    if constexpr (GGUF_ROWS_SPLIT) {
        const uint32_t slots = get_arg_val<uint32_t>(0);
        const bool head = get_arg_val<uint32_t>(2) != 0;
        const bool tail = get_arg_val<uint32_t>(3) != 0;
        const uint32_t phases = get_arg_val<uint32_t>(4 + 2 * slots);
        auto ph = [&](uint32_t p, uint32_t f) { return get_arg_val<uint32_t>(5 + 2 * slots + 5 * p + f); };
        const uint32_t last = phases - 1;
        const uint32_t resident = ph(last, 4) + (ph(last, 1) - ph(last, 0)) * ph(last, 3);
        copy_init(cb_codes);
        gguf_fmt_init();
        w.reserve_back(resident);
        for (uint32_t s = 0; s < slots; ++s) {
            uint32_t p = 0;
            for (uint32_t kt = get_arg_val<uint32_t>(4 + 2 * s); kt < get_arg_val<uint32_t>(5 + 2 * s); ++kt) {
                while (kt >= ph(p, 1)) {
                    ++p;
                }
                decode(kt, ph(p, 4) + (kt - ph(p, 0)) * ph(p, 3) + s - ph(p, 2));
            }
        }
        w.push_back(resident);

        CircularBuffer part(cb_part), remote(cb_remote), own(cb_own);
        reconfig_data_format(cb_w, cb_act);
        pack_reconfig_data_format(cb_out);
        w.wait_front(resident);
        uint32_t ct = 0;  // the slots the matmul is set up for (0: not set up)
        // The oldest head partial + the next core's, added in fp32 on the SFPU (both unpacked to DEST), bf16 to c_16.
        auto finish = [&]() {
            reconfig_full_operand_srca(cb_own);
            copy_init(cb_own);
            tile_regs_acquire();
            own.wait_front(1);
            copy_tile(cb_own, 0, 1);
            remote.wait_front(1);
            copy_tile(cb_remote, 0, 2);
            add_binary_tile_init();
            add_binary_tile(1, 2, 0);
            own.pop_front(1);
            remote.pop_front(1);
            tile_regs_commit();
            out.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            out.push_back(1);
            reconfig_data_format(cb_w, cb_act);
            ct = 0;
        };
        for (uint32_t m = 0; m < rows; ++m) {
            tile_regs_acquire();
            uint32_t p = 0;
            for (uint32_t c = 0; c < KT / CH; ++c) {
                act.wait_front(CH);
                for (uint32_t i = 0; i < CH; ++i) {
                    const uint32_t kt = c * CH + i;
                    while (p < phases && kt >= ph(p, 1)) {
                        ++p;
                    }
                    if (p == phases || kt < ph(p, 0)) {
                        continue;  // no slot takes this K tile
                    }
                    if (ph(p, 3) != ct) {
                        ct = ph(p, 3);
                        matmul_block_init(cb_act, cb_w, 0, ct, 1, CH);
                    }
                    matmul_block(cb_act, cb_w, i, ph(p, 4) + (kt - ph(p, 0)) * ct, ph(p, 2), false, ct, 1, CH);
                }
                act.pop_front(CH);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = head; j < slots - tail; ++j) {
                out.reserve_back(1);
                pack_tile(j, cb_out);
                out.push_back(1);
            }
            if (head || tail) {
                pack_reconfig_data_format(cb_part);
                if (head) {
                    own.reserve_back(1);
                    pack_tile(0, cb_own);
                    own.push_back(1);
                }
                if (tail) {
                    part.reserve_back(1);
                    pack_tile(slots - 1, cb_part);
                    part.push_back(1);
                }
                pack_reconfig_data_format(cb_out);
            }
            tile_regs_release();
            if (head && m > 0) {
                finish();
            }
        }
        if (head) {
            finish();
        }
        w.pop_front(resident);
        return;
    }

    if constexpr (GGUF_ROWS_KBLK) {
        constexpr auto cb_part = tt::CBIndex::c_25;
        CircularBuffer part(cb_part);
        const uint32_t nl = get_arg_val<uint32_t>(0);
        const uint32_t mg = get_arg_val<uint32_t>(2), grp = get_arg_val<uint32_t>(3);
        const uint32_t mc = get_arg_val<uint32_t>(4), kb = get_arg_val<uint32_t>(5);
        // c_24 / c_25 are taken whole every K block / M chunk (their capacities, args 6 / 7), so each block's and chunk's
        // tiles start at the buffer's base: tile indices into them never wrap (a shorter last K block, a core with
        // fewer N tiles or a shorter M chunk would otherwise leave the next one straddling the end)
        const uint32_t cap_w = get_arg_val<uint32_t>(6), cap_part = get_arg_val<uint32_t>(7);
        for (uint32_t g = 0; g < mg; ++g) {
            const uint32_t gs = g * rows / mg, ge = (g + 1) * rows / mg;
            const bool own = g == grp && nl > 0;
            for (uint32_t cs = gs; cs < ge; cs += mc) {
                const uint32_t ce = ge - cs < mc ? ge : cs + mc;
                if (own) {
                    part.reserve_back(cap_part);
                }
                for (uint32_t k0 = 0; k0 < KT; k0 += kb) {
                    const uint32_t kn = KT - k0 < kb ? KT - k0 : kb;
                    if (!own) {
                        for (uint32_t m = cs; m < ce; ++m) {
                            for (uint32_t c = 0; c < kn / CH; ++c) {
                                act.wait_front(CH);
                                act.pop_front(CH);
                            }
                        }
                        continue;
                    }
                    reconfig_data_format(cb_codes, cb_codes);
                    pack_reconfig_data_format(cb_w);
                    pack_reconfig_l1_acc(0);
                    copy_init(cb_codes);
                    gguf_fmt_init();
                    w.reserve_back(cap_w);
                    for (uint32_t j = 0; j < nl; ++j) {
                        for (uint32_t kt = k0; kt < k0 + kn; ++kt) {
                            decode(kt, (kt - k0) * nl + j);
                        }
                    }
                    w.push_back(cap_w);

                    reconfig_data_format(cb_w, cb_act);
                    pack_reconfig_data_format(cb_part);
                    w.wait_front(cap_w);
                    uint32_t ct = 0;  // the N tiles the matmul is set up for
                    for (uint32_t m = cs; m < ce; ++m) {
                        for (uint32_t c = 0; c < kn / CH; ++c) {
                            act.wait_front(CH);
                            const bool first = k0 == 0 && c == 0;
                            for (uint32_t j0 = 0; j0 < nl; j0 += 4) {
                                const uint32_t np = nl - j0 < 4 ? nl - j0 : 4;
                                if (np != ct) {
                                    ct = np;
                                    matmul_block_init(cb_act, cb_w, 0, ct, 1, CH);
                                }
                                tile_regs_acquire();
                                for (uint32_t i = 0; i < CH; ++i) {
                                    matmul_block(cb_act, cb_w, i, (c * CH + i) * nl + j0, 0, false, np, 1, CH);
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                pack_reconfig_l1_acc(first ? 0 : 1);
                                for (uint32_t j = 0; j < np; ++j) {
                                    pack_tile<true>(j, cb_part, (m - cs) * nl + j0 + j);
                                }
                                tile_regs_release();
                            }
                            act.pop_front(CH);
                        }
                    }
                    w.pop_front(cap_w);
                }
                if (!own) {
                    continue;
                }
                // the chunk's fp32 sums to bf16, row block major
                pack_reconfig_l1_acc(0);
                part.push_back(cap_part);
                part.wait_front(cap_part);
                reconfig_data_format_srca(cb_part);
                pack_reconfig_data_format(cb_out);
                copy_init(cb_part);
#if GGUF_ROWS_KPAIR
                const uint32_t half = get_arg_val<uint32_t>(8);
                CircularBuffer send(tt::CBIndex::c_17), recv(tt::CBIndex::c_18);
                for (uint32_t m = cs; m < ce; ++m) {
                    const bool mine = m % 2 == half;
                    pack_reconfig_data_format(mine ? cb_out : tt::CBIndex::c_17);
                    for (uint32_t j = 0; j < nl; ++j) {
                        copy_init(cb_part);
                        tile_regs_acquire();
                        copy_tile(cb_part, (m - cs) * nl + j, mine ? 1 : 0);
                        if (mine) {
                            recv.wait_front(1);
                            copy_tile(tt::CBIndex::c_18, 0, 2);
                            add_binary_tile_init();
                            add_binary_tile(1, 2, 0);
                            recv.pop_front(1);
                        }
                        tile_regs_commit();
                        CircularBuffer & to = mine ? out : send;
                        to.reserve_back(1);
                        tile_regs_wait();
                        pack_tile(0, mine ? cb_out : tt::CBIndex::c_17);
                        to.push_back(1);
                        tile_regs_release();
                    }
                }
#else
                for (uint32_t t = 0; t < (ce - cs) * nl; ++t) {
                    tile_regs_acquire();
                    copy_tile(cb_part, t, 0);
                    tile_regs_commit();
                    out.reserve_back(1);
                    tile_regs_wait();
                    pack_tile(0, cb_out);
                    out.push_back(1);
                    tile_regs_release();
                }
#endif
                part.pop_front(cap_part);
            }
        }
        return;
    }

    const uint32_t nl = get_arg_val<uint32_t>(0);
    for (uint32_t p = 0; p < PASSES; ++p) {
        const uint32_t j0 = p * NP;
        const uint32_t np = j0 >= nl ? 0 : (nl - j0 < NP ? nl - j0 : NP);  // this pass's N tiles
        if (p > 0) {
            // back from the matmul configuration
            reconfig_data_format(cb_codes, cb_codes);
            pack_reconfig_data_format(cb_w);
        }
        copy_init(cb_codes);
        gguf_fmt_init();
        w.reserve_back(np * KT);
        for (uint32_t j = 0; j < np; ++j) {
            for (uint32_t kt = 0; kt < KT; ++kt) {
                decode(kt, kt * np + j);
            }
        }
        w.push_back(np * KT);

        reconfig_data_format(cb_w, cb_act);
        pack_reconfig_data_format(cb_out);
        if (np) {
            matmul_block_init(cb_act, cb_w, 0, np, 1, CH);
            w.wait_front(np * KT);
        }
        for (uint32_t m = 0; m < rows; ++m) {
            if (np == 0) {  // this pass has none of this core's N tiles: take the activation, free its slots
                for (uint32_t c = 0; c < KT / CH; ++c) {
                    act.wait_front(CH);
                    act.pop_front(CH);
                }
                continue;
            }
            tile_regs_acquire();
            for (uint32_t c = 0; c < KT / CH; ++c) {
                act.wait_front(CH);
                for (uint32_t i = 0; i < CH; ++i) {
                    matmul_block(cb_act, cb_w, i, (c * CH + i) * np, 0, false, np, 1, CH);
                }
                act.pop_front(CH);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < np; ++j) {  // one page at a time: c_16 need not be a multiple of np
                out.reserve_back(1);
                pack_tile(j, cb_out);
                out.push_back(1);
            }
            tile_regs_release();
        }
        w.pop_front(np * KT);
    }
}
