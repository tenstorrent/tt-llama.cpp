// SPDX-License-Identifier: MIT

// Decode matmul fed from DEST (ttggml::gguf_linear): a decoded weight tile never goes back to L1. Per N-tile segment one
// full-sync DEST acquire holds the Float32 accumulator (slot 0) and two sets of (decoded tile, page, decoder scratch),
// slots 1-3 for even K tiles and 4-6 for odd. Per K tile:
//   unpack: SrcA handed to math, activation tile -> SrcB, then the next tile's page -> DEST (the other set);
//   math:   wait for the page, post the next page's DEST slot to the unpacker, SFPU decode, MOVD2A decoded tile -> SrcA
//           (fp32 truncated to TF32), stock matmul MOP into slot 0.
// GGUF_PAGE_UNIT = U > 1: U consecutive pages go into DEST in one copy; slot sets alternate per unit.
// Runtime args: segments, then (first K tile, end K tile, role) per segment, so an N tile's K tiles can split across up
// to eight cores: role 0 = whole N tile (bf16 to c_16); 1 / 2 = later / first K tiles (fp32 partial to c_17, sent to the
// finishing core's c_18 or kept in c_20); 3 = no K work: c_20 plus up to 7 c_18 partials added in fp32 on the SFPU.
// GGUF_LK_TC / GGUF_LK_T0 / GGUF_LK_T1 = n > 0 (codebook formats): pack / unpack / math thread also look up n pages per group.
// GGUF_SFPU_PACK = 1: the pack thread decodes, overlapping the math thread's MOVD2A and matmul of the previous tile. Three
// Tensix semaphores: PAGE (math -> pack) page k in DEST; DEC (pack -> math) decoded tile k done; PACK_DONE (math -> pack)
// matmul of tile k done, which an SFPLOADMACRO body (gguf_body_waits_matmul) waits for. One Revert of all DEST after the
// acquire keeps every row valid so same-cycle writes of the two threads cannot drop a row.
// GGUF_K4_PIPE = 1 (Q4_K, Q5_K): the pack thread unpacks a group's scales once, at its first tile.
// GGUF_GROUPS = 1 (expert stack): segments run once per active group (count posted in c_4); GGUF_SHARED = 1 shares one
// activation row block; GGUF_RESIDENT = 1 keeps every group's row block and partials in L1 for the call.
// GGUF_GLU = 1 / 2 / 3 (stacked, gguf_glu): the GLU epilogue. An output tile is a (gate, up) pair whose K tiles run 0 ..
// 2 KT - 1, the gate's first: K tile kt multiplies activation tile kt % KT into DEST slot 0 (gate) or 7 (up). A whole
// pair applies act(slot 0) * slot 7 on the SFPU (math thread) and packs the product; a partial is the two tiles; a finish
// adds up to GLU_PARTS pairs into slots 0 / 1. 1 = gelu (tanh form), 2 = gelu (erf), 3 = silu.
// GGUF_ADDEND = 1 (one weight): the core finishing an output tile (role 0 after its K tiles, role 3 after the partials) adds
// the addend's tile (c_21, bf16) in fp32 in DEST before the pack rounds the result; the decode state is set again when
// another segment follows.
// Compile args: 0 = G, 1 = CPP, 2 = K tiles.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "gguf/gguf_formats.h"
#include "api/dataflow/circular_buffer.h"
#include "gguf/gguf_dest_srca.h"

#ifndef GGUF_GLU
#define GGUF_GLU 0
#endif
#if GGUF_GLU
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/gelu.h"
#if GGUF_GROUPS || !GGUF_STACKED
#error "GGUF_GLU runs on the stacked form only"
#endif
// act(DEST slot 0) * DEST slot `up` into slot 0, in fp32: the activations ttnn's GLU multiply runs (GELU_TANH accurate,
// GELU accurate, SILU).
inline void glu_epilogue(uint32_t up) {
#if GGUF_GLU == 1
    gelu_tanh_tile_init<false>();
    gelu_tanh_tile<DST_ACCUM_MODE, false>(0);
#elif GGUF_GLU == 2
    gelu_tile_init<false>();
    gelu_tile<false>(0);
#else
    silu_tile_init();
    silu_tile(0);
#endif
    mul_binary_tile_init();
    mul_binary_tile(0, up, 0);
}
#endif
constexpr uint32_t GLU_UP = 7;  // GGUF_GLU: the up accumulator's DEST slot

#ifndef GGUF_GROUPS
#define GGUF_GROUPS 0
#endif
#ifndef GGUF_SHARED
#define GGUF_SHARED 0
#endif
#ifndef GGUF_PMAX
#define GGUF_PMAX 1
#endif
#ifndef GGUF_RESIDENT
#define GGUF_RESIDENT 0
#endif
#ifndef GGUF_MROWS
#define GGUF_MROWS 32  // activation rows a row block holds, rounded up to 8, 16 or 32: the matmul's MVMULs
#endif
#ifndef GGUF_PAGE_UNIT
#define GGUF_PAGE_UNIT 1
#endif
#ifndef GGUF_PAGE_ENTRIES
#define GGUF_PAGE_ENTRIES 8  // dst_reg entries (two DEST rows each) of a page
#endif
#ifndef GGUF_ACT_FACES
#define GGUF_ACT_FACES 4  // faces of an activation tile in c_1 (2: its upper 16 rows, for GGUF_MROWS <= 16)
#endif
#ifndef GGUF_K4_PIPE
#define GGUF_K4_PIPE 0
#endif
#ifndef GGUF_ADDEND
#define GGUF_ADDEND 0
#endif
#if GGUF_ADDEND && GGUF_GROUPS
#error "GGUF_ADDEND needs one weight"
#endif
#if GGUF_K4_PIPE && !(GGUF_SFPU_PACK && GGUF_PAGE_UNIT == 1)
#error "GGUF_K4_PIPE needs the pack-thread decode, one page per K tile"
#endif
#if GGUF_SFPU_PACK && GGUF_LK_TC
#error "GGUF_SFPU_PACK needs the pack thread free of lookups"
#endif
#if GGUF_SFPU_PACK
constexpr std::uint32_t SEM_PAGE = ckernel::semaphore::FPU_SFPU;
constexpr std::uint32_t SEM_DEC = ckernel::semaphore::UNPACK_MATH_DONE;
#endif
#if (GGUF_LK_TC && defined(TRISC_PACK)) || (GGUF_LK_T0 && defined(TRISC_UNPACK)) || (GGUF_LK_T1 && defined(TRISC_MATH))
#include "gguf/gguf_lk_trisc.h"
#endif

void kernel_main() {
    constexpr uint32_t G = get_compile_time_arg_val(0);
    constexpr uint32_t CPP = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    const uint32_t items = get_arg_val<uint32_t>(0);

    constexpr auto cb_codes = tt::CBIndex::c_0;
    constexpr auto cb_act = tt::CBIndex::c_1;
    constexpr auto cb_out = tt::CBIndex::c_16;
    constexpr auto cb_part = tt::CBIndex::c_17;
    constexpr auto cb_remote = tt::CBIndex::c_18;
    constexpr auto cb_own = tt::CBIndex::c_20;
    CircularBuffer codes(cb_codes), act(cb_act), out(cb_out);

    compute_kernel_hw_startup(cb_codes, cb_act, cb_out);  // formats: unpacker A UInt32 pages, B bf16, pack per c_16
    // The decode matmul's state; set again after a finish (role 3) when another group follows.
    auto matmul_init = [&]() {
        reconfig_full_operand_srca(cb_codes);
        copy_init(cb_codes);                                             // unpacker A: page -> DEST (MOP), datacopy
        MATH((gguf_dest::matmul_init_rows<GGUF_MROWS>()));               // matmul MOP and ADDR_MOD 0..5
        UNPACK((TT_SETADCXX(p_setadc::UNP_B, GGUF_ACT_FACES * FACE_R_DIM * FACE_C_DIM - 1, 0x0)));  // unpacker B
        gguf_fmt_init();
        MATH(TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 1));
        MATH((cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32))));
    };
    matmul_init();
#if GGUF_ADDEND
    // DEST slot 0 += the addend's tile, through slot `via`; the SrcA format is the addend's for the copy.
    auto add_addend = [&](uint32_t via) {
        constexpr auto cb_addend = tt::CBIndex::c_21;
        CircularBuffer addend(cb_addend);
        MATH(TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 0));
        reconfig_full_operand_srca(cb_addend);
        copy_init(cb_addend);
        addend.wait_front(1);
        copy_tile(cb_addend, 0, via);
        add_binary_tile_init();
        add_binary_tile(0, via, 0);
        addend.pop_front(1);
    };
#endif
#if GGUF_SFPU_PACK
    MATH((ckernel::gguf_matmul_done_init<GGUF_FMT>()));
    MATH((ckernel::t6_semaphore_init(SEM_PAGE, 0, 2)));
    PACK((ckernel::t6_semaphore_init(SEM_DEC, 0, 2)));
#endif

    [[maybe_unused]] std::uint32_t act_ready = 0;  // K tiles known to be in c_1 (unpack thread)
    constexpr uint32_t U = GGUF_PAGE_UNIT;
    uint32_t page_at = 0;  // U > 1: this core's pages consumed so far
#ifdef TRISC_UNPACK
    // The unit holding the page at c_0's front, from that page's place j in it, into the DEST tile the math thread set.
    auto unpack_unit = [&](uint32_t j) {
        const uint32_t id = get_operand_id(cb_codes);
        const auto& cb = get_local_cb_interface(id);
        llk_unpack_A_impl<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
            cb.fifo_rd_ptr - 1 - j * cb.fifo_page_size, unpack_src_format[id], unpack_dst_format[id]);
    };
#endif
    std::uint32_t page_faces = 0;
    MATH((page_faces = get_operand_num_faces(get_operand_id(cb_codes))));
#if GGUF_LK_TC && defined(TRISC_PACK)
    GgufLkTrisc<0, GGUF_LK_NC, GGUF_LK_TC> lk;
    // Lookups while the math thread holds DEST (MATH_PACK 0) or the packer has not yet released it (1): this core never waits
    // on the Tensix with a request open, since the math thread may need that group. The release is waited for on a semaphore
    // posted behind it, because the math thread may commit again before a poll of MATH_PACK sees the 0.
    constexpr std::uint32_t SEM_LK = ckernel::semaphore::FPU_SFPU;
    ckernel::t6_semaphore_init(SEM_LK, 0, 1);
    auto lk_wait_math = [&](std::uint32_t v) {
        if (v == 0) {
            ckernel::t6_semaphore_post<p_stall::NONE>(SEM_LK);
            while (ckernel::semaphore_read(SEM_LK) == 0) {
                lk.serve();
            }
            ckernel::semaphore_get(SEM_LK);
            return;
        }
        while (ckernel::semaphore_read(ckernel::semaphore::MATH_PACK) != v) {
            lk.serve();
        }
    };
#define GGUF_LK_WAIT_MATH(v) lk_wait_math(v)
#else
#define GGUF_LK_WAIT_MATH(v)
#endif
#if GGUF_LK_T0 && defined(TRISC_UNPACK)
    GgufLkTrisc<4, GGUF_LK_NC + GGUF_LK_TC, GGUF_LK_T0> lk0;
    // the page at c_0's front has arrived (llk_wait_tiles' test, without the wait)
    auto page_in = [&]() {
        constexpr auto id = static_cast<std::uint32_t>(cb_codes);
        const auto received =
            static_cast<std::uint16_t>(reg_read(reinterpret_cast<std::uint32_t>(get_cb_tiles_received_ptr(id))));
        return static_cast<std::uint16_t>(received - get_local_cb_interface(id).tiles_acked) != 0;
    };
    auto lk_wait_page = [&]() {
        while (!page_in()) {
            lk0.serve();
        }
    };
#define GGUF_LK_WAIT_PAGE() lk_wait_page()
#else
#define GGUF_LK_WAIT_PAGE()
#endif
#if GGUF_LK_T1
    // The math thread has no CB interfaces: the unpack thread sends it c_12's address.
    UNPACK((ckernel::mailbox_write(
        ckernel::ThreadId::MathThreadId,
        get_local_cb_interface(static_cast<std::uint32_t>(tt::CBIndex::c_12)).fifo_rd_ptr << cb_addr_shift)));
#endif
#if GGUF_LK_T1 && defined(TRISC_MATH)
    GgufLkTrisc<8, GGUF_LK_NC + GGUF_LK_TC + GGUF_LK_T0, GGUF_LK_T1> lk1;
    // The group's share, before its first page: the reader pushes the group only once every engine has answered.
    auto lk_serve_group = [&]() {
        while (!lk1.serve()) {
        }
    };
#define GGUF_LK_SERVE_GROUP() lk_serve_group()
#else
#define GGUF_LK_SERVE_GROUP()
#endif
    uint32_t runs = 1;
#if GGUF_GROUPS
    // The groups that run: the unpack thread reads the writer's count and sends it to the other two.
    UNPACK(({
        CircularBuffer count(tt::CBIndex::c_4);
        count.wait_front(1);
        asm volatile("fence" ::: "memory");
        runs = *reinterpret_cast<volatile uint32_t*>(
            get_local_cb_interface(static_cast<uint32_t>(tt::CBIndex::c_4)).fifo_rd_ptr << cb_addr_shift);
        count.pop_front(1);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, runs);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, runs);
    }));
    MATH((runs = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    PACK((runs = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId)));
#endif
    // Group by group, each its segments; GGUF_RESIDENT: segment by segment, each group's block r at K tile r KT.
    for (uint32_t step = 0; step < runs * items; ++step) {
        const uint32_t r = GGUF_RESIDENT ? step % runs : step / items;
        const uint32_t s = GGUF_RESIDENT ? step / runs : step % items;
        const uint32_t block = GGUF_RESIDENT && !GGUF_SHARED ? r * KT : 0;
        if (GGUF_GROUPS && !GGUF_RESIDENT && !GGUF_SHARED && s == 0 && r > 0) {
            // The previous group's row block makes room for the writer's next. A core whose segments start past K tile 0 has not
            // waited for the whole block, so popping tiles not yet pushed would put the acknowledged count ahead.
            UNPACK((act.wait_front(KT)));
            act.pop_front(KT);
            act_ready = 0;
        }
        {
            const uint32_t k0 = get_arg_val<uint32_t>(1 + 3 * s);
            const uint32_t k1 = get_arg_val<uint32_t>(2 + 3 * s);
            const uint32_t role = get_arg_val<uint32_t>(3 + 3 * s);
            if (role == 3) {
                // The partials are 32x32 tiles of fp32 bits: this core's unpacked to DEST slot 0, the k0 others' to slots 1 .. k0 and
                // added on the SFPU in fp32. The matmul state is set again only when another group follows.
                const uint32_t parts = k0;
                CircularBuffer own(cb_own), remote(cb_remote);
                reconfig_full_operand_srca(cb_own);
                copy_init(cb_own);
                tile_regs_acquire();
#if GGUF_GLU
                // own pair to slots 0 / 1, pair p to slots 2 + 2 p / 3 + 2 p; the sums into 0 / 1, then the epilogue
                own.wait_front(2);
                copy_tile(cb_own, 0, 0);
                copy_tile(cb_own, 1, 1);
                remote.wait_front(2 * parts);
                for (uint32_t p = 0; p < 2 * parts; p++) {
                    copy_tile(cb_remote, p, 2 + p);
                }
                add_binary_tile_init();
                for (uint32_t p = 0; p < parts; p++) {
                    add_binary_tile(0, 2 + 2 * p, 0);
                    add_binary_tile(1, 3 + 2 * p, 1);
                }
                glu_epilogue(1);
                own.pop_front(2);
                remote.pop_front(2 * parts);
                tile_regs_commit();
                GGUF_LK_WAIT_MATH(1);
                out.reserve_back(1);
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                out.push_back(1);
                GGUF_LK_WAIT_MATH(0);
                if (s + 1 < items) {
                    matmul_init();
                }
                continue;
#endif
                own.wait_front(1);
                copy_tile(cb_own, 0, 0);
                remote.wait_front(parts);
                for (uint32_t p = 0; p < parts; p++) {
                    copy_tile(cb_remote, p, 1 + p);
                }
                add_binary_tile_init();
                for (uint32_t p = 0; p < parts; p++) {
                    add_binary_tile(0, 1 + p, 0);
                }
#if GGUF_ADDEND
                add_addend(1);
#endif
                own.pop_front(1);
                remote.pop_front(GGUF_GROUPS ? GGUF_PMAX : parts);
                tile_regs_commit();
                GGUF_LK_WAIT_MATH(1);
                out.reserve_back(1);
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                out.push_back(1);
                GGUF_LK_WAIT_MATH(0);
                if ((GGUF_GROUPS && !GGUF_RESIDENT && r + 1 < runs) || (GGUF_ADDEND && step + 1 < runs * items)) {
                    matmul_init();
                }
                continue;
            }
            tile_regs_acquire();
#if GGUF_SFPU_PACK
            // Every DEST row valid until the release clears them (ZEROACC Revert).
            MATH(TTI_ZEROACC(p_zeroacc::CLR_ALL, 1, 1, ADDR_MOD_3, 0));
            MATH((gguf_dest::record_matmul<GGUF_MROWS>()));
#else
            gguf_zero_tile(0);
            if (GGUF_GLU) {
                gguf_zero_tile(GLU_UP);
            }
#endif
            uint32_t held = 1;  // pages of the unit in DEST at c_0's front
            if constexpr (U > 1) {
                held = U - page_at % U < k1 - k0 ? U - page_at % U : k1 - k0;
                codes.wait_front(held);
                UNPACK((unpack_unit(page_at % U)));
            } else {
                GGUF_LK_WAIT_PAGE();
                codes.wait_front(1);
                GGUF_LK_SERVE_GROUP();
                UNPACK((llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
                    cb_codes, 0)));
            }
            MATH((gguf_dest::page_post(2)));
            MATH((gguf_dest::page_wait(2, page_faces)));
#if GGUF_SFPU_PACK
            MATH((ckernel::t6_semaphore_post<p_stall::MATH>(SEM_PAGE)));
#endif
            uint32_t set = 0;  // slot set of this tile: they alternate per page copy
            for (uint32_t kt = k0; kt < k1; ++kt) {
                const uint32_t t = kt % G;
                const uint32_t out_slot = set ? 4 : 1;  // decoded tile; its page tile is out_slot + 1, scratch + 2
                const uint32_t next_page = set ? 2 : 5;
                const bool copy = kt + 1 < k1 && (U == 1 || (page_at + 1) % U == 0);
                if (copy) {
                    // Next page into the other set while this tile decodes. The post waits for the previous matmul.
                    MATH((gguf_dest::page_post(next_page)));
                }
                const uint32_t rows = page_at % U * 2 * GGUF_PAGE_ENTRIES;
#if GGUF_SFPU_PACK
                // Pack thread: page k in DEST (STALL_CFG: the decoder's SETC16 waits too), accumulator zeroed with the segment's first
                // tile, decode, then hand the tile to the math thread.
                PACK(TTI_SEMWAIT(
                    p_stall::STALL_SFPU | p_stall::STALL_CFG, semaphore::t6_sem(SEM_PAGE), p_stall::STALL_ON_ZERO));
                if (kt == k0) {
                    gguf_zero_tile(0);
                    if (GGUF_GLU) {
                        gguf_zero_tile(GLU_UP);
                    }
                }
#if GGUF_K4_PIPE
                if (t == 0 || kt == k0) {
                    gguf_fmt_group<GGUF_FMT>(out_slot);
                }
#endif
                gguf_fmt_decode_tile<GGUF_FMT>(out_slot, t, rows);
                PACK((ckernel::t6_semaphore_get<p_stall::WAIT_SFPU>(SEM_PAGE)));
                PACK((ckernel::t6_semaphore_post<p_stall::NONE>(SEM_DEC)));
#else
                gguf_fmt_decode_tile<GGUF_FMT>(out_slot, t, rows);
                // The decode may have recorded over the replays of the matmul MOP: record its MVMULs again, ahead of the next page's wait
                // (recording at the matmul hung the core).
                MATH((gguf_dest::record_matmul<GGUF_MROWS>()));
#endif
#ifdef TRISC_UNPACK
                const uint32_t ka = GGUF_GLU && kt >= KT ? kt - KT : kt;  // the activation tile
                if (block + ka >= act_ready) {
                    const uint32_t end = (ka / GGUF_ACT_CHUNK + 1) * GGUF_ACT_CHUNK;
                    act_ready = block + (end < KT ? end : KT);
                    act.wait_front(act_ready);
                }
                gguf_dest::srca_to_math();
                const uint32_t act_id = get_operand_id(cb_act);
                const auto& act_if = get_local_cb_interface(act_id);
                gguf_dest::unpack_srcb_tile(act_if.fifo_rd_ptr - 1 + (block + ka) * act_if.fifo_page_size);
#endif
                if (copy && U > 1) {
                    codes.pop_front(held);
                    held = k1 - kt - 1 < U ? k1 - kt - 1 : U;
                    codes.wait_front(held);
                    UNPACK((unpack_unit(0)));
                    MATH((gguf_dest::page_wait(next_page, page_faces)));
#if GGUF_SFPU_PACK
                    MATH((ckernel::t6_semaphore_post<p_stall::MATH>(SEM_PAGE)));
#endif
                } else if (copy) {
                    if ((kt + 1) % G % CPP == 0) {
                        codes.pop_front(1);
                        GGUF_LK_WAIT_PAGE();
                        codes.wait_front(1);
                    }
                    UNPACK((llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
                        cb_codes, 0)));
                    // The copy must be done before SrcA is used: while it runs the unpacker has SrcA's address swizzle off, and an overlapping
                    // MOVD2A or matmul computes wrong tiles.
                    MATH((gguf_dest::page_wait(next_page, page_faces)));
#if GGUF_SFPU_PACK
                    MATH((ckernel::t6_semaphore_post<p_stall::MATH>(SEM_PAGE)));
#endif
                }
#if GGUF_SFPU_PACK
                // Math thread: decoded tile k. The next page was handed over first so decodes run back to back; its ZEROACC Revert may
                // meet the SFPU's writes of tile k, rows valid since the acquire.
                MATH(TTI_SEMWAIT(
                    p_stall::STALL_MATH | p_stall::STALL_SYNC, semaphore::t6_sem(SEM_DEC), p_stall::STALL_ON_ZERO));
                MATH((ckernel::t6_semaphore_get<p_stall::NONE>(SEM_DEC)));
#endif
                MATH((gguf_dest::dest_to_srca(out_slot, rows)));
#if GGUF_SFPU_PACK
                if (!copy && kt + 1 < k1) {
                    // the next tile of this page unit decodes over rows this MOVD2A read
                    MATH((ckernel::t6_semaphore_post<p_stall::MATH>(SEM_PAGE)));
                }
#endif
                MATH((gguf_dest::srca_matmul(GGUF_GLU && kt >= KT ? GLU_UP : 0)));
#if GGUF_SFPU_PACK
                MATH((ckernel::gguf_matmul_done<GGUF_FMT>()));  // the next decode's SFPLOADMACRO body may start
#endif
                if (kt + 1 < k1 && (kt + 1) % G == 0) {
                    GGUF_LK_SERVE_GROUP();  // while the Tensix waits for the next group's first page
                }
                set ^= copy ? 1 : 0;
                page_at++;
            }
            codes.pop_front(held);
#if GGUF_GLU
            if (role == 0) {
                glu_epilogue(GLU_UP);
            }
#endif
#if GGUF_ADDEND
            if (role == 0) {
                add_addend(1);
            }
#endif
            tile_regs_commit();
            if (role != 0) {
                constexpr uint32_t part_tiles = GGUF_GLU ? 2 : 1;
                CircularBuffer part(cb_part);
                GGUF_LK_WAIT_MATH(1);
                part.reserve_back(part_tiles);
                tile_regs_wait();
                pack_reconfig_data_format(cb_part);
                pack_tile(0, cb_part);
                if (GGUF_GLU) {
                    pack_tile(GLU_UP, cb_part);
                }
                pack_reconfig_data_format(cb_out);
                tile_regs_release();
                part.push_back(part_tiles);
                GGUF_LK_WAIT_MATH(0);
            } else {
                GGUF_LK_WAIT_MATH(1);
                out.reserve_back(1);
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                out.push_back(1);
                GGUF_LK_WAIT_MATH(0);
                if ((GGUF_GLU || GGUF_ADDEND) && s + 1 < items) {
                    matmul_init();  // the epilogue's or the addend's SFPU state, then the decoder's again
                }
            }
        }
    }
    MATH(TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 0));
}
