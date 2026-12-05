// SPDX-License-Identifier: MIT

// Compute of the quantized-KV decode attention (ttggml::kvq_attend): y = x @ W with W a Q8_0 / Q4_0 cache's records,
// each decoded into DEST and fed to SrcA by MOVD2A (gguf_dest_srca.h, the gguf_linear_compute.cpp pipeline). This core
// runs units [g0, g1) of u = n KN + k (N tile n, K tile k), one segment per N tile it touches, last segment first: a
// head part's fp32 partial (c_17) goes out before the core's other work, and the tail part (only ever the first
// segment, so it runs last) adds the c_18 partials of the cores before it in DEST before packing.
// N tile n is N tile n % NP of problem n / NP.
// KVQ_ACT_RESIDENT = 1: c_1 holds a problem's KN activation tiles, tile k for K tile k, popped when the next segment is
// another problem's; 0: one c_1 tile a unit, in unit order.
// KVQ_VALUES = 1: out^T = V^T x^T. The unit's activation tile (x^T, unpacked into SrcB) moves to SrcA (MOVB2A), then
// the decoded [channel][token] tile moves from DEST into SrcB (MOVD2B, fp32 truncated to TF32, SrcB's format held at
// TF32), so the matmul contracts over tokens with no transpose; the result tile is [channel][row].
// GGUF_PAGE_UNIT, GGUF_SFPU_PACK, GGUF_PAGE_ENTRIES, GGUF_MROWS: as gguf_linear_compute.cpp.
// KVQ_STATS (scores): last, the row maxima of each problem's finished tiles (masked copies from the writer, c_24) as a
// column (c_26), last problem first.
// KVQ_STATS (values, KVQ_MT sum tiles): before a problem's first finished tile, L, every q row's softmax sum, is the
// column sum of the problem's per-core row sums (c_5) and 1 / L goes to the writer (c_6), which spreads it over every
// row (c_7); every finished tile is multiplied by it, so the result is normalized.
// Runtime args: 0 g0, 1 g1, 2 KN, 3 partials the first segment adds (a tail part), else 0, 4 NP.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "gguf/gguf_formats.h"
#include "api/dataflow/circular_buffer.h"
#include "gguf/gguf_dest_srca.h"

#ifndef GGUF_MROWS
#define GGUF_MROWS 32
#endif
#ifndef GGUF_PAGE_UNIT
#define GGUF_PAGE_UNIT 1
#endif
#ifndef GGUF_PAGE_ENTRIES
#define GGUF_PAGE_ENTRIES 8
#endif
#ifndef KVQ_ACT_RESIDENT
#define KVQ_ACT_RESIDENT 1
#endif
#ifndef KVQ_VALUES
#define KVQ_VALUES 0
#endif
#ifndef KVQ_STATS
#define KVQ_STATS 0
#endif

#ifdef TRISC_MATH
// SrcB (the activation) -> SrcA, then DEST tile `src` from `rows` rows on -> SrcB, four rows at a time, in row order (a
// Blackhole MOVB2A also zeroes the next four SrcA rows of its 16-row group).
inline void act_to_srca_dest_to_srcb(std::uint32_t src, std::uint32_t rows) {
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU | p_stall::MATH | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, (src << 6) + rows + ckernel::get_dest_buffer_base());
    math::reset_counters(p_setrwc::SET_ABD_F);
#pragma GCC unroll 16
    for (std::uint32_t r = 0; r < 64; r += 4) {
        TTI_MOVB2A(r, ADDR_MOD_7, p_movb2a::MOV_4_ROWS, r);
    }
#pragma GCC unroll 16
    for (std::uint32_t r = 0; r < 64; r += 4) {
        TTI_MOVD2B(0, r, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, r);
    }
}
#endif
#if GGUF_SFPU_PACK
constexpr std::uint32_t SEM_PAGE = ckernel::semaphore::FPU_SFPU;
constexpr std::uint32_t SEM_DEC = ckernel::semaphore::UNPACK_MATH_DONE;
#endif

void kernel_main() {
    const uint32_t g0 = get_arg_val<uint32_t>(0);
    const uint32_t g1 = get_arg_val<uint32_t>(1);
    const uint32_t kn = get_arg_val<uint32_t>(2);
    const uint32_t parts_first = get_arg_val<uint32_t>(3);
    const uint32_t np = get_arg_val<uint32_t>(4);

    constexpr auto cb_codes = tt::CBIndex::c_0;
    constexpr auto cb_act = tt::CBIndex::c_1;
    constexpr auto cb_out = tt::CBIndex::c_16;
    constexpr auto cb_part = tt::CBIndex::c_17;
    constexpr auto cb_remote = tt::CBIndex::c_18;
    CircularBuffer codes(cb_codes), act(cb_act), out(cb_out);

    compute_kernel_hw_startup(cb_codes, cb_act, cb_out);
    auto matmul_init = [&]() {
        reconfig_full_operand_srca(cb_codes);
        copy_init(cb_codes);
        MATH((gguf_dest::matmul_init_rows<GGUF_MROWS>()));
        UNPACK((TT_SETADCXX(p_setadc::UNP_B, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0x0)));
        gguf_fmt_init();
        MATH(TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 1));
        MATH((cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32))));
#if KVQ_VALUES
        MATH(TTI_SETC16(DISABLE_IMPLIED_SRCB_FMT_Base_ADDR32, 1));
        MATH((cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG1_SrcB_RMW>(to_underlying(DataFormat::Tf32))));
#endif
    };
#if KVQ_VALUES && KVQ_STATS
    constexpr auto cb_scaler = tt::CBIndex::c_2;
    constexpr auto cb_sums = tt::CBIndex::c_5;
    constexpr auto cb_inverse = tt::CBIndex::c_6;
    constexpr auto cb_spread = tt::CBIndex::c_7;
    // 1 / L of a problem, computed before its first finished tile (the reader sends the sums after its first records).
    uint32_t inverse_of = 0xffffffffu;
    auto inverse = [&]() {
        if (inverse_of != 0xffffffffu) {
            cb_pop_front(cb_spread, 1);
        }
        reconfig_data_format(cb_sums, cb_scaler);
        pack_reconfig_data_format(cb_inverse);
        cb_wait_front(cb_sums, KVQ_MT);
        cb_wait_front(cb_scaler, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_sums, cb_scaler, cb_inverse);
        tile_regs_acquire();
        for (uint32_t i = 0; i < KVQ_MT; i++) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_sums, cb_scaler, i, 0, 0);
        }
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        cb_reserve_back(cb_inverse, 1);
        tile_regs_wait();
        pack_tile(0, cb_inverse);
        tile_regs_release();
        cb_push_back(cb_inverse, 1);
        reduce_uninit();
        cb_pop_front(cb_sums, KVQ_MT);
        pack_reconfig_data_format(cb_out);
        reconfig_data_format_srcb(cb_act);
    };
#endif
    matmul_init();
    bool reinit = false;  // the matmul state was changed after the last segment
#if GGUF_SFPU_PACK
    MATH((ckernel::gguf_matmul_done_init<GGUF_FMT>()));
    MATH((ckernel::t6_semaphore_init(SEM_PAGE, 0, 2)));
    PACK((ckernel::t6_semaphore_init(SEM_DEC, 0, 2)));
#endif

    [[maybe_unused]] uint32_t act_ready = 0;
    [[maybe_unused]] uint32_t act_problem = 0xffffffffu;
    constexpr uint32_t U = GGUF_PAGE_UNIT;
    uint32_t page_at = 0;
#ifdef TRISC_UNPACK
    auto unpack_unit = [&](uint32_t j) {
        const uint32_t id = get_operand_id(cb_codes);
        const auto& cb = get_local_cb_interface(id);
        llk_unpack_A_impl<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
            cb.fifo_rd_ptr - 1 - j * cb.fifo_page_size, unpack_src_format[id], unpack_dst_format[id]);
    };
#endif
    std::uint32_t page_faces = 0;
    MATH((page_faces = get_operand_num_faces(get_operand_id(cb_codes))));

    const uint32_t n_first = g0 / kn;
    for (uint32_t n = g1 > g0 ? (g1 - 1) / kn + 1 : n_first; n-- > n_first;) {
        const uint32_t k0 = g0 > n * kn ? g0 - n * kn : 0;
        const uint32_t k1 = g1 < (n + 1) * kn ? g1 - n * kn : kn;
        const bool head = k1 < kn;
        const uint32_t parts = !head && k0 > 0 ? parts_first : 0;
        [[maybe_unused]] const uint32_t problem = n / np;

#if KVQ_VALUES && KVQ_STATS
        if (!head && inverse_of != problem) {
            inverse();
            inverse_of = problem;
            reinit = true;
        }
#endif
#if KVQ_ACT_RESIDENT && defined(TRISC_UNPACK)
        if (problem != act_problem) {
            if (act_problem != 0xffffffffu) {
                act.wait_front(kn);
                act.pop_front(kn);
            }
            act_problem = problem;
            act_ready = 0;
        }
#endif
        if (reinit) {
            matmul_init();
            reinit = false;
        }
        tile_regs_acquire();
#if GGUF_SFPU_PACK
        MATH(TTI_ZEROACC(p_zeroacc::CLR_ALL, 1, 1, ADDR_MOD_3, 0));
        MATH((gguf_dest::record_matmul<GGUF_MROWS>()));
#else
        gguf_zero_tile(0);
#endif
        uint32_t held = 1;
        if constexpr (U > 1) {
            held = U - page_at % U < k1 - k0 ? U - page_at % U : k1 - k0;
            codes.wait_front(held);
            UNPACK((unpack_unit(page_at % U)));
        } else {
            codes.wait_front(1);
            UNPACK((llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
                cb_codes, 0)));
        }
        MATH((gguf_dest::page_post(2)));
        MATH((gguf_dest::page_wait(2, page_faces)));
#if GGUF_SFPU_PACK
        MATH((ckernel::t6_semaphore_post<p_stall::MATH>(SEM_PAGE)));
#endif
        uint32_t set = 0;
        for (uint32_t kt = k0; kt < k1; ++kt) {
            const uint32_t out_slot = set ? 4 : 1;
            const uint32_t next_page = set ? 2 : 5;
            const bool copy = kt + 1 < k1 && (U == 1 || (page_at + 1) % U == 0);
            if (copy) {
                MATH((gguf_dest::page_post(next_page)));
            }
            const uint32_t rows = page_at % U * 2 * GGUF_PAGE_ENTRIES;
#if GGUF_SFPU_PACK
            PACK(TTI_SEMWAIT(
                p_stall::STALL_SFPU | p_stall::STALL_CFG, semaphore::t6_sem(SEM_PAGE), p_stall::STALL_ON_ZERO));
            if (kt == k0) {
                gguf_zero_tile(0);
            }
            gguf_fmt_decode_tile<GGUF_FMT>(out_slot, 0, rows);
            PACK((ckernel::t6_semaphore_get<p_stall::WAIT_SFPU>(SEM_PAGE)));
            PACK((ckernel::t6_semaphore_post<p_stall::NONE>(SEM_DEC)));
#else
            gguf_fmt_decode_tile<GGUF_FMT>(out_slot, 0, rows);
            MATH((gguf_dest::record_matmul<GGUF_MROWS>()));
#endif
#ifdef TRISC_UNPACK
            const auto& act_if = get_local_cb_interface(get_operand_id(cb_act));
#if KVQ_ACT_RESIDENT
            if (kt >= act_ready) {
                act_ready = kt + 1;
                act.wait_front(act_ready);
            }
            gguf_dest::srca_to_math();
            gguf_dest::unpack_srcb_tile(act_if.fifo_rd_ptr - 1 + kt * act_if.fifo_page_size);
#else
            act.wait_front(1);
            gguf_dest::srca_to_math();
            gguf_dest::unpack_srcb_tile(act_if.fifo_rd_ptr - 1);
            act.pop_front(1);
#endif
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
                codes.pop_front(1);
                codes.wait_front(1);
                UNPACK((llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
                    cb_codes, 0)));
                // The copy must be done before SrcA is used (gguf_linear_compute.cpp).
                MATH((gguf_dest::page_wait(next_page, page_faces)));
#if GGUF_SFPU_PACK
                MATH((ckernel::t6_semaphore_post<p_stall::MATH>(SEM_PAGE)));
#endif
            }
#if GGUF_SFPU_PACK
            MATH(TTI_SEMWAIT(
                p_stall::STALL_MATH | p_stall::STALL_SYNC, semaphore::t6_sem(SEM_DEC), p_stall::STALL_ON_ZERO));
            MATH((ckernel::t6_semaphore_get<p_stall::NONE>(SEM_DEC)));
#endif
#if KVQ_VALUES
            MATH((act_to_srca_dest_to_srcb(out_slot, rows)));
#else
            MATH((gguf_dest::dest_to_srca(out_slot, rows)));
#endif
#if GGUF_SFPU_PACK
            if (!copy && kt + 1 < k1) {
                MATH((ckernel::t6_semaphore_post<p_stall::MATH>(SEM_PAGE)));
            }
#endif
            MATH((gguf_dest::srca_matmul(0)));
#if GGUF_SFPU_PACK
            MATH((ckernel::gguf_matmul_done<GGUF_FMT>()));
#endif
            set ^= copy ? 1 : 0;
            page_at++;
        }
        codes.pop_front(held);
        if (parts) {
            // The partials (fp32 bits) to DEST slots 1 .. parts, added into the accumulator on the SFPU.
            CircularBuffer remote(cb_remote);
            reconfig_full_operand_srca(cb_remote);
            copy_init(cb_remote);
            remote.wait_front(parts);
            for (uint32_t p = 0; p < parts; p++) {
                copy_tile(cb_remote, p, 1 + p);
            }
            add_binary_tile_init();
            for (uint32_t p = 0; p < parts; p++) {
                add_binary_tile(0, 1 + p, 0);
            }
            remote.pop_front(parts);
            reinit = true;
        }
#if KVQ_VALUES && KVQ_STATS
        if (!head) {
            reconfig_full_operand_srca(cb_spread);
            copy_init(cb_spread);
            cb_wait_front(cb_spread, 1);
            copy_tile(cb_spread, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            reinit = true;
        }
#endif
        tile_regs_commit();
        if (head) {
            CircularBuffer part(cb_part);
            part.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(cb_part);
            pack_tile(0, cb_part);
            pack_reconfig_data_format(cb_out);
            tile_regs_release();
            part.push_back(1);
        } else {
            out.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            out.push_back(1);
        }
    }
    MATH(TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 0));
#if KVQ_VALUES
    MATH(TTI_SETC16(DISABLE_IMPLIED_SRCB_FMT_Base_ADDR32, 0));
#endif
#if KVQ_STATS && !KVQ_VALUES
    // The row maxima of the finished tiles (the writer's masked copies, c_24) as a column (c_26).
    const uint32_t f0 = g0 / kn, f1 = g1 > g0 ? g1 / kn : f0;
    if (f1 > f0) {
        constexpr auto cb_scaler = tt::CBIndex::c_2, cb_masked = tt::CBIndex::c_24, cb_maxima = tt::CBIndex::c_26;
        reconfig_data_format(cb_masked, cb_scaler);
        pack_reconfig_data_format(cb_maxima);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_masked, cb_scaler, cb_maxima);
        cb_wait_front(cb_scaler, 1);
        for (uint32_t p = (f1 - 1) / np + 1; p-- > f0 / np;) {
            const uint32_t lo = p * np > f0 ? p * np : f0, hi = (p + 1) * np < f1 ? (p + 1) * np : f1;
            cb_wait_front(cb_masked, hi - lo);
            tile_regs_acquire();
            for (uint32_t i = 0; i < hi - lo; i++) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_masked, cb_scaler, i, 0, 0);
            }
            tile_regs_commit();
            cb_reserve_back(cb_maxima, 1);
            tile_regs_wait();
            pack_tile(0, cb_maxima);
            tile_regs_release();
            cb_push_back(cb_maxima, 1);
            cb_pop_front(cb_masked, hi - lo);
        }
        reduce_uninit();
    }
#endif
}
