// SPDX-License-Identifier: MIT

// Matmul with SrcA fed from DEST (gguf_mm_fmt_dest.cpp, gguf_int8_dest_mm.cpp). Unpack thread: hand SrcA to the math
// thread, activation tile -> SrcB. Math thread: a page -> DEST with copy_tile's unpack-to-DEST step split in two,
// DEST tile -> SrcA (MOVD2A), the matmul MOP (D += SrcB * SrcA). The caller sets SrcA's ALU format (implied formats
// off) and initialises the matmul MOP.

#pragma once

#include <cstdint>

namespace gguf_dest {

#ifdef TRISC_UNPACK
// Hands the next SrcA bank to the math thread (as llk_unpack_A_sdpa.h does for SrcB).
inline void srca_to_math() {
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::UNPACK);
    TTI_UNPACR_NOP(SrcA, 0, 0, p_unpacr_nop::SET_DVALID, 0, 1, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
}

// One 32x32 tile at L1 address `address` (16-byte units) into SrcB with unpacker B, in its own config context (the
// sequence _llk_unpack_AB_matmul_ uses for in0, without its SrcA MOP).
inline void unpack_srcb_tile(std::uint32_t address) {
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    volatile std::uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    cfg[unp_cfg_context == 0 ? THCON_SEC1_REG3_Base_address_ADDR32 : THCON_SEC1_REG3_Base_cntx1_address_ADDR32] =
        address;
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    TTI_UNPACR(SrcB, 0, 0, 0, 0, 1 /*OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif

#ifdef TRISC_MATH
// First half of copy_tile's unpack-to-DEST math step: drain the math pipeline (the decoder is done with the other set),
// then send the unpacker the DEST tile to write.
inline void page_post(std::uint32_t slot) {
    math::math_unpack_to_dest_math_ready();
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(slot);
}

// Second half: wait for the unpacker, then clear the page's DEST zero flags (the Blackhole workaround copy_tile issues); the math offset selects the bank, the index is the tile within it.
inline void page_wait(std::uint32_t slot, std::uint32_t num_faces) {
    math::math_unpack_to_dest_tile_ready();
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(slot);
    for (std::uint32_t i = 0; i < num_faces; i++) {
        TT_ZEROACC(
            p_zeroacc::CLR_16, 1, 1 /*clear zero flags*/, ADDR_MOD_3, math::get_dest_index_in_faces(slot & 3, i));
    }
}

// The 64 DEST rows from `rows` rows into tile `src` -> SrcA, four at a time.
inline void dest_to_srca(std::uint32_t src, std::uint32_t rows = 0) {
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU | p_stall::MATH | p_stall::SRCA_VLD);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, (src << 6) + rows + ckernel::get_dest_buffer_base());
    math::reset_counters(p_setrwc::SET_ABD_F);
#pragma GCC unroll 16
    for (std::uint32_t r = 0; r < 64; r += 4) {
        TTI_MOVD2A(0, r, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, r);
    }
}

// The matmul MOP's MVMULs for activation row blocks of ROWS rows (8: one 8-row MVMUL per face pair, the LLK's
// partial-face in0; 16: in0 16x32; 32: the whole tile), into the replay buffer as the MOP expects them
// (llk_math_matmul.h matmul_configure_mop, one tile, SrcA reused).
template <std::uint32_t ROWS>
inline void record_matmul() {
    constexpr bool high_fidelity = is_high_fidelity(MATH_FIDELITY);
    constexpr auto end_clr = high_fidelity ? p_setrwc::CLR_NONE : p_setrwc::CLR_A;
    constexpr std::uint32_t len = ROWS <= 8 ? 4 : ROWS <= 16 ? 8 : 16;
    load_replay_buf(ckernel::math::replay_buf_offset, len, [] {
        if constexpr (ROWS <= 8) {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);  // B0A0
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);  // B0A1
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);  // B1A2
        } else if constexpr (ROWS <= 16) {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B0A0
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);  // B0A0
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B0A1
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);  // B0A1
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B1A2
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);  // B1A2
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B1A3
        } else {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B0A0
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);  // B0A0
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B0A1
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);  // B0A1
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B2A0
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);  // B2A0
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B2A1
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);  // B2A1
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B1A2
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);  // B1A2
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B1A3
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);  // B1A3
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B3A2
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);  // B3A2
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B3A3
        }
        TTI_MVMUL(end_clr, 0, ADDR_MOD_5, 0);  // the last face pair; next phase
    });
}

// The matmul state (address modes, MOP) for ROWS-row activation blocks.
template <std::uint32_t ROWS>
inline void matmul_init_rows() {
    if constexpr (ROWS <= 8) {
        llk_math_matmul_init_impl<MATH_FIDELITY>(8, TILE_C_DIM, TILE_R_DIM, TILE_C_DIM, true, 0, 1, 1);
    } else if constexpr (ROWS <= 16) {
        llk_math_matmul_init_impl<MATH_FIDELITY>(16, TILE_C_DIM, TILE_R_DIM, TILE_C_DIM, false, 0, 1, 1);
    } else {
        llk_math_matmul_init_impl<MATH_FIDELITY>(TILE_R_DIM, TILE_C_DIM, TILE_R_DIM, TILE_C_DIM, false, 0, 1, 1);
    }
}

inline void srca_matmul(std::uint32_t acc) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(acc);
    ckernel_template::run();
    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
}
#endif

}  // namespace gguf_dest
