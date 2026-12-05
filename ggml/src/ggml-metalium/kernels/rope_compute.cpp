// SPDX-License-Identifier: MIT

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/trigonometry.h"

#include "api/debug/kernel_profiler.hpp"
#ifdef NORM
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/sfpu_binary_bcast.h"
#endif
#ifdef HEADS_NORM
#include "api/compute/eltwise_binary.h"
#endif

// The position rows in L1, read by the math thread (Wormhole's compute toolchain has no tt_l1_ptr there).
#ifdef ARCH_BLACKHOLE
using position_ptr = volatile tt_l1_ptr int32_t*;
#else
using position_ptr = volatile int32_t*;
#endif

#ifdef TRISC_MATH
using namespace sfpi;

#ifndef ARCH_BLACKHOLE
sfpi_inline vFloat sfpu_sinpi(vFloat x) {
    vFloat xx = x * x;

    return x *
           ((((0x1.406628p-4f * xx - 0x9.93f86p-4f) * xx + 0x2.8cd64p+0f) * xx - 0x5.2aef6p+0f) * xx + 0x3.243f6cp+0f);
}
#endif

// sin(pi * x): x reduced by its nearest whole number, the sign flipped for an odd one.
inline vFloat vector_sin_phase(vFloat x)
{
    // Round to nearest (ties away on Wormhole and Blackhole) into sign-magnitude 16 bits: the low bit is the parity.
    vSMag16 whole = convert<vSMag16>(x, RoundMode::Nearest);
    vFloat v = x - convert<vFloat>(whole, RoundMode::Nearest);
#ifdef ARCH_BLACKHOLE
    v *= 3.141592653589793f;
    v = ckernel::sfpu::_sfpu_sine_maclaurin_series_<false>(v);
#else
    v = sfpu_sinpi(v);
#endif
    v_if(as<vInt>(whole) & 1) { v = -v; }
    v_endif;
    return v;
}

// A position as the three whole numbers c, b, a of c + 2^11 b + 2^22 a (b, c in [0, 2047]), each exact in fp32, of
// the position rounded to the nearest float, ties to even (must match rope-lowering.hpp
// ggml_metalium_rope_position_split).
struct position_terms {
    float c;
    float b;
    float a;
};

inline position_terms split_position(int32_t position)
{
    const uint32_t magnitude = position < 0 ? 0u - static_cast<uint32_t>(position) : static_cast<uint32_t>(position);
    uint32_t rounded = magnitude;
    if (magnitude >= (1u << 24)) {
        const uint32_t drop = 8u - static_cast<uint32_t>(__builtin_clz(magnitude));   // the bits past the float's 24
        const uint32_t rest = magnitude & ((1u << drop) - 1u);
        const uint32_t half = 1u << (drop - 1u);
        rounded = magnitude - rest;
        if (rest > half || (rest == half && ((rounded >> drop) & 1u) != 0u)) {
            rounded += 1u << drop;
        }
    }
    const int64_t q = position < 0 ? -static_cast<int64_t>(rounded) : static_cast<int64_t>(rounded);
    return {static_cast<float>(static_cast<int32_t>(q & 2047)),
            static_cast<float>(static_cast<int32_t>((q >> 11) & 2047)),
            static_cast<float>(static_cast<int32_t>(q >> 22))};
}

// Rotates the tile in DST slot 0 against its partner: DST slot 1 (PARTNER_TILE, the columns half the window away)
// or the other lane parity of slot 0 (adjacent columns). Slot 3 holds the coefficient tile: rows 4 s .. 4 s + 2 are,
// per column, the factors that turn position section s's terms c, b, a into the column's phase in units of pi, zero
// on pass-through columns (rope-lowering.hpp). Entries 64..83 of slot 2 are scratch.
//
// A DST entry face * 8 + rows * 2 + parity holds four rows of the eight columns of one parity of a 16 x 16 face
// (32 lanes); subvec_transp of four copies of an entry puts its row k, broadcast over the group's rows, in the
// k-th output, so the row group of section s becomes one vector per term.
inline void rope_tile(const position_terms* terms)
{
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
#ifndef ARCH_BLACKHOLE
    // Wormhole's SFPLOAD / SFPSTORE carry a two-bit address modifier: sfpi's dst_reg[] issues mode 3 and the base bit
    // selects ADDR_MOD_7, the zero-advance modifier the SFPU init programs. Blackhole's carry three bits and sfpi
    // issues ADDR_MOD_7 directly (SFPLOAD_ADDR_MODE_NOINC = 7), so there is no base to set and the LLK has none.
    math::set_addr_mod_base();
#endif
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);

    // Per lane group (face column, parity): the phase, its sin and cos, and the squared first terms, whose zero marks
    // a pass-through column.
    for (int g = 0; g < 4; g++) {
        vFloat phase;
        vFloat weight;
        // No vector is live across a subvec_transp: SFPTRANSP also transposes LREG4-7, not only its four operands.
        // Between sections the running phase and weight wait in DST entries 76 + g and 80 + g of slot 2.
#pragma GCC unroll 4
        for (int s = 0; s < POS_SECTIONS; s++) {
            vFloat d0 = dst_reg[96 + (g / 2) * 8 + s * 2 + (g % 2)];
            vFloat d1 = d0;
            vFloat d2 = d0;
            vFloat d3 = d0;
            subvec_transp(d0, d1, d2, d3);
            if (s == 0) {
                phase = terms[0].c * d0;
                weight = d0 * d0;
            } else {
                phase = terms[s].c * d0 + dst_reg[76 + g];
                weight = d0 * d0 + dst_reg[80 + g];
            }
            phase = terms[s].b * d1 + phase;
            phase = terms[s].a * d2 + phase;
            if (s + 1 < POS_SECTIONS) {
                dst_reg[76 + g] = phase;
                dst_reg[80 + g] = weight;
            }
        }
        vFloat sin_value = vector_sin_phase(phase);
        vFloat cos_value = vector_sin_phase(0.5f - phase);
#ifdef MSCALE
        sin_value = MSCALE * sin_value;
        cos_value = MSCALE * cos_value;
#endif
        dst_reg[64 + g] = sin_value;
        dst_reg[68 + g] = cos_value;
        dst_reg[72 + g] = weight;
    }

    // Both parities of an entry pair are read before either is written: the adjacent pairing's partner is the
    // other parity. One parity at a time keeps at most six vectors live.
    for (int face = 0; face < 4; face++) {
        const int g = (face % 2) * 2;
        for (int i = 0; i < 4; i++) {
            const int e = face * 8 + i * 2;
            vFloat x0 = dst_reg[e];
            vFloat x1 = dst_reg[e + 1];
            {
#ifdef PARTNER_TILE
                vFloat y0 = dst_reg[32 + e];
#else
                vFloat y0 = x1;
#endif
                vFloat c = dst_reg[68 + g];
                vFloat s = dst_reg[64 + g];
                vFloat out0 = x0 * c + y0 * s;
                vFloat w = dst_reg[72 + g];
                v_if(w == 0.0f) { out0 = x0; }
                v_endif;
                dst_reg[e] = out0;
            }
            {
#ifdef PARTNER_TILE
                vFloat y1 = dst_reg[32 + e + 1];
#else
                vFloat y1 = x0;
#endif
                vFloat c = dst_reg[68 + g + 1];
                vFloat s = dst_reg[64 + g + 1];
                vFloat out1 = x1 * c + y1 * s;
                vFloat w = dst_reg[72 + g + 1];
                v_if(w == 0.0f) { out1 = x1; }
                v_endif;
                dst_reg[e + 1] = out1;
            }
        }
    }

    math::clear_dst_reg_addr();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
#ifndef ARCH_BLACKHOLE
    TTI_SETC16(2, 0);
#endif
}

// The phase of every lane group of one token (as rope_tile), then that token's cos and sin per column of the window tile
// into row 0 of DST slots 0 and 1: 1 and 0 on pass-through columns, so the rows they become rotate those columns into
// themselves. The rest of both tiles is not written (the writer keeps row 0 alone).
inline void rope_table_row(const position_terms* terms)
{
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
#ifndef ARCH_BLACKHOLE
    math::set_addr_mod_base();
#endif
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    for (int g = 0; g < 4; g++) {
        vFloat phase;
        vFloat weight;
#pragma GCC unroll 4
        for (int s = 0; s < POS_SECTIONS; s++) {
            vFloat d0 = dst_reg[96 + (g / 2) * 8 + s * 2 + (g % 2)];
            vFloat d1 = d0;
            vFloat d2 = d0;
            vFloat d3 = d0;
            subvec_transp(d0, d1, d2, d3);
            if (s == 0) {
                phase = terms[0].c * d0;
                weight = d0 * d0;
            } else {
                phase = terms[s].c * d0 + dst_reg[76 + g];
                weight = d0 * d0 + dst_reg[80 + g];
            }
            phase = terms[s].b * d1 + phase;
            phase = terms[s].a * d2 + phase;
            if (s + 1 < POS_SECTIONS) {
                dst_reg[76 + g] = phase;
                dst_reg[80 + g] = weight;
            }
        }
        vFloat sin_value = vector_sin_phase(phase);
        vFloat cos_value = vector_sin_phase(0.5f - phase);
#ifdef MSCALE
        sin_value = MSCALE * sin_value;
        cos_value = MSCALE * cos_value;
#endif
        v_if(weight == 0.0f) {
            cos_value = 1.0f;
            sin_value = 0.0f;
        }
        v_endif;
#ifdef TABLE_REPLICATE
        // every row group of faces g / 2 and g / 2 + 2 (one token: the phase is the same in every row)
        for (int face = g / 2; face < 4; face += 2) {
            for (int rows = 0; rows < 4; rows++) {
                dst_reg[face * 8 + rows * 2 + (g % 2)] = cos_value;
                dst_reg[32 + face * 8 + rows * 2 + (g % 2)] = sin_value;
            }
        }
#else
        // row group 0 of face g / 2 (columns 16 (g / 2) ..), lane parity g % 2
        dst_reg[(g / 2) * 8 + (g % 2)] = cos_value;
        dst_reg[32 + (g / 2) * 8 + (g % 2)] = sin_value;
#endif
    }
    math::clear_dst_reg_addr();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
#ifndef ARCH_BLACKHOLE
    TTI_SETC16(2, 0);
#endif
}

// Rotates the head-major tile in DST slot 0 (rows = tokens) with its cos and sin tiles in slots 2 and 3 (the same rows and
// columns): x cos + y sin per element, y the partner tile in slot 1 or the other lane parity of slot 0.
inline void rope_rows()
{
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
#ifndef ARCH_BLACKHOLE
    math::set_addr_mod_base();
#endif
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
#pragma GCC unroll 16
    for (int e = 0; e < 32; e += 2) {
        vFloat x0 = dst_reg[e];
        vFloat x1 = dst_reg[e + 1];
#ifdef PARTNER_TILE
        vFloat y0 = dst_reg[32 + e];
        vFloat y1 = dst_reg[32 + e + 1];
#else
        vFloat y0 = x1;
        vFloat y1 = x0;
#endif
        dst_reg[e] = x0 * dst_reg[64 + e] + y0 * dst_reg[96 + e];
        dst_reg[e + 1] = x1 * dst_reg[64 + e + 1] + y1 * dst_reg[96 + e + 1];
    }
    math::clear_dst_reg_addr();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
#ifndef ARCH_BLACKHOLE
    TTI_SETC16(2, 0);
#endif
}
#endif

#if defined(ROWS_NORM)
// rope_rows_norm (must match rope.cpp and rope_reader's ROWS_NORM): one token's heads as the rows of every head tile (cb_raw,
// all NORM_TILES tiles), 1 / rms per row once, then this core's tiles c in [tile_begin, tile_end): 1 / rms x (x cos w + x' sin w'),
// x' the partner tile (PARTNER_MAP >> 4 c) & 15. The tables hold the token's cos / sin in every row and the weight tiles w in
// row 0, so cos x w and sin x w' are one row-broadcast product each, in FP32 on the SFPU.
void kernel_main() {
    const uint32_t tile_begin = get_arg_val<uint32_t>(0);
    const uint32_t tile_end = get_arg_val<uint32_t>(1);
    const uint32_t n = tile_end - tile_begin;

    constexpr uint32_t cb_cos = tt::CBIndex::c_7;
    constexpr uint32_t cb_sin = tt::CBIndex::c_8;
    constexpr uint32_t cb_raw = tt::CBIndex::c_9;
    constexpr uint32_t cb_rstd = tt::CBIndex::c_10;
    constexpr uint32_t cb_weight = tt::CBIndex::c_11;
    constexpr uint32_t cb_cos_w = tt::CBIndex::c_13;
    constexpr uint32_t cb_sin_w = tt::CBIndex::c_14;
    constexpr uint32_t cb_out0 = tt::CBIndex::c_16;

    compute_kernel_hw_startup(cb_cos, cb_cos_w);
    MATH((llk_math_sfpu_init_once()));

    cb_wait_front(cb_weight, NORM_TILES);
    cb_wait_front(cb_cos, n);
    cb_wait_front(cb_sin, n);
    pack_reconfig_data_format(cb_cos_w);
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t c = tile_begin + i;
        const uint32_t pc = (PARTNER_MAP >> (4 * c)) & 15u;
        tile_regs_acquire();
        reconfig_data_format_srca(cb_cos);
        copy_init(cb_cos);
        copy_tile(cb_cos, i, 0);
        copy_init(cb_sin);
        copy_tile(cb_sin, i, 2);
        reconfig_data_format_srca(cb_weight);
        copy_init(cb_weight);
        copy_tile(cb_weight, c, 1);
        copy_tile(cb_weight, pc, 3);
        sfpu_mul_bcast_row_init();
        sfpu_mul_bcast_row(0, 1);
        sfpu_mul_bcast_row(2, 3);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_cos_w, 1);
        cb_reserve_back(cb_sin_w, 1);
        pack_tile(0, cb_cos_w);
        pack_tile(2, cb_sin_w);
        tile_regs_release();
        cb_push_back(cb_cos_w, 1);
        cb_push_back(cb_sin_w, 1);
    }
    cb_pop_front(cb_cos, n);
    cb_pop_front(cb_sin, n);
    cb_pop_front(cb_weight, NORM_TILES);

    // the rows' sum of squares over the head, x 1 / D, + eps, 1 / sqrt
    cb_wait_front(cb_raw, NORM_TILES);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_raw);
    for (uint32_t t = 0; t < NORM_TILES; t++) {
        const uint32_t d = t == 0 ? 0 : 1;
        copy_init(cb_raw);
        copy_tile(cb_raw, t, d);
        square_tile_init();
        square_tile(d);
        if (d != 0) {
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, NORM_INV_D_BITS);
    add_unary_tile(0, NORM_EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_rstd);
    cb_reserve_back(cb_rstd, 1);
    pack_tile(0, cb_rstd);
    tile_regs_release();
    cb_push_back(cb_rstd, 1);

    cb_wait_front(cb_rstd, 1);
    cb_wait_front(cb_cos_w, n);
    cb_wait_front(cb_sin_w, n);
    pack_reconfig_data_format(cb_out0);
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t c = tile_begin + i;
        const uint32_t pc = (PARTNER_MAP >> (4 * c)) & 15u;
        tile_regs_acquire();
        reconfig_data_format_srca(cb_raw);
        copy_init(cb_raw);
        copy_tile(cb_raw, c, 0);
        copy_tile(cb_raw, pc, 1);
        reconfig_data_format_srca(cb_cos_w);
        copy_init(cb_cos_w);
        copy_tile(cb_cos_w, i, 2);
        copy_init(cb_sin_w);
        copy_tile(cb_sin_w, i, 3);
        // rope_rows' raw sfpi wants the SFPU state the kernel starts with
        MATH((llk_math_sfpu_init_once()));
        MATH(rope_rows());
        reconfig_data_format_srca(cb_rstd);
        copy_init(cb_rstd);
        copy_tile(cb_rstd, 0, 1);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 1);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out0, 1);
        pack_tile(0, cb_out0, 0);
        tile_regs_release();
        cb_push_back(cb_out0, 1);
    }
    cb_pop_front(cb_cos_w, n);
    cb_pop_front(cb_sin_w, n);
    cb_pop_front(cb_rstd, 1);
    cb_pop_front(cb_raw, NORM_TILES);
}
#elif defined(HEAD_TABLES) && defined(HEADS_NORM)
// Head-major tiles [1, H, T, D] of a flat source, each head row RMS-normalized and times the weight, then rotated with the
// window's cos / sin tables (rope_heads_norm). The work runs token tile, head, then tile. rope_reader pushes a row block's
// tiles once (cb_raw) at its first tile on the core, and a token tile's tables once for all of its heads. The weight rides
// the tables: per token tile, cos x w (the tile's columns) and sin x w (the partner's columns), so a tile's result is
// 1 / rms x (x cos w + x' sin w'), x' the partner tile (PARTNER_MAP >> 4 t) & 15 of the same block.
void kernel_main() {
    const uint32_t n_heads = get_arg_val<uint32_t>(1);
    const uint32_t active_tiles = get_arg_val<uint32_t>(2);
    const uint32_t active_begin = get_arg_val<uint32_t>(3);
    const uint32_t active_end = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_cos = tt::CBIndex::c_7;
    constexpr uint32_t cb_sin = tt::CBIndex::c_8;
    constexpr uint32_t cb_raw = tt::CBIndex::c_9;
    constexpr uint32_t cb_rstd = tt::CBIndex::c_10;
    constexpr uint32_t cb_weight = tt::CBIndex::c_11;
    constexpr uint32_t cb_cos_w = tt::CBIndex::c_13;
    constexpr uint32_t cb_sin_w = tt::CBIndex::c_14;
    constexpr uint32_t cb_out0 = tt::CBIndex::c_16;

    compute_kernel_hw_startup(cb_raw, cb_out0);
    copy_init(cb_raw);
    MATH((llk_math_sfpu_init_once()));
    pack_reconfig_data_format(cb_out0);
    if (active_begin < active_end) {
        cb_wait_front(cb_weight, NORM_TILES);
    }
    // a table tile times a weight tile into `out`, on the FPU (HiFi4; the tables and the weight unpack to the source
    // registers, not to DST)
    auto weighted = [&](uint32_t table_cb, uint32_t t, uint32_t w, uint32_t out) {
        tile_regs_acquire();
        mul_tiles(table_cb, cb_weight, t, w, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(out, 1);
        pack_tile(0, out);
        tile_regs_release();
        cb_push_back(out, 1);
    };
    uint32_t table_token_tile = 0xFFFFFFFFu;
    for (uint32_t active_id = active_begin; active_id < active_end; active_id++) {
        const uint32_t token_tile = active_id / active_tiles / n_heads;
        const uint32_t c = active_id % active_tiles;
        const uint32_t pc = (PARTNER_MAP >> (4 * c)) & 15u;
        if (token_tile != table_token_tile) {
            if (table_token_tile != 0xFFFFFFFFu) {
                cb_pop_front(cb_cos_w, active_tiles);
                cb_pop_front(cb_sin_w, active_tiles);
            }
            cb_wait_front(cb_cos, active_tiles);
            cb_wait_front(cb_sin, active_tiles);
            pack_reconfig_data_format(cb_cos_w);
            reconfig_data_format(cb_cos, cb_weight);
            mul_init(cb_cos, cb_weight, false);
            for (uint32_t t = 0; t < active_tiles; t++) {
                weighted(cb_cos, t, t, cb_cos_w);
            }
            reconfig_data_format(cb_sin, cb_weight);
            mul_init(cb_sin, cb_weight, false);
            for (uint32_t t = 0; t < active_tiles; t++) {
                weighted(cb_sin, t, (PARTNER_MAP >> (4 * t)) & 15u, cb_sin_w);
            }
            pack_reconfig_data_format(cb_out0);
            cb_pop_front(cb_cos, active_tiles);
            cb_pop_front(cb_sin, active_tiles);
            cb_wait_front(cb_cos_w, active_tiles);
            cb_wait_front(cb_sin_w, active_tiles);
            table_token_tile = token_tile;
        }
        if (c == 0 || active_id == active_begin) {
            // the block's sum of squares per row, x 1 / D, + eps, 1 / sqrt
            cb_wait_front(cb_raw, NORM_TILES);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_raw);
            for (uint32_t t = 0; t < NORM_TILES; t++) {
                const uint32_t d = t == 0 ? 0 : 1;
                copy_init(cb_raw);
                copy_tile(cb_raw, t, d);
                square_tile_init();
                square_tile(d);
                if (d != 0) {
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
            }
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, NORM_INV_D_BITS);
            add_unary_tile(0, NORM_EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_rstd);
            cb_reserve_back(cb_rstd, 1);
            pack_tile(0, cb_rstd);
            tile_regs_release();
            cb_push_back(cb_rstd, 1);
            pack_reconfig_data_format(cb_out0);
            cb_wait_front(cb_rstd, 1);
        }
        tile_regs_acquire();
        reconfig_data_format_srca(cb_raw);
        copy_init(cb_raw);
        copy_tile(cb_raw, c, 0);
        copy_tile(cb_raw, pc, 1);
        reconfig_data_format_srca(cb_cos_w);
        copy_init(cb_cos_w);
        copy_tile(cb_cos_w, c, 2);
        copy_init(cb_sin_w);
        copy_tile(cb_sin_w, c, 3);
        // rope_rows' raw sfpi wants the SFPU state the kernel starts with
        MATH((llk_math_sfpu_init_once()));
        MATH(rope_rows());
        reconfig_data_format_srca(cb_rstd);
        copy_init(cb_rstd);
        copy_tile(cb_rstd, 0, 1);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 1);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out0, 1);
        pack_tile(0, cb_out0, 0);
        tile_regs_release();
        cb_push_back(cb_out0, 1);
        if (c + 1 == active_tiles || active_id + 1 == active_end) {
            cb_pop_front(cb_raw, NORM_TILES);
            cb_pop_front(cb_rstd, 1);
        }
    }
    if (table_token_tile != 0xFFFFFFFFu) {
        cb_pop_front(cb_cos_w, active_tiles);
        cb_pop_front(cb_sin_w, active_tiles);
    }
    if (active_begin < active_end) {
        cb_pop_front(cb_weight, NORM_TILES);
    }
}
#elif defined(HEAD_TABLES)
// Head-major tiles [1, H, T, D] rotated with the window's cos / sin tables (ROPE_TABLES's output): no positions, no phase.
void kernel_main() {
    uint32_t active_begin = get_arg_val<uint32_t>(3);
    uint32_t active_end = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_partner = tt::CBIndex::c_6;
    constexpr uint32_t cb_cos = tt::CBIndex::c_7;
    constexpr uint32_t cb_sin = tt::CBIndex::c_8;
    constexpr uint32_t cb_out0 = tt::CBIndex::c_16;

    compute_kernel_hw_startup(cb_in0, cb_out0);
    copy_init(cb_in0);
    MATH((llk_math_sfpu_init_once()));
    pack_reconfig_data_format(cb_out0);
#ifdef HEAD_TABLES_RESIDENT
    // the token tile's cos and sin tiles stay at the front for all of its heads (rope_reader's work order)
    const uint32_t active_tiles = get_arg_val<uint32_t>(2);
    const uint32_t n_heads = get_arg_val<uint32_t>(1);
    uint32_t table_token_tile = 0xFFFFFFFFu;
#endif
    for (uint32_t active_id = active_begin; active_id < active_end; active_id++) {
        cb_wait_front(cb_in0, 1);
#ifdef HEAD_TABLES_RESIDENT
        const uint32_t token_tile = active_id / active_tiles / n_heads;
        const uint32_t table_tile = active_id % active_tiles;
        if (token_tile != table_token_tile) {
            if (table_token_tile != 0xFFFFFFFFu) {
                cb_pop_front(cb_cos, active_tiles);
                cb_pop_front(cb_sin, active_tiles);
            }
            cb_wait_front(cb_cos, active_tiles);
            cb_wait_front(cb_sin, active_tiles);
            table_token_tile = token_tile;
        }
#else
        constexpr uint32_t table_tile = 0;
        cb_wait_front(cb_cos, 1);
        cb_wait_front(cb_sin, 1);
#endif
#ifdef PARTNER_TILE
        cb_wait_front(cb_partner, 1);
#endif
        tile_regs_acquire();
        // The tables are FLOAT32 and unpack straight to the fp32 DST; the data tiles keep their own format.
        reconfig_data_format_srca(cb_in0, cb_cos);
        copy_init(cb_cos);
        copy_tile(cb_cos, table_tile, 2);
        reconfig_data_format_srca(cb_cos, cb_sin);
        copy_init(cb_sin);
        copy_tile(cb_sin, table_tile, 3);
        reconfig_data_format_srca(cb_sin, cb_in0);
        copy_init(cb_in0);
        copy_tile(cb_in0, 0, 0);
#ifdef PARTNER_TILE
        copy_init(cb_partner);
        copy_tile(cb_partner, 0, 1);
#endif
        MATH(rope_rows());
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out0, 1);
        pack_tile(0, cb_out0, 0);
        tile_regs_release();
        cb_push_back(cb_out0, 1);
        cb_pop_front(cb_in0, 1);
#ifndef HEAD_TABLES_RESIDENT
        cb_pop_front(cb_cos, 1);
        cb_pop_front(cb_sin, 1);
#endif
#ifdef PARTNER_TILE
        cb_pop_front(cb_partner, 1);
#endif
    }
#ifdef HEAD_TABLES_RESIDENT
    if (table_token_tile != 0xFFFFFFFFu) {
        cb_pop_front(cb_cos, active_tiles);
        cb_pop_front(cb_sin, active_tiles);
    }
#endif
}
#else
void kernel_main() {
    uint32_t n_tiles_height = get_arg_val<uint32_t>(0);
    uint32_t n_tokens = get_arg_val<uint32_t>(1);
    uint32_t active_tiles = get_arg_val<uint32_t>(2);
    uint32_t active_begin = get_arg_val<uint32_t>(3);
    uint32_t active_end = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_positions = tt::CBIndex::c_1;
    constexpr uint32_t cb_table = tt::CBIndex::c_2;
    constexpr uint32_t cb_partner = tt::CBIndex::c_6;
    constexpr uint32_t cb_out0 = tt::CBIndex::c_16;
#ifdef NORM
    // rope_reader's norm inputs: the row block's raw tiles, the weight in every row (resident) and under the partner's
    // columns; cb_rstd holds 1 / rms of each row in column 0
    constexpr uint32_t cb_raw = tt::CBIndex::c_9;
    constexpr uint32_t cb_rstd = tt::CBIndex::c_10;
    constexpr uint32_t cb_weight = tt::CBIndex::c_11;
    constexpr uint32_t cb_weight_partner = tt::CBIndex::c_12;
#endif

#ifdef TABLE_ONLY
    compute_kernel_hw_startup(cb_table, cb_out0);
    copy_init(cb_table);
#else
    compute_kernel_hw_startup(cb_in0, cb_out0);
    copy_init(cb_in0);
#endif
    // rope_tile is raw sfpi and the hw startup and copy inits write no SFPU state, which the previous program on the
    // core may have left changed (a ttnn::sort or ttnn::topk program leaves index tracking on): reset the control
    // register and ADDR_MOD_7, as every SFPU op's init does, at every launch.
    MATH((llk_math_sfpu_init_once()));

    cb_wait_front(cb_positions, 1);
    position_ptr positions = reinterpret_cast<position_ptr>(get_tile_address(cb_positions, 0));
#ifdef TRISC_MATH
    position_terms terms[POS_SECTIONS];
    uint32_t split_token = n_tokens;
#endif

    pack_reconfig_data_format(cb_out0);
#ifdef TABLE_RESIDENT
    if (active_begin < active_end) {
        cb_wait_front(cb_table, active_tiles);
    }
#endif
#ifdef NORM
    if (active_begin < active_end) {
        cb_wait_front(cb_weight, NORM_TILES);
    }
#endif
    for (uint32_t active_id = active_begin; active_id < active_end; active_id++) {
#ifndef ARCH_BLACKHOLE
        DeviceZoneScopedN("RoPE");
#endif
        const uint32_t token = active_id / active_tiles / n_tiles_height;
#ifdef NORM
        // the row block's sum of squares per row, x 1 / D, + eps, 1 / sqrt
        cb_wait_front(cb_raw, NORM_TILES);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_in0, cb_raw);
        copy_init(cb_raw);
        for (uint32_t t = 0; t < NORM_TILES; t++) {
            const uint32_t d = t == 0 ? 0 : 1;
            copy_init(cb_raw);
            copy_tile(cb_raw, t, d);
            square_tile_init();
            square_tile(d);
            if (d != 0) {
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, NORM_INV_D_BITS);
        add_unary_tile(0, NORM_EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_rstd);
        cb_reserve_back(cb_rstd, 1);
        pack_tile(0, cb_rstd);
        tile_regs_release();
        cb_push_back(cb_rstd, 1);
        pack_reconfig_data_format(cb_out0);
        cb_pop_front(cb_raw, NORM_TILES);
        reconfig_data_format_srca(cb_raw, cb_in0);
        copy_init(cb_in0);
#endif
#ifndef TABLE_ONLY
        cb_wait_front(cb_in0, 1);
#endif
#ifdef TABLE_RESIDENT
        const uint32_t table_tile = active_id % active_tiles;
#else
        constexpr uint32_t table_tile = 0;
        cb_wait_front(cb_table, 1);
#endif
#ifdef PARTNER_TILE
        cb_wait_front(cb_partner, 1);
#endif
        tile_regs_acquire();

        // The coefficient tile is FLOAT32 and unpacks straight to the fp32 DST (UnpackToDestFp32 on its CB); the
        // data tiles keep their own format.
#ifdef TABLE_ONLY
        copy_init(cb_table);
        copy_tile(cb_table, table_tile, 3);
#else
        reconfig_data_format_srca(cb_in0, cb_table);
        copy_init(cb_table);
        copy_tile(cb_table, table_tile, 3);
        reconfig_data_format_srca(cb_table, cb_in0);
        copy_init(cb_in0);
        copy_tile(cb_in0, 0, 0);
#endif
#ifdef PARTNER_TILE
        copy_init(cb_partner);
        copy_tile(cb_partner, 0, 1);
#endif
#ifdef TRISC_MATH
        // After the copies into DST: they wait on the unpacker, which waited for the positions.
        if (token != split_token) {
            split_token = token;
            for (uint32_t s = 0; s < POS_SECTIONS; s++) {
                terms[s] = split_position(positions[s * n_tokens + token]);
            }
        }
#endif
#ifdef TABLE_ONLY
        MATH(rope_table_row(terms));
        tile_regs_commit();
        tile_regs_wait();
        // the token's cos row, then its sin row (rope_writer keeps row 0 of each)
        cb_reserve_back(cb_out0, 2);
        pack_tile(0, cb_out0, 0);
        pack_tile(1, cb_out0, 1);
        tile_regs_release();
        cb_push_back(cb_out0, 2);
#else
#ifdef NORM
        // the tile (and its partner) times 1 / rms of its row, times the weight under its columns
        cb_wait_front(cb_rstd, 1);
        reconfig_data_format_srca(cb_in0, cb_rstd);
        copy_init(cb_rstd);
        copy_tile(cb_rstd, 0, 2);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 2);
#ifdef PARTNER_TILE
        sfpu_mul_bcast_col(1, 2);
#endif
        reconfig_data_format_srca(cb_rstd, cb_weight);
        copy_init(cb_weight);
        copy_tile(cb_weight, active_id % active_tiles, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
#ifdef PARTNER_TILE
        cb_wait_front(cb_weight_partner, 1);
        copy_init(cb_weight_partner);
        copy_tile(cb_weight_partner, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        cb_pop_front(cb_weight_partner, 1);
#endif
        reconfig_data_format_srca(cb_weight, cb_in0);
        copy_init(cb_in0);
        cb_pop_front(cb_rstd, 1);
        // rope_tile's raw sfpi wants the SFPU state the kernel starts with
        MATH((llk_math_sfpu_init_once()));
#endif
        MATH(rope_tile(terms));
        tile_regs_commit();
        tile_regs_wait();

        cb_reserve_back(cb_out0, 1);
        pack_tile(0, cb_out0, 0);
        tile_regs_release();
        cb_push_back(cb_out0, 1);
        cb_pop_front(cb_in0, 1);
#endif
#ifndef TABLE_RESIDENT
        cb_pop_front(cb_table, 1);
#endif
#ifdef PARTNER_TILE
        cb_pop_front(cb_partner, 1);
#endif
    }

#ifdef TABLE_RESIDENT
    if (active_begin < active_end) {
        cb_pop_front(cb_table, active_tiles);
    }
#endif
#ifdef NORM
    if (active_begin < active_end) {
        cb_pop_front(cb_weight, NORM_TILES);
    }
#endif
    cb_pop_front(cb_positions, 1);
}
#endif
