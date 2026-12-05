// SPDX-License-Identifier: MIT

// SFPU decode of GGUF weight formats into one Float32 [K][N] tile with the block scales applied.
//
// DEST: the output tile at dst_index and the tile's page one tile later (unpacked as UInt32; layouts in
// gguf_formats.h): the code words in rows 0 .. R - 1 and the group's scale fields from row R = scale_row<FMT>() on, so
// one copy per tile brings both. The tile after that is scratch for the per-lane scales S and offsets M. Output o of
// SFPU lane (r, c) is element k = 16h + 4((o / 2) % 4) + r, n = 16a + 2c + b of the tile, with h = o / 16,
// a = (o / 8) % 2, b = o % 2.
//
// Phase 1 (params) reads the scale page, whose row R holds native scale fields regrouped so that word w = 2c + p
// carries the fields of columns 16p + 2c and 16p + 2c + 1. A 4-row block is loaded four times and transposed (transp4),
// which leaves each row replicated over the four SFPU row groups. Phase 1 writes per-lane fp32 vectors S[a][b][h] and
// M[a][b][h] to the scale tile's upper rows. Phase 2 (body) extracts each output's code and writes q * S + M (linear
// formats) or v(q) * S (value-table formats). Results equal gguf-py's dequantization: every product of a code and a
// scale is exact in fp32, and q * S + M rounds once like gguf-py's d * q - m.

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include "ckernel.h"
#include "sfpi.h"

namespace ckernel::sfpu
{
namespace gguf_fmt
{

enum : int
{
    Q8_0   = 1,
    Q4_0   = 2,
    IQ4_NL = 3,
    MXFP4  = 4,
    NVFP4  = 5,
    Q6_K   = 6,
    Q4_K   = 7,
    Q5_K   = 8,
    Q3_K   = 9,
    Q2_K   = 10,
    IQ4_XS = 11,
    TQ2_0  = 12,
    Q2_0    = 13,
    Q1_0    = 14,
    IQ2_XXS = 15,
    IQ1_S   = 16,
    IQ2_S   = 17,
    IQ3_S   = 18,
    IQ3_XXS = 19,
    IQ2_XS  = 20,
    IQ1_M   = 21,
    Q4_1    = 22,
    Q5_0    = 23,
    Q5_1    = 24,
    TQ1_0   = 25,
};

// SFPTRANSP transposes LRegs 4..7 as a second 4x4 block. Newer SFPI has only the eight-register form (the second block
// is scratch here), older SFPI only the four-register one.
template <typename V, typename = void>
struct has_transp8 : std::false_type
{
};

template <typename V>
struct has_transp8<
    V,
    std::void_t<decltype(sfpi::subvec_transp(
        std::declval<V&>(), std::declval<V&>(), std::declval<V&>(), std::declval<V&>(), std::declval<V&>(),
        std::declval<V&>(), std::declval<V&>(), std::declval<V&>()))>> : std::true_type
{
};

template <typename V>
sfpi_inline void transp4(V& a, V& b, V& c, V& d)
{
    if constexpr (has_transp8<V>::value)
    {
        V e = a, f = a, g = a, h = a;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    }
    else
    {
        sfpi::subvec_transp(a, b, c, d);
    }
}

#ifndef GGUF_IQ4X_PARAMS
#define GGUF_IQ4X_PARAMS 1 // IQ4_XS scales from the replicated words in registers (0: through scratch rows)
#endif
#ifndef GGUF_Q40_PARAMS
#define GGUF_Q40_PARAMS 1 // Q8_0, Q4_0, Q5_0, Q4_1, Q5_1: both columns' fp16 conversions interleaved (0: one at a time)
#endif
constexpr int TILE = 32;       // dst_reg entries per Float32 DEST tile
constexpr int CO   = TILE;            // the tile's page
constexpr int PS   = 2 * TILE + 16;   // S[(a * 2 + b) * 2 + h]
constexpr int PM   = 2 * TILE + 24;   // M[(a * 2 + b) * 2 + h]

using sfpi::vFloat;
using sfpi::vInt;
using sfpi::vUInt;

sfpi_inline vUInt ldu(const int i)
{
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>();
}

sfpi_inline vFloat ufloat(const vUInt v)
{
    return sfpi::convert<vFloat>(sfpi::as<sfpi::vMag>(v), sfpi::RoundMode::Nearest);
}

sfpi_inline vFloat sfloat(const vInt v)
{
    return sfpi::convert<vFloat>(v, sfpi::RoundMode::Nearest);
}

template <int FMT>
struct traits
{
    static constexpr int lo  = FMT == Q8_0                                                      ? 8
                               : (FMT == Q3_K || FMT == Q2_K || FMT == TQ2_0 || FMT == Q2_0) ? 2
                               : FMT == Q1_0                                                 ? 1
                                                                                             : 4;
    static constexpr int hi  = (FMT == Q5_K || FMT == Q3_K || FMT == Q5_0 || FMT == Q5_1) ? 1 : FMT == Q6_K ? 2 : 0;
    static constexpr bool pair   = FMT == Q5_K || FMT == Q3_K || FMT == Q1_0 || FMT == Q2_0 || FMT == Q5_0 ||
                                 FMT == Q5_1;
    static constexpr bool has_h  = FMT == NVFP4 || FMT == Q6_K || FMT == Q3_K || FMT == Q2_K;
    static constexpr bool linear = !(FMT == IQ4_NL || FMT == IQ4_XS || FMT == MXFP4 || FMT == NVFP4);
};

// Code rows of a page (two per word-vector; pair pages hold two tiles) and the first scale row after them.
template <int FMT>
constexpr int scale_row()
{
    using T = traits<FMT>;
    return (FMT == IQ2_XXS || FMT == IQ1_S || FMT == IQ2_XS || FMT == IQ1_M) ? 8
           : FMT == IQ2_S                                                    ? 12
           : (FMT == IQ3_S || FMT == IQ3_XXS)                                ? 16
           : FMT == TQ1_0                                                    ? 24
                                                                             : 2 * (T::pair ? 2 : 1) * (T::lo + T::hi);
}

// Rows 4g..4g+3 of the scale fields, word parity p, each replicated to all SFPU row groups.
template <int FMT>
sfpi_inline void rep4(const int g, const int p, vUInt& r0, vUInt& r1, vUInt& r2, vUInt& r3)
{
    r0 = ldu(CO + scale_row<FMT>() / 2 + 2 * g + p);
    r1 = r0;
    r2 = r0;
    r3 = r0;
    transp4(r0, r1, r2, r3);
}

// Replicated copies of scale rows 4g..4g+3, parity p, into scratch dst_reg[base + 0..3] of the output tile (phase 2
// overwrites the output tile afterwards).
template <int FMT>
sfpi_inline void rep4_to(const int g, const int p, const int base)
{
    vUInt r0, r1, r2, r3;
    rep4<FMT>(g, p, r0, r1, r2, r3);
    sfpi::dst_reg[base + 0].mode<sfpi::DataLayout::U32>() = r0;
    sfpi::dst_reg[base + 1].mode<sfpi::DataLayout::U32>() = r1;
    sfpi::dst_reg[base + 2].mode<sfpi::DataLayout::U32>() = r2;
    sfpi::dst_reg[base + 3].mode<sfpi::DataLayout::U32>() = r3;
}

// Bit field [lsb, lsb + width) of w, unsigned: at most two shifts, no mask constant.
sfpi_inline vUInt bits(const vUInt w, const int lsb, const int width)
{
    if (lsb + width == 32)
    {
        return lsb == 0 ? w : w >> static_cast<unsigned>(lsb);
    }
    return (w << static_cast<unsigned>(32 - lsb - width)) >> static_cast<unsigned>(32 - width);
}

// Prepared formats: after the native scale page (raw rows, then fp16 rows) the reader adds in L1 (gguf_fmt_prep.h),
// from row fb = raw + f16 rounded up to 4, each fp16 field as fp32: field F, column half b in rows
// fb + 4 (2F + b) .. + 3, repeated for the four row groups, so one load gives every lane its value without an fp16
// conversion.
// prep<FMT>::f16 = 0: no fp32 rows.
template <int FMT>
struct prep
{
    static constexpr int raw = (FMT == Q4_K || FMT == Q5_K || FMT == Q3_K) ? 6
                               : (FMT == Q2_K || FMT == Q6_K)              ? 8
                               : (FMT == IQ4_XS || FMT == IQ1_M)           ? 3
                               : FMT == IQ2_XS                             ? 4
                                                                           : 0;
    static constexpr int f16 = (FMT == Q4_K || FMT == Q5_K || FMT == Q2_K) ? 2
                               : (FMT == Q3_K || FMT == Q6_K || FMT == IQ4_XS || FMT == IQ2_XXS || FMT == IQ1_S ||
                                  FMT == IQ2_S || FMT == IQ3_S || FMT == IQ3_XXS || FMT == IQ2_XS || FMT == IQ1_M)
                                   ? 1
                                   : 0;
};

// fp32 field F (fp16 row F after the raw rows) of column 16a + 2c + b.
template <int FMT>
constexpr int pf32_idx(const int F, const int b, const int a)
{
    constexpr int fb = (prep<FMT>::raw + prep<FMT>::f16 + 3) / 4 * 4;
    return CO + scale_row<FMT>() / 2 + 2 * (fb / 4 + 2 * F + b) + a;
}

template <int FMT>
sfpi_inline vFloat pf32(const int F, const int b, const int a)
{
    return sfpi::dst_reg[pf32_idx<FMT>(F, b, a)];
}

// Byte B (0..23) of a lane's scale bytes in scratch rows base + B / 4 (rep4_to copies): field [lsb, lsb + width).
sfpi_inline vUInt byte_bits(const int base, const int B, const int lsb, const int width)
{
    return bits(ldu(base + B / 4), 8 * (B % 4) + lsb, width);
}

// Scale conversions without branches on the value class. B rebias-adds the field's bits into the fp32 exponent: exact
// for normal values, larger than the true value for subnormal ones. A = 2 B - (smallest normal): exact for subnormal
// values, not smaller than the true value for normal ones. The minimum is the value. Only normal fp32 values occur.
// Constants (params_init): programmable constant 0 = 112 << 23 (fp16), 1 = 119 << 23 (UE4M3 halved).
// IQ4_NL keeps L13 (programmable constant 1) for the IQ4 macro body's level polynomial.
template <int FMT>
constexpr bool q40_params = GGUF_Q40_PARAMS && (FMT == Q8_0 || FMT == Q4_0 || FMT == Q5_0 || FMT == Q4_1 || FMT == Q5_1);

template <int FMT>
sfpi_inline void params_init()
{
    sfpi::vConstIntPrgm0 = 0x38000000;
    if constexpr (FMT != IQ4_NL && !q40_params<FMT>)
    {
        sfpi::vConstIntPrgm1 = 0x3B800000;
    }
}

// fp16 in bits [16 HALF, 16 HALF + 16) of w to fp32, exact for every finite value.
template <int HALF>
sfpi_inline vFloat f16_at(const vUInt w)
{
    const vUInt m13 = HALF == 0 ? (w << 17u) >> 4u : ((w >> 16u) << 17u) >> 4u;
    const vFloat b  = sfpi::as<vFloat>(m13 + sfpi::as<vUInt>(sfpi::vConstIntPrgm0));
    const vFloat a  = sfpi::addexp(b, 1) + -6.103515625e-05f;
    const vInt sgn  = sfpi::as<vInt>(HALF == 0 ? w << 16u : w);
    return sfpi::copysgn(sfpi::min_max(a, b).first, sgn);
}

// f16_at<0> and f16_at<1> of w (the same operations), the two chains interleaved: no SFPMAD result is read by the next
// instruction.
sfpi_inline void f16_both(const vUInt w, vFloat& lo, vFloat& hi)
{
    const vUInt x   = w << 16u;
    vUInt m1        = w >> 16u;
    vUInt m0        = x << 1u;
    m0              = m0 >> 4u;
    m1              = m1 << 17u;
    m1              = m1 >> 4u;
    const vFloat b0 = sfpi::as<vFloat>(m0 + sfpi::as<vUInt>(sfpi::vConstIntPrgm0));
    const vFloat b1 = sfpi::as<vFloat>(m1 + sfpi::as<vUInt>(sfpi::vConstIntPrgm0));
    vFloat a0       = sfpi::addexp(b0, 1);
    vFloat a1       = sfpi::addexp(b1, 1);
    a0              = a0 + -6.103515625e-05f;
    a1              = a1 + -6.103515625e-05f;
    lo              = sfpi::copysgn(sfpi::min_max(a0, b0).first, sfpi::as<vInt>(x));
    hi              = sfpi::copysgn(sfpi::min_max(a1, b1).first, sfpi::as<vInt>(w));
}

// E8M0 scale times 0.5 (gguf-py e8m0_to_fp32_half): 2^(e - 128).
sfpi_inline vFloat e8m0_half(const vUInt e)
{
    vUInt v = (e - 1u) << 23;
    v_if (sfpi::as<vInt>(e) < 2)
    {
        v = (e + 1u) << 21;
    }
    v_endif;
    return sfpi::as<vFloat>(v);
}

// Unsigned E4M3 (low 7 bits of x) times 0.5 (gguf-py ue4m3_to_fp32); 0 and 0x7F decode to 0.
sfpi_inline vFloat ue4m3_half(const vUInt x7)
{
    const vFloat b = sfpi::as<vFloat>((x7 << 20u) + sfpi::as<vUInt>(sfpi::vConstIntPrgm1));
    const vFloat a = sfpi::addexp(b, 1) + -0.0078125f;
    vFloat v       = sfpi::min_max(a, b).first;
    v_if (sfpi::as<vInt>(x7) == 0x7F)
    {
        v = 0.0f;
    }
    v_endif;
    return v;
}

constexpr int pidx(const int a, const int b, const int h)
{
    return (a * 2 + b) * 2 + h;
}

// ---------------------------------------------------------------------------------------------------------------
// IQ2_XXS: the reader has looked the grid indices up (gguf_mm_fmt_reader.cpp, table from fmt_prepare.py), so the page
// holds (fmt_prepare.py build_iq2_xxs):
//   word-vectors 0 / 1 (rows 0..3): level words, lane (r, c) of word-vector a: entry l = r (elements 8l .. 8l + 7) of
//     columns 16a + 2c + b, element i at bits 16b + 2i, an index into (8, 25, 43);
//   rows 4..5, word n: column n's sign word, byte l = the 7 sign bits of entry l and, in bit 7, scale bit l;
//   the d page (fp16, prepared to fp32).
// Output o of lane (r, c) is element i = 4 ((o / 2) % 2) + r of entry l = 2h + (o / 4) % 2 of column (a, b). A
// transpose gives every lane all four row groups of a word-vector, and a right shift by 2r (levels) or r (signs) per
// lane moves each output's field to a position that depends on o only. The eighth sign bit of an entry is the parity
// of its seven (ksigns_iq2xs). Value = (d / 4 (ls + 0.5)) * level, sign applied: gguf-py's db * grid * sign, one
// rounding.

constexpr int LV = 2 * TILE; // level words of entry l, columns (a, b): LV + 4a + l, pre-shifted
constexpr int NR = LV + 8;   // -r and -2r per lane (shift amounts: negative = right)
constexpr int NB = NR + 2;   // IQ1_S: row group 2 of word-vectors 2 and 3, replicated
constexpr int SG = PM;       // sign words with the parity bits, pre-shifted: SG + pidx(a, b, 0)

// Older SFPI's four-register transpose does not mark LRegs 4..7 as written: no per-lane value may stay in an LReg
// across transp4. The shift amounts are reloaded from DEST after each transpose.
sfpi_inline vUInt shift_after_transp(const vUInt w, const int amount)
{
    return w << ldu(amount);
}

// Row r of each SFPU lane (r, c): vConstTileId = 2 lane, lane = 8r + c.
sfpi_inline vInt lane_row()
{
    return sfpi::as<vInt>(sfpi::as<vUInt>(sfpi::vConstTileId) >> 4u);
}

#ifndef GGUF_IQ_IND
#define GGUF_IQ_IND 1 // 0: the level stage through casts and MADs instead of the indexed MAD (timing comparisons)
#endif
#ifndef GGUF_IQ1_IND
#define GGUF_IQ1_IND GGUF_IQ_IND
#endif
#ifndef GGUF_IQ1_TABLE
#define GGUF_IQ1_TABLE 1 // IQ1 levels: 0 = programmable constants (LReg 12..14), 1 = LReg 0..2
#endif
// Bits 2..3 above each field: 0x0C = set (index 12 + q), 0x10 = cleared (index q), 0 = as looked up.
constexpr unsigned IQ2_SET = GGUF_IQ_IND ? 0x0Cu : 0u;
constexpr unsigned IQ1_SET = !GGUF_IQ1_IND ? 0u : GGUF_IQ1_TABLE ? 0x10u : 0x0Cu;

// Level words of the codebook formats (IQ2_XXS, IQ1_S): word-vector a's four row groups to every lane, shifted
// right by 2r per lane, into LV + 4a + l; the shift amounts into NR first. With GGUF_IQ_IND, bits 2..3 above each
// field the body reads (16b + 8m) are set (SET 0x0C) or cleared (SET 0x10), so the field shifted to bit 0 is an LReg
// index, 12 + q or q.
template <unsigned SET = 0>
sfpi_inline void iq_level_words()
{
    constexpr unsigned set = SET == 0x10 ? 0u : SET * 0x01010101u;
    constexpr unsigned keep = SET == 0x10 ? ~0x0C0C0C0Cu : ~0u;
    {
        const vInt r                                        = lane_row();
        sfpi::dst_reg[NR].mode<sfpi::DataLayout::U32>()     = sfpi::as<vUInt>(vInt(0) - r);
        sfpi::dst_reg[NR + 1].mode<sfpi::DataLayout::U32>() = sfpi::as<vUInt>(vInt(0) - (r + r));
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        vUInt w0 = ldu(CO + a);
        vUInt w1 = w0;
        vUInt w2 = w0;
        vUInt w3 = w0;
        transp4(w0, w1, w2, w3);
        if constexpr (set != 0 || keep != ~0u)
        {
            sfpi::dst_reg[LV + 4 * a + 0].mode<sfpi::DataLayout::U32>() = (shift_after_transp(w0, NR + 1) & keep) | set;
            sfpi::dst_reg[LV + 4 * a + 1].mode<sfpi::DataLayout::U32>() = (shift_after_transp(w1, NR + 1) & keep) | set;
            sfpi::dst_reg[LV + 4 * a + 2].mode<sfpi::DataLayout::U32>() = (shift_after_transp(w2, NR + 1) & keep) | set;
            sfpi::dst_reg[LV + 4 * a + 3].mode<sfpi::DataLayout::U32>() = (shift_after_transp(w3, NR + 1) & keep) | set;
        }
        else
        {
            sfpi::dst_reg[LV + 4 * a + 0].mode<sfpi::DataLayout::U32>() = shift_after_transp(w0, NR + 1);
            sfpi::dst_reg[LV + 4 * a + 1].mode<sfpi::DataLayout::U32>() = shift_after_transp(w1, NR + 1);
            sfpi::dst_reg[LV + 4 * a + 2].mode<sfpi::DataLayout::U32>() = shift_after_transp(w2, NR + 1);
            sfpi::dst_reg[LV + 4 * a + 3].mode<sfpi::DataLayout::U32>() = shift_after_transp(w3, NR + 1);
        }
    }
}

constexpr unsigned IQ_SHIFT_IMM = 5; // SFPSHFT: VD = LReg[VC] shifted by the immediate (negative: right)
constexpr unsigned IQ_INDIRECT  = 4; // SFPMAD_MOD1_INDIRECT_VA
constexpr unsigned IQ_ZERO      = 9; // LReg[9] = 0.0

constexpr unsigned iq_shr(const int k)
{
    return static_cast<unsigned>(-k) & 0xFFFu;
}

#ifndef GGUF_IQ2_BITS
// IQ2_XXS / IQ2_S / IQ2_XS params in a fixed register plan (iq2_bits_*): the per-row shifts on copies before the
// transposes, two word-vectors per transpose, sign parity and scale bits once per word-vector. 0: the sfpi forms.
#define GGUF_IQ2_BITS 1
#endif

// SFPTRANSP transposes LRegs 0..3 and 4..7 as two blocks: register j of a block receives row group j of each of the
// block's inputs. Inputs w >> kj (j = 0..3) therefore give row group r of every output the right shift k r that
// shift_after_transp applies per lane. LReg 12 holds the level index bits and LReg 13 0x80808080 (iq2_ind_init
// reprograms 12..14 before the body).
constexpr unsigned I2_SET = 12, I2_HI = 13;

sfpi_inline void i2_ld(const unsigned r, const int i)
{
    TTI_SFPLOAD(r, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, 2 * i);
}

sfpi_inline void i2_st(const unsigned r, const int i)
{
    TTI_SFPSTORE(r, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, 2 * i);
}

sfpi_inline void i2_stf(const unsigned r, const int i)
{
    TTI_SFPSTORE(r, sfpi::SFPSTORE_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * i);
}

// LReg d = LReg c shifted left by k (right for k < 0).
sfpi_inline void i2_sh(const unsigned d, const unsigned c, const int k)
{
    TTI_SFPSHFT(static_cast<unsigned>(k) & 0xFFFu, c, d, IQ_SHIFT_IMM);
}

template <unsigned REG, std::uint32_t BITS>
sfpi_inline void i2_const()
{
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, BITS & 0xFFFF);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, BITS >> 16);
    TTI_SFPCONFIG(0, REG, 0);
}

// Copies of word-vectors V and V + 1 shifted right by k j into block registers j, transposed.
sfpi_inline void i2_rows(const int v, const int k)
{
    i2_ld(0, v);
    i2_ld(4, v + 1);
#pragma GCC unroll 3
    for (int j = 1; j < 4; j++)
    {
        i2_sh(j, 0, -k * j);
        i2_sh(4 + j, 4, -k * j);
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
}

// iq_level_words<IQ2_SET>.
sfpi_inline void i2_level_words()
{
    if constexpr (IQ2_SET != 0)
    {
        i2_const<I2_SET, IQ2_SET * 0x01010101u>();
    }
    i2_rows(CO, 2);
#pragma GCC unroll 8
    for (int r = 0; r < 8; r++)
    {
        if constexpr (IQ2_SET != 0)
        {
            TTI_SFPOR(0, I2_SET, r, 0);
        }
        i2_st(r, LV + r);
    }
}

// Sign words of word-vectors 2 and 3 with bit 7 of each byte replaced by the parity of the byte's seven sign bits:
// x = w ^ w << 4, x ^= x << 2, x ^= x << 1 leaves the parity of all eight bits in bit 7, so w ^ (x & 0x80808080).
// Then i2_rows' shifts (k = 1) and transpose: block p, register g = row group g of word-vector 2 + p.
sfpi_inline void i2_parity_signs()
{
    i2_const<I2_HI, 0x80808080u>();
    i2_ld(0, CO + 2);
    i2_ld(4, CO + 3);
    i2_sh(1, 0, 4);
    i2_sh(5, 4, 4);
    TTI_SFPXOR(0, 0, 1, 0);
    TTI_SFPXOR(0, 4, 5, 0);
    i2_sh(2, 1, 2);
    i2_sh(6, 5, 2);
    TTI_SFPXOR(0, 2, 1, 0);
    TTI_SFPXOR(0, 6, 5, 0);
    i2_sh(2, 1, 1);
    i2_sh(6, 5, 1);
    TTI_SFPXOR(0, 2, 1, 0);
    TTI_SFPXOR(0, 6, 5, 0);
    TTI_SFPAND(0, I2_HI, 1, 0);
    TTI_SFPAND(0, I2_HI, 5, 0);
    TTI_SFPXOR(0, 1, 0, 0);
    TTI_SFPXOR(0, 5, 4, 0);
#pragma GCC unroll 3
    for (int j = 1; j < 4; j++)
    {
        i2_sh(j, 0, -j);
        i2_sh(4 + j, 4, -j);
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
}

// IQ2_XXS scales. Row group a of word-vector 2 + b holds column (a, b)'s scale bits in bit 7 of each byte. Bits
// 0..3 / 4..7 of z collect ls of columns (a, 0) / (a, 1), and c = ls / 4 + 1 / 8 (exact) is replicated by a transpose;
// S = d c rounds once, as d / 4 (ls + 0.5).
sfpi_inline void i2_xxs_scales()
{
    i2_ld(0, CO + 2);
    i2_ld(4, CO + 3);
    TTI_SFPAND(0, I2_HI, 1, 1);
    TTI_SFPAND(4, I2_HI, 5, 1);
    i2_sh(1, 1, -7);
    i2_sh(5, 5, -3);
    TTI_SFPOR(0, 5, 1, 0);
    i2_sh(5, 1, -7);
    TTI_SFPOR(0, 5, 1, 0);
    i2_sh(5, 1, -14);
    TTI_SFPOR(0, 5, 1, 0);
    i2_sh(2, 1, 28);
    i2_sh(6, 1, 24);
    i2_sh(2, 2, -28);
    i2_sh(6, 6, -28);
    TTI_SFPCAST(2, 2, sfpi::SFPCAST_MOD1_INT32_TO_FP32_RNE);
    TTI_SFPCAST(6, 6, sfpi::SFPCAST_MOD1_INT32_TO_FP32_RNE);
    TTI_SFPMULI(0x3E80, 2, 0); // 0.25
    TTI_SFPMULI(0x3E80, 6, 0);
    TTI_SFPADDI(0x3E00, 2, 0); // 0.125
    TTI_SFPADDI(0x3E00, 6, 0);
#pragma GCC unroll 4
    for (int j = 0; j < 4; j++)
    {
        if (j != 2)
        {
            TTI_SFPMOV(0, 2, j, 0);
            TTI_SFPMOV(0, 6, 4 + j, 0);
        }
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        TTI_SFPLOAD(2 + a, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * pf32_idx<IQ2_XXS>(0, 0, a));
        TTI_SFPLOAD(6 + a, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * pf32_idx<IQ2_XXS>(0, 1, a));
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        TTI_SFPMUL(2 + a, a, IQ_ZERO, 2 + a, 0);
        TTI_SFPMUL(6 + a, 4 + a, IQ_ZERO, 6 + a, 0);
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        i2_stf(2 + a, PS + pidx(a, 0, 0));
        i2_stf(6 + a, PS + pidx(a, 1, 0));
    }
}

// IQ2_S / IQ2_XS scales per column and half: S = d / 4 (ls + 0.5) with ls the 4-bit field at bit
// B0 + SB b + SH h of row group G of word-vector 4 + a.
template <int FMT, int G, int B0, int SB, int SH>
sfpi_inline void i2_half_scales()
{
    i2_ld(0, CO + 4);
    i2_ld(4, CO + 5);
#pragma GCC unroll 3
    for (int j = 1; j < 4; j++)
    {
        TTI_SFPMOV(0, 0, j, 0);
        TTI_SFPMOV(0, 4, 4 + j, 0);
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
    constexpr unsigned W = G, D = (G + 1) % 4, T = (G + 2) % 4;
#pragma GCC unroll 2
    for (int b = 0; b < 2; b++)
    {
        TTI_SFPLOAD(D, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * pf32_idx<FMT>(0, b, 0));
        TTI_SFPLOAD(4 + D, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * pf32_idx<FMT>(0, b, 1));
        TTI_SFPMULI(0x3E80, D, 0); // 0.25
        TTI_SFPMULI(0x3E80, 4 + D, 0);
#pragma GCC unroll 2
        for (int h = 0; h < 2; h++)
        {
            const int lsb = B0 + SB * b + SH * h;
            if (lsb == 28)
            {
                i2_sh(T, W, -28);
                i2_sh(4 + T, 4 + W, -28);
            }
            else
            {
                i2_sh(T, W, 28 - lsb);
                i2_sh(4 + T, 4 + W, 28 - lsb);
                i2_sh(T, T, -28);
                i2_sh(4 + T, 4 + T, -28);
            }
            TTI_SFPCAST(T, T, sfpi::SFPCAST_MOD1_INT32_TO_FP32_RNE);
            TTI_SFPCAST(4 + T, 4 + T, sfpi::SFPCAST_MOD1_INT32_TO_FP32_RNE);
            TTI_SFPADDI(0x3F00, T, 0); // 0.5
            TTI_SFPADDI(0x3F00, 4 + T, 0);
            TTI_SFPMUL(D, T, IQ_ZERO, T, 0);
            TTI_SFPMUL(4 + D, 4 + T, IQ_ZERO, 4 + T, 0);
            i2_stf(T, PS + pidx(0, b, h));
            i2_stf(4 + T, PS + pidx(1, b, h));
        }
    }
}

sfpi_inline void iq2_bits_xxs()
{
    i2_level_words();
    i2_parity_signs();
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        i2_st(a, SG + pidx(a, 0, 0));
        i2_st(4 + a, SG + pidx(a, 1, 0));
    }
    i2_xxs_scales();
}

sfpi_inline void iq2_bits_s()
{
    i2_level_words();
    i2_rows(CO + 2, 1);
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        i2_st(a, SG + pidx(a, 0, 0));
        i2_st(4 + a, SG + pidx(a, 1, 0));
    }
    i2_half_scales<IQ2_S, 0, 4, 16, 8>();
}

template <int TI>
sfpi_inline void iq2_bits_xs()
{
    i2_level_words();
    i2_parity_signs();
#pragma GCC unroll 2
    for (int g = 0; g < 2; g++)
    {
        i2_st(g, SG + 2 * g);
        i2_st(4 + g, SG + 2 * g + 1);
    }
    i2_half_scales<IQ2_XS, TI / 2, 16 * (TI % 2), 8, 4>();
}

sfpi_inline void iq2_xxs_params()
{
    if constexpr (GGUF_IQ2_BITS)
    {
        iq2_bits_xxs();
        return;
    }
    iq_level_words<IQ2_SET>();
#pragma GCC unroll 2
    for (int b = 0; b < 2; b++)
    {
        // Row groups 0 / 1 of word-vector 2 + b: columns b and 16 + b (+ 2c); groups 2 / 3 are grid indices.
        vUInt u0 = ldu(CO + 2 + b);
        vUInt u1 = u0;
        vUInt u2 = u0;
        vUInt u3 = u0;
        transp4(u0, u1, u2, u3);
#pragma GCC unroll 2
        for (int a = 0; a < 2; a++)
        {
            const vUInt u                                                   = a == 0 ? u0 : u1;
            vUInt y                                                         = (u >> 7u) & vUInt(0x01010101u);
            y                                                               = y | (y >> 7u);
            y                                                               = y | (y >> 14u);
            const vFloat ls                                                 = ufloat(y & vUInt(0xFu));
            sfpi::dst_reg[PS + pidx(a, b, 0)]                               =
                (pf32<IQ2_XXS>(0, b, a) * 0.25f) * (ls + 0.5f);
            const vUInt t                                                   = u & vUInt(0x7F7F7F7Fu);
            vUInt x                                                         = t ^ (t >> 4u);
            x                                                               = x ^ (x >> 2u);
            x                                                               = x ^ (x >> 1u);
            sfpi::dst_reg[SG + pidx(a, b, 0)].mode<sfpi::DataLayout::U32>() =
                shift_after_transp(t | ((x & vUInt(0x01010101u)) << 7u), NR);
        }
    }
}

// IQ1_S: the same level words (values -1, 0, 1 as indices 0..2); row 6 word j = 2c + a holds, in half b, column
// 16a + 2c + b's scale ls (bits 6, 7, 14) and delta sign s (bit 15) among the lookup's high index bits, so row group 2
// of word-vector 2 + a has columns (a, 0) and (a, 1) in its two halves. Value = d (2 ls + 1) * (q - 1 + delta),
// delta = 0.125 (s = 0) or -0.125: gguf-py's dl * (grid + delta), one rounding. PS = d (2 ls + 1), PM = delta - 1.
sfpi_inline void iq1_s_params()
{
    iq_level_words<IQ1_SET>();
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        vUInt u0 = ldu(CO + 2 + a);
        vUInt u1 = u0;
        vUInt u2 = u0;
        vUInt u3 = u0;
        transp4(u0, u1, u2, u3);
        sfpi::dst_reg[NB + a].mode<sfpi::DataLayout::U32>() = u2; // stored before any arithmetic
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        const vUInt u = ldu(NB + a);
#pragma GCC unroll 2
        for (int b = 0; b < 2; b++)
        {
            const vFloat ls                   = ufloat(bits(u, 6 + 16 * b, 2) | (bits(u, 14 + 16 * b, 1) << 2u));
            const vFloat sg                   = ufloat(bits(u, 15 + 16 * b, 1));
            sfpi::dst_reg[PS + pidx(a, b, 0)] = pf32<IQ1_S>(0, b, a) * (ls * 2.0f + 1.0f);
            sfpi::dst_reg[PM + pidx(a, b, 0)] = sg * -0.25f + -0.875f;
        }
    }
}

// IQ1_M: IQ1_S's pages and level words, with column 16a + 2c + b's delta signs of entries 0..3 in bits 6, 7, 14, 15 of
// half b of row 6 word 2c + a. The 3-bit scales come from the group's scale page: rows 0..2 word 2c + a, field
// f = 4 TI + 2b + h at bit 3 (f % 10) of row f / 10 (fields 30 / 31: bits 0..1 at bits 30..31 of rows 0 / 1, bit 2 at
// bit f of row 2; fmt_prepare.py build_iq1_m). Value = d (2 ls + 1) * (q - 1 + delta): gguf-py's dl * (grid + delta),
// one rounding. PS = d (2 ls + 1) per column and half, DM = delta - 1 per column and entry.
constexpr int DM = CO + 16; // rows 32..63 of the page tile, past the page

template <int TI>
sfpi_inline void iq1_m_params()
{
    iq_level_words<IQ1_SET>();
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        vUInt u0 = ldu(CO + 2 + a);
        vUInt u1 = u0;
        vUInt u2 = u0;
        vUInt u3 = u0;
        transp4(u0, u1, u2, u3);
        sfpi::dst_reg[NB + a].mode<sfpi::DataLayout::U32>() = u2; // stored before any arithmetic
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        vUInt r0, r1, r2, r3;
        rep4<IQ1_M>(0, a, r0, r1, r2, r3);
#pragma GCC unroll 2
        for (int b = 0; b < 2; b++)
        {
#pragma GCC unroll 2
            for (int h = 0; h < 2; h++)
            {
                const int f = 4 * TI + 2 * b + h;
                vUInt ls;
                if (f < 30)
                {
                    ls = bits(f < 10 ? r0 : f < 20 ? r1 : r2, 3 * (f % 10), 3);
                }
                else
                {
                    ls = ((f == 30 ? r0 : r1) >> 30u) | (bits(r2, f, 1) << 2u);
                }
                sfpi::dst_reg[PS + pidx(a, b, h)] = pf32<IQ1_M>(0, b, a) * (ufloat(ls) * 2.0f + 1.0f);
            }
        }
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        const vUInt u = ldu(NB + a);
#pragma GCC unroll 2
        for (int b = 0; b < 2; b++)
        {
#pragma GCC unroll 4
            for (int l = 0; l < 4; l++)
            {
                const vFloat sg                         = ufloat(bits(u, 16 * b + (l < 2 ? 6 + l : 12 + l), 1));
                sfpi::dst_reg[DM + 4 * (2 * a + b) + l] = sg * -0.25f + -0.875f;
            }
        }
    }
}

// M: S per column and half and D per column and entry (IQ1_M) instead of both per column (IQ1_S).
template <bool M>
sfpi_inline void iq1_s_body()
{
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
#pragma GCC unroll 2
        for (int h = 0; h < 2; h++)
        {
#pragma GCC unroll 2
            for (int jj = 0; jj < 2; jj++)
            {
                const vUInt w = ldu(LV + 4 * a + 2 * h + jj);
#pragma GCC unroll 2
                for (int b = 0; b < 2; b++)
                {
                    const vFloat S        = sfpi::dst_reg[PS + pidx(a, b, M ? h : 0)];
                    const vFloat D        = sfpi::dst_reg[M ? DM + 4 * (2 * a + b) + 2 * h + jj : PM + pidx(a, b, 0)];
                    const int oa          = 16 * h + 8 * a + 4 * jj + b;
                    const vFloat qa       = ufloat(bits(w, 16 * b, 2));
                    const vFloat qb       = ufloat(bits(w, 16 * b + 8, 2));
                    sfpi::dst_reg[oa]     = (qa + D) * S;
                    sfpi::dst_reg[oa + 2] = (qb + D) * S;
                }
            }
        }
    }
}

// Level (8, 25, 43) of index q: (q / 2 + 16.5) q + 8, exact. Programmable constants 0..2 = 0.5, 16.5, 8.
sfpi_inline void iq2_xxs_init()
{
    sfpi::vConstFloatPrgm0 = 0.5f;
    sfpi::vConstFloatPrgm1 = 16.5f;
    sfpi::vConstFloatPrgm2 = 8.0f;
}

// IQ2_S: the same level words and body as IQ2_XXS. Rows 4..5 hold each column's 32 sign bits (no parity bit), row 8
// word j = 2c + a holds, in half b, column 16a + 2c + b's scales of elements 0..15 / 16..31 in bits 4..7 / 12..15
// among the lookup's high index bits, so row group 0 of word-vector 4 + a has columns (a, 0) and (a, 1) in its halves.
// S per column and half: d / 4 (ls + 0.5), as IQ2_XXS.
sfpi_inline void iq2_s_params()
{
    if constexpr (GGUF_IQ2_BITS)
    {
        iq2_bits_s();
        return;
    }
    iq_level_words<IQ2_SET>();
#pragma GCC unroll 2
    for (int b = 0; b < 2; b++)
    {
        vUInt u0 = ldu(CO + 2 + b);
        vUInt u1 = u0;
        vUInt u2 = u0;
        vUInt u3 = u0;
        transp4(u0, u1, u2, u3);
        sfpi::dst_reg[SG + pidx(0, b, 0)].mode<sfpi::DataLayout::U32>() = shift_after_transp(u0, NR);
        sfpi::dst_reg[SG + pidx(1, b, 0)].mode<sfpi::DataLayout::U32>() = shift_after_transp(u1, NR);
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        vUInt u0 = ldu(CO + 4 + a);
        vUInt u1 = u0;
        vUInt u2 = u0;
        vUInt u3 = u0;
        transp4(u0, u1, u2, u3);
        sfpi::dst_reg[NB + a].mode<sfpi::DataLayout::U32>() = u0; // stored before any arithmetic
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        const vUInt u = ldu(NB + a);
#pragma GCC unroll 2
        for (int b = 0; b < 2; b++)
        {
            const vFloat d4 = pf32<IQ2_S>(0, b, a) * 0.25f;
#pragma GCC unroll 2
            for (int h = 0; h < 2; h++)
            {
                sfpi::dst_reg[PS + pidx(a, b, h)] = d4 * (ufloat(bits(u, 16 * b + 4 + 8 * h, 4)) + 0.5f);
            }
        }
    }
}

// IQ2_XS: IQ2_S's level words and scales per column and half, IQ2_XXS's 7-bit sign indices with their parity as the
// eighth bit, grouped per entry: rows 4..5 word 16 (l / 2) + 2c + l % 2 holds entry l of columns 2c, 2c + 1, 16 + 2c,
// 17 + 2c in bytes 0..3 (bit 7: the lookup's ninth index bit), so row groups 0 / 1 of word-vector 2 + p give every lane
// entries p and 2 + p, each column (a, b) in byte 2a + b. The scales come from the group's scale page: rows 0..3 word
// 2c + a, byte 2 (TI % 2) + b of row TI / 2 (fmt_prepare.py build_iq2_xs). S = d / 4 (ls + 0.5), as IQ2_S.
template <int TI>
sfpi_inline void iq2_xs_params()
{
    if constexpr (GGUF_IQ2_BITS)
    {
        iq2_bits_xs<TI>();
        return;
    }
    iq_level_words<IQ2_SET>();
#pragma GCC unroll 2
    for (int p = 0; p < 2; p++)
    {
        vUInt u0 = ldu(CO + 2 + p);
        vUInt u1 = u0;
        vUInt u2 = u0;
        vUInt u3 = u0;
        transp4(u0, u1, u2, u3);
#pragma GCC unroll 2
        for (int g = 0; g < 2; g++)
        {
            const vUInt t                                               = (g == 0 ? u0 : u1) & vUInt(0x7F7F7F7Fu);
            vUInt x                                                     = t ^ (t >> 4u);
            x                                                           = x ^ (x >> 2u);
            x                                                           = x ^ (x >> 1u);
            sfpi::dst_reg[SG + 2 * g + p].mode<sfpi::DataLayout::U32>() =
                shift_after_transp(t | ((x & vUInt(0x01010101u)) << 7u), NR);
        }
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        vUInt r0, r1, r2, r3;
        rep4<IQ2_XS>(0, a, r0, r1, r2, r3);
        const vUInt sw = TI / 2 == 0 ? r0 : TI / 2 == 1 ? r1 : TI / 2 == 2 ? r2 : r3;
#pragma GCC unroll 2
        for (int b = 0; b < 2; b++)
        {
            const vFloat d4 = pf32<IQ2_XS>(0, b, a) * 0.25f;
#pragma GCC unroll 2
            for (int h = 0; h < 2; h++)
            {
                sfpi::dst_reg[PS + pidx(a, b, h)] = d4 * (ufloat(bits(sw, 8 * (2 * (TI % 2) + b) + 4 * h, 4)) + 0.5f);
            }
        }
    }
}

// IQ3_S: grid entries of 4 elements (elements 4e .. 4e + 3, so element r of every entry belongs to lane row r) with
// 3-bit indices into (1, 3, .., 15). The lookup (variant 5) writes 16-bit level codes, element i at bits 3i, of entry
// e of columns 16a + 2c + b in the two halves of word-vector 2a + e / 4, row group e % 4, and puts each column's 4-bit
// scale in bits 12..15 of its entry 0. Rows 8..9 hold each column's 32 sign bits. Each word-vector's four row groups go
// to every lane; levels are shifted right by 3r, signs by r. Value = (2q + 1) * d (1 + 2 ls), as q * 2S + S, with the
// sign: gguf-py's db * grid * sign, exactly (every product is exact in fp32).
constexpr int LV3 = 2 * TILE; // level words of entry e, columns (a, b): LV3 + 8a + e (IQ3_S: pre-shifted)
constexpr int NR3 = PS + 1;   // -r; NR3 + 2: -3r (the odd PS slots: S is per column)
constexpr int SC3 = PS + 5;   // entry-0 words of a = 0 / 1 (SC3, SC3 + 2), unshifted: the scales

sfpi_inline void iq3_s_params()
{
    {
        const vInt r                                         = lane_row();
        sfpi::dst_reg[NR3].mode<sfpi::DataLayout::U32>()     = sfpi::as<vUInt>(vInt(0) - r);
        sfpi::dst_reg[NR3 + 2].mode<sfpi::DataLayout::U32>() = sfpi::as<vUInt>(vInt(0) - (r + r + r));
    }
#pragma GCC unroll 4
    for (int wv = 0; wv < 4; wv++)
    {
        vUInt w0 = ldu(CO + wv);
        vUInt w1 = w0;
        vUInt w2 = w0;
        vUInt w3 = w0;
        transp4(w0, w1, w2, w3);
        const int e0 = LV3 + 8 * (wv / 2) + 4 * (wv % 2);
        if (wv % 2 == 0)
        {
            sfpi::dst_reg[SC3 + wv].mode<sfpi::DataLayout::U32>() = w0;
        }
        sfpi::dst_reg[e0 + 0].mode<sfpi::DataLayout::U32>() = shift_after_transp(w0, NR3 + 2);
        sfpi::dst_reg[e0 + 1].mode<sfpi::DataLayout::U32>() = shift_after_transp(w1, NR3 + 2);
        sfpi::dst_reg[e0 + 2].mode<sfpi::DataLayout::U32>() = shift_after_transp(w2, NR3 + 2);
        sfpi::dst_reg[e0 + 3].mode<sfpi::DataLayout::U32>() = shift_after_transp(w3, NR3 + 2);
    }
#pragma GCC unroll 2
    for (int b = 0; b < 2; b++)
    {
        vUInt u0 = ldu(CO + 4 + b);
        vUInt u1 = u0;
        vUInt u2 = u0;
        vUInt u3 = u0;
        transp4(u0, u1, u2, u3);
        sfpi::dst_reg[SG + pidx(0, b, 0)].mode<sfpi::DataLayout::U32>() = shift_after_transp(u0, NR3);
        sfpi::dst_reg[SG + pidx(1, b, 0)].mode<sfpi::DataLayout::U32>() = shift_after_transp(u1, NR3);
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        const vUInt u = ldu(SC3 + 2 * a);
#pragma GCC unroll 2
        for (int b = 0; b < 2; b++)
        {
            sfpi::dst_reg[PS + pidx(a, b, 0)] = pf32<IQ3_S>(0, b, a) * (ufloat(bits(u, 12 + 16 * b, 4)) * 2.0f + 1.0f);
        }
    }
}

// S, 2 S and the sign word are loaded once per (a, h, b) and the level word per output.
sfpi_inline void iq3_s_body()
{
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
#pragma GCC unroll 2
        for (int h = 0; h < 2; h++)
        {
#pragma GCC unroll 2
            for (int b = 0; b < 2; b++)
            {
                const vFloat S  = sfpi::dst_reg[PS + pidx(a, b, 0)];
                const vFloat S2 = S + S;
                const vUInt sg  = ldu(SG + pidx(a, b, 0));
#pragma GCC unroll 4
                for (int j = 0; j < 4; j++)
                {
                    const vUInt w    = ldu(LV3 + 8 * a + 4 * h + j);
                    const vFloat q   = ufloat(bits(w, 16 * b, 3));
                    const vFloat v   = q * S2 + S;
                    const int o      = 16 * h + 8 * a + 2 * j + b;
                    sfpi::dst_reg[o] =
                        sfpi::copysgn(v, sfpi::as<vInt>(sg << static_cast<unsigned>(31 - 16 * h - 4 * j)));
                }
            }
        }
    }
}

// IQ3_XXS: the page holds (fmt_prepare.py build_iq3_xxs) IQ3_S's level words with 4-bit codes f (element r at bits
// 16b + 4r; f = 0..6 for the grid values 4, 12, .., 52 and 8 for 62), and IQ2_XXS's sign words in rows 8..9 (byte l:
// the 7 sign bits of elements 8l .. 8l + 6, scale bit l in bit 7). Value = (d / 2 (ls + 0.5)) (65 - |61 - 8 f|), sign
// applied: gguf-py's db * grid * sign, exact. The level words are IQ3_S's, stored unshifted: the body brings element
// r of half b to the top with a left shift by 28 - 16b - 4r per lane (AM3, AM3 + 2). The sign stage is IQ2_XXS's,
// with its masks in programmable constants 0 / 1 (iq3_xxs_init sets them again for the body).
constexpr int AM3 = PS + 3;

sfpi_inline void iq3_xxs_params()
{
    sfpi::vConstIntPrgm0 = 0x01010101;
    sfpi::vConstIntPrgm1 = 0x7F7F7F7F;
    const vUInt ones     = sfpi::as<vUInt>(sfpi::vConstIntPrgm0);
    {
        const vInt r                                         = lane_row();
        const vInt r4                                        = (r + r) + (r + r);
        sfpi::dst_reg[NR3].mode<sfpi::DataLayout::U32>()     = sfpi::as<vUInt>(vInt(0) - r);
        sfpi::dst_reg[AM3].mode<sfpi::DataLayout::U32>()     = sfpi::as<vUInt>(vInt(28) - r4);
        sfpi::dst_reg[AM3 + 2].mode<sfpi::DataLayout::U32>() = sfpi::as<vUInt>(vInt(12) - r4);
    }
#pragma GCC unroll 4
    for (int wv = 0; wv < 4; wv++)
    {
        vUInt w0 = ldu(CO + wv);
        vUInt w1 = w0;
        vUInt w2 = w0;
        vUInt w3 = w0;
        transp4(w0, w1, w2, w3);
        const int e0                                        = LV3 + 8 * (wv / 2) + 4 * (wv % 2);
        sfpi::dst_reg[e0 + 0].mode<sfpi::DataLayout::U32>() = w0;
        sfpi::dst_reg[e0 + 1].mode<sfpi::DataLayout::U32>() = w1;
        sfpi::dst_reg[e0 + 2].mode<sfpi::DataLayout::U32>() = w2;
        sfpi::dst_reg[e0 + 3].mode<sfpi::DataLayout::U32>() = w3;
    }
#pragma GCC unroll 2
    for (int b = 0; b < 2; b++)
    {
        // Row groups 0 / 1 of word-vector 4 + b: columns b and 16 + b (+ 2c).
        vUInt u0 = ldu(CO + 4 + b);
        vUInt u1 = u0;
        vUInt u2 = u0;
        vUInt u3 = u0;
        transp4(u0, u1, u2, u3);
#pragma GCC unroll 2
        for (int a = 0; a < 2; a++)
        {
            const vUInt u                                                   = a == 0 ? u0 : u1;
            vUInt y                                                         = (u >> 7u) & ones;
            y                                                               = y | (y >> 7u);
            y                                                               = y | (y >> 14u);
            const vFloat ls                                                 = ufloat(y & vUInt(0xFu));
            sfpi::dst_reg[PS + pidx(a, b, 0)]                               =
                (pf32<IQ3_XXS>(0, b, a) * 0.5f) * (ls + 0.5f);
            const vUInt t = u & sfpi::as<vUInt>(sfpi::vConstIntPrgm1);
            vUInt x                                                         = t ^ (t >> 4u);
            x                                                               = x ^ (x >> 2u);
            x                                                               = x ^ (x >> 1u);
            sfpi::dst_reg[SG + pidx(a, b, 0)].mode<sfpi::DataLayout::U32>() =
                shift_after_transp(t | ((x & ones) << 7u), NR3);
        }
    }
}

sfpi_inline void iq3_xxs_init()
{
    sfpi::vConstFloatPrgm0 = -8.0f;
    sfpi::vConstFloatPrgm1 = 61.0f;
}

// The shift amount once per b, S, its multiple and the sign word once per (b, a), the level word per output.
sfpi_inline void iq3_xxs_body()
{
#pragma GCC unroll 2
    for (int b = 0; b < 2; b++)
    {
        const vUInt am = ldu(AM3 + 2 * b);
#pragma GCC unroll 2
        for (int a = 0; a < 2; a++)
        {
            const vFloat S = sfpi::dst_reg[PS + pidx(a, b, 0)];
            const vFloat M = S * -65.0f;
            const vUInt sg = ldu(SG + pidx(a, b, 0));
#pragma GCC unroll 2
            for (int h = 0; h < 2; h++)
            {
#pragma GCC unroll 4
                for (int j = 0; j < 4; j++)
                {
                    const vUInt w    = ldu(LV3 + 8 * a + 4 * h + j);
                    const vFloat f   = ufloat((w << am) >> 28u);
                    const vFloat y   = sfpi::abs(f * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1);
                    const vFloat v   = y * S + M;  // -(65 - y) S: copysgn sets the sign
                    const int o      = 16 * h + 8 * a + 2 * j + b;
                    sfpi::dst_reg[o] =
                        sfpi::copysgn(v, sfpi::as<vInt>(sg << static_cast<unsigned>(31 - 16 * h - 4 * j)));
                }
            }
        }
    }
}

// PER_H: S per column and half (IQ2_S, IQ2_XS) instead of per column (IQ2_XXS). ENTRY_SIGNS: a sign word per entry,
// column (a, b) in byte 2a + b (IQ2_XS), instead of one per column, entry l in byte l.
template <bool PER_H, bool ENTRY_SIGNS = false>
sfpi_inline void iq2_xxs_body()
{
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
#pragma GCC unroll 2
        for (int h = 0; h < 2; h++)
        {
#pragma GCC unroll 2
            for (int jj = 0; jj < 2; jj++)
            {
                const vUInt w = ldu(LV + 4 * a + 2 * h + jj);
#pragma GCC unroll 2
                for (int b = 0; b < 2; b++)
                {
                    const vFloat S = sfpi::dst_reg[PS + pidx(a, b, PER_H ? h : 0)];
                    const vUInt sg = ldu(SG + (ENTRY_SIGNS ? 2 * h + jj : pidx(a, b, 0)));
                    // Outputs j = 2jj and 2jj + 1, interleaved.
                    const int oa      = 16 * h + 8 * a + 4 * jj + b;
                    const int ob      = oa + 2;
                    const vFloat qa   = ufloat(bits(w, 16 * b, 2));
                    const vFloat qb   = ufloat(bits(w, 16 * b + 8, 2));
                    vFloat la         = qa * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
                    vFloat lb         = qb * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
                    la                = la * qa + sfpi::vConstFloatPrgm2;
                    lb                = lb * qb + sfpi::vConstFloatPrgm2;
                    const vFloat va   = la * S;
                    const vFloat vb   = lb * S;
                    const int pa      = ENTRY_SIGNS ? 8 * (2 * a + b) : 16 * h + 8 * jj;
                    sfpi::dst_reg[oa] = sfpi::copysgn(va, sfpi::as<vInt>(sg << static_cast<unsigned>(31 - pa)));
                    sfpi::dst_reg[ob] = sfpi::copysgn(vb, sfpi::as<vInt>(sg << static_cast<unsigned>(27 - pa)));
                }
            }
        }
    }
}

// Indexed level stage (GGUF_IQ_IND): the level word shifted right to the output's field gives LReg[7] = 12 + q
// (iq_level_words), and SFPMAD with INDIRECT_VA reads the level from LReg[12 + q] (programmable constants 0..2):
// T[q] S + C in one MAD-unit instruction. Regular instructions in a fixed register plan: L0 level word, L1 S, L2 sign
// word (IQ2) or D (IQ1), L7 index; L3..L6 results.
// IQ2_XXS / IQ2_S / IQ2_XS: levels 8, 25, 43.
sfpi_inline void iq2_ind_init()
{
    sfpi::vConstFloatPrgm0 = 8.0f;
    sfpi::vConstFloatPrgm1 = 25.0f;
    sfpi::vConstFloatPrgm2 = 43.0f;
}

// iq2_xxs_body's outputs and sign semantics (the level times S, the sign bit replaced by the grid sign).
template <bool PER_H, bool ENTRY_SIGNS = false>
sfpi_inline void iq2_ind_body()
{
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
#pragma GCC unroll 2
        for (int b = 0; b < 2; b++)
        {
#pragma GCC unroll 2
            for (int h = 0; h < 2; h++)
            {
                if (h == 0 || PER_H)
                {
                    TTI_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * (PS + pidx(a, b, PER_H ? h : 0)));
                }
#pragma GCC unroll 2
                for (int jj = 0; jj < 2; jj++)
                {
                    if (ENTRY_SIGNS || (h == 0 && jj == 0))
                    {
                        TTI_SFPLOAD(2, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7,
                                    2 * (SG + (ENTRY_SIGNS ? 2 * h + jj : pidx(a, b, 0))));
                    }
                    TTI_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, 2 * (LV + 4 * a + 2 * h + jj));
                    const int oa = 16 * h + 8 * a + 4 * jj + b;
                    const int pa = ENTRY_SIGNS ? 8 * (2 * a + b) : 16 * h + 8 * jj;
                    TTI_SFPSHFT(iq_shr(16 * b), 0, 7, IQ_SHIFT_IMM);
                    TTI_SFPMAD(0, 1, IQ_ZERO, 3, IQ_INDIRECT);
                    TTI_SFPSHFT(31 - pa, 2, 4, IQ_SHIFT_IMM);
                    TTI_SFPSHFT(iq_shr(16 * b + 8), 0, 7, IQ_SHIFT_IMM);
                    TTI_SFPSETSGN(0, 3, 4, 0);
                    TTI_SFPMAD(0, 1, IQ_ZERO, 5, IQ_INDIRECT);
                    TTI_SFPSTORE(4, sfpi::SFPSTORE_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * oa);
                    TTI_SFPSHFT(27 - pa, 2, 6, IQ_SHIFT_IMM);
                    TTI_SFPSETSGN(0, 5, 6, 0);
                    TTI_SFPSTORE(6, sfpi::SFPSTORE_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * (oa + 2));
                }
            }
        }
    }
}

// IQ1_S / IQ1_M: q S + D S with q = 0, 1, 2 (iq1_s_body's (q + D) S, the same single rounding: D S is exact).
// GGUF_IQ1_TABLE 1: the levels in LReg 0..2 (index q), w / S / D S in L3 / L4 / L5, results in L6; 0: in the
// programmable constants (index 12 + q), w / S / D S in L0 / L1 / L2, results in L3 / L4.
constexpr unsigned IQ1_LW = GGUF_IQ1_TABLE ? 3 : 0, IQ1_LS = GGUF_IQ1_TABLE ? 4 : 1, IQ1_LD = GGUF_IQ1_TABLE ? 5 : 2;
constexpr unsigned IQ1_LA = GGUF_IQ1_TABLE ? 6 : 3, IQ1_LB = GGUF_IQ1_TABLE ? 6 : 4;

sfpi_inline void iq1_ind_init()
{
    if constexpr (GGUF_IQ1_TABLE)
    {
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0x0000); // 0.0
        TTI_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, 0x3F80); // 1.0
        TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000); // 2.0
    }
    else
    {
        sfpi::vConstFloatPrgm0 = 0.0f;
        sfpi::vConstFloatPrgm1 = 1.0f;
        sfpi::vConstFloatPrgm2 = 2.0f;
    }
}

template <bool M>
sfpi_inline void iq1_ind_body()
{
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
#pragma GCC unroll 2
        for (int b = 0; b < 2; b++)
        {
#pragma GCC unroll 2
            for (int h = 0; h < 2; h++)
            {
                if (h == 0 || M)
                {
                    TTI_SFPLOAD(IQ1_LS, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * (PS + pidx(a, b, M ? h : 0)));
                }
#pragma GCC unroll 2
                for (int jj = 0; jj < 2; jj++)
                {
                    if (M || (h == 0 && jj == 0))
                    {
                        TTI_SFPLOAD(IQ1_LD, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7,
                                    2 * (M ? DM + 4 * (2 * a + b) + 2 * h + jj : PM + pidx(a, b, 0)));
                    }
                    TTI_SFPLOAD(IQ1_LW, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, 2 * (LV + 4 * a + 2 * h + jj));
                    if (M || (h == 0 && jj == 0))
                    {
                        TTI_SFPMAD(IQ1_LD, IQ1_LS, IQ_ZERO, IQ1_LD, 0); // D S
                    }
                    const int oa = 16 * h + 8 * a + 4 * jj + b;
                    TTI_SFPSHFT(iq_shr(16 * b), IQ1_LW, 7, IQ_SHIFT_IMM);
                    TTI_SFPMAD(0, IQ1_LS, IQ1_LD, IQ1_LA, IQ_INDIRECT);
                    TTI_SFPSHFT(iq_shr(16 * b + 8), IQ1_LW, 7, IQ_SHIFT_IMM);
                    if constexpr (IQ1_LA == IQ1_LB)
                    {
                        TTI_SFPSTORE(IQ1_LA, sfpi::SFPSTORE_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * oa);
                    }
                    TTI_SFPMAD(0, IQ1_LS, IQ1_LD, IQ1_LB, IQ_INDIRECT);
                    if constexpr (IQ1_LA != IQ1_LB)
                    {
                        TTI_SFPSTORE(IQ1_LA, sfpi::SFPSTORE_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * oa);
                    }
                    TTI_SFPSTORE(IQ1_LB, sfpi::SFPSTORE_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * (oa + 2));
                }
            }
        }
    }
}

template <bool PER_H, bool ENTRY_SIGNS = false>
sfpi_inline void iq2_stage()
{
    if constexpr (GGUF_IQ_IND)
    {
        iq2_ind_init();
        iq2_ind_body<PER_H, ENTRY_SIGNS>();
    }
    else
    {
        iq2_xxs_init();
        iq2_xxs_body<PER_H, ENTRY_SIGNS>();
    }
}

template <bool M>
sfpi_inline void iq1_stage()
{
    if constexpr (GGUF_IQ1_IND)
    {
        iq1_ind_init();
        iq1_ind_body<M>();
    }
    else
    {
        iq1_s_body<M>();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GGUF_K4_PIPE = 1 (Q4_K, Q5_K; one page per K tile, the two page sets' tiles 3 DEST tiles apart): k4_group unpacks
// the group's 6-bit scales and mins once, at the group's first tile, into entries K4 .. K4 + 15 of both sets' scratch
// tiles, and params reads tile TI's bytes from there instead of transposing and gathering the scale rows per tile.
// Word K4 + 4 (2a + b) + 2v + u, byte t: field v (0 scale, 1 min) of tile 4u + t, column half b, word parity a; the
// bytes of tiles 0..3 keep their native top two bits (bits() drops them).
#ifndef GGUF_K4_PIPE
#define GGUF_K4_PIPE 0
#endif
// GGUF_K4_RAW = 1 (Q4_K with GGUF_K4_PIPE): the page holds the native scale block (no fp32 rows); k4_group converts
// the fp16 d and dmin (rows 6, 7) as f16_at does and stores them where pf32 reads the prepared rows, past the page's
// own rows (a 1 KB page copy writes its first GGUF_PAGE_ENTRIES entries only). It stores one copy, in set 1's tiles:
// segments start at a group's first K tile, so tile TI of a group is in set TI % 2 (k4_off).
#ifndef GGUF_K4_RAW
#define GGUF_K4_RAW 0
#endif
constexpr int K4 = 2 * TILE;

// f16_at<HALF> with the fp16 rebias as an immediate (Q4_K's body owns the programmable constants).
template <int HALF>
sfpi_inline vFloat k4_f16(const vUInt w)
{
    const vUInt m13 = HALF == 0 ? (w << 17u) >> 4u : ((w >> 16u) << 17u) >> 4u;
    const vFloat b  = sfpi::as<vFloat>(m13 + vUInt(0x38000000u));
    const vFloat a  = sfpi::addexp(b, 1) + -6.103515625e-05f;
    const vInt sgn  = sfpi::as<vInt>(HALF == 0 ? w << 16u : w);
    return sfpi::copysgn(sfpi::min_max(a, b).first, sgn);
}

sfpi_inline void k4_store(const int i, const vUInt v)
{
    if constexpr (!GGUF_K4_RAW)
    {
        sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>() = v;
    }
    sfpi::dst_reg[i + 3 * TILE].mode<sfpi::DataLayout::U32>() = v;
}

// From tile TI's SFPU base to the group's k4_group entries (set 1's: 3 tiles on from set 0's).
template <int TI>
constexpr int k4_off()
{
    return GGUF_K4_RAW && TI % 2 == 0 ? 3 * TILE : 0;
}

// SFPU base: set 0's decoded tile; the group's page is set SET's.
template <int FMT, int SET>
sfpi_inline void k4_group()
{
    constexpr int src = 3 * TILE * SET + CO + scale_row<FMT>() / 2;
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        const int w0 = K4 + 8 * a, w1 = w0 + 4;
        // Scale bytes 0..15 (rows 0..3): column half 0's scales of tiles 0..3, mins of 0..3, low / high nibbles of
        // tiles 4..7; column half 1's scales of tiles 0..3.
        vUInt r0 = ldu(src + a), r1 = r0, r2 = r0, r3 = r0;
        transp4(r0, r1, r2, r3);
        k4_store(w0 + 0, r0);
        k4_store(w0 + 2, r1);
        k4_store(w0 + 1, (r2 & vUInt(0x0F0F0F0Fu)) | ((r0 >> 2u) & vUInt(0x30303030u)));
        k4_store(w0 + 3, ((r2 >> 4u) & vUInt(0x0F0F0F0Fu)) | ((r1 >> 2u) & vUInt(0x30303030u)));
        k4_store(w1 + 0, r3);
        sfpi::dst_reg[w1 + 1 + 3 * TILE].mode<sfpi::DataLayout::U32>() = (r3 >> 2u) & vUInt(0x30303030u);
        // Bytes 16..23 (rows 4, 5): column half 1's mins of tiles 0..3, nibbles of tiles 4..7.
        vUInt q0 = ldu(src + 2 + a), q1 = q0, q2 = q0, q3 = q0;
        transp4(q0, q1, q2, q3);
        k4_store(w1 + 2, q0);
        k4_store(w1 + 1, ldu(w1 + 1 + 3 * TILE) | (q1 & vUInt(0x0F0F0F0Fu)));
        k4_store(w1 + 3, ((q1 >> 4u) & vUInt(0x0F0F0F0Fu)) | ((q0 >> 2u) & vUInt(0x30303030u)));
        if constexpr (GGUF_K4_RAW)
        {
            static_assert(FMT == Q4_K, "GGUF_K4_RAW: Q4_K pages only");
            // Rows 6, 7 (q2, q3): fp16 d and dmin, column half b in bits 16b.
#pragma GCC unroll 2
            for (int F = 0; F < 2; F++)
            {
                const vUInt w = F ? q3 : q2;
                sfpi::dst_reg[pf32_idx<FMT>(F, 0, a) + 3 * TILE] = k4_f16<0>(w);
                sfpi::dst_reg[pf32_idx<FMT>(F, 1, a) + 3 * TILE] = k4_f16<1>(w);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Phase 1 per format. TI = tile index inside the scale page's group of K-tiles.

template <int FMT, int TI>
sfpi_inline void params()
{
    if constexpr (FMT != MXFP4 && prep<FMT>::raw == 0)
    {
        params_init<FMT>();
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
        if constexpr (q40_params<FMT>)
        {
            // As below (rows 0 .. 3: d, m), with the two columns' conversions interleaved.
            vUInt r0, r1, r2, r3;
            rep4<FMT>(0, a, r0, r1, r2, r3);
            const vUInt dw = FMT == Q5_1 && TI % 2 ? r2 : FMT == Q5_0 && TI % 2 ? r1 : r0;
            vFloat d0, d1;
            f16_both(dw, d0, d1);
            if constexpr (FMT == Q4_1 || FMT == Q5_1)
            {
                vFloat m0, m1;
                f16_both(FMT == Q5_1 && TI % 2 ? r3 : r1, m0, m1);
                sfpi::dst_reg[PS + pidx(a, 0, 0)] = d0;
                sfpi::dst_reg[PS + pidx(a, 1, 0)] = d1;
                sfpi::dst_reg[PM + pidx(a, 0, 0)] = m0;
                sfpi::dst_reg[PM + pidx(a, 1, 0)] = m1;
            }
            else
            {
                // M in d's register after its store (no copy).
                constexpr float c = FMT == Q8_0 ? -128.0f : FMT == Q4_0 ? -8.0f : -16.0f;
                sfpi::dst_reg[PS + pidx(a, 0, 0)] = d0;
                sfpi::dst_reg[PS + pidx(a, 1, 0)] = d1;
                d0                                = d0 * c;
                d1                                = d1 * c;
                sfpi::dst_reg[PM + pidx(a, 0, 0)] = d0;
                sfpi::dst_reg[PM + pidx(a, 1, 0)] = d1;
            }
        }
        else if constexpr (FMT == Q8_0 || FMT == Q4_0 || FMT == IQ4_NL || FMT == TQ2_0 || FMT == Q2_0 || FMT == Q1_0 ||
                           FMT == Q4_1 || FMT == Q5_0 || FMT == Q5_1 || FMT == TQ1_0)
        {
            // Row 0: d of columns n0 (low half) and n1 (high half); Q4_1 row 1: m; Q5_0 row TI: d; Q5_1 rows 2 TI,
            // 2 TI + 1: d, m; TQ1_0 row 2: d.
            vUInt r0, r1, r2, r3;
            rep4<FMT>(0, a, r0, r1, r2, r3);
            const vUInt dw = FMT == TQ1_0 || (FMT == Q5_1 && TI % 2) ? r2 : FMT == Q5_0 && TI % 2 ? r1 : r0;
            const vUInt mw = FMT == Q5_1 && TI % 2 ? r3 : r1;
#pragma GCC unroll 2
            for (int b = 0; b < 2; b++)
            {
                vFloat d = b == 0 ? f16_at<0>(dw) : f16_at<1>(dw);
                vFloat m = 0.0f;
                if constexpr (FMT == Q8_0)
                {
                    m = d * -128.0f;
                }
                else if constexpr (FMT == Q4_0)
                {
                    m = d * -8.0f;
                }
                else if constexpr (FMT == Q5_0)
                {
                    m = d * -16.0f;
                }
                else if constexpr (FMT == Q4_1 || FMT == Q5_1)
                {
                    m = b == 0 ? f16_at<0>(mw) : f16_at<1>(mw);
                }
                else if constexpr (FMT == TQ2_0 || FMT == Q2_0 || FMT == TQ1_0)
                {
                    m = -d;
                }
                else if constexpr (FMT == Q1_0)
                {
                    m = -d;
                    d = d * 2.0f;
                }
                sfpi::dst_reg[PS + pidx(a, b, 0)] = d;
                if constexpr (traits<FMT>::linear)
                {
                    sfpi::dst_reg[PM + pidx(a, b, 0)] = m;
                }
            }
        }
        else if constexpr (FMT == MXFP4)
        {
            // Row 0 byte 2 * (TI % 2) + b: E8M0 of column b for tile TI of the pair.
            vUInt r0, r1, r2, r3;
            rep4<FMT>(0, a, r0, r1, r2, r3);
#pragma GCC unroll 2
            for (int b = 0; b < 2; b++)
            {
                sfpi::dst_reg[PS + pidx(a, b, 0)] = e8m0_half(bits(r0, 16 * (TI % 2) + 8 * b, 8));
            }
        }
        else if constexpr (FMT == NVFP4)
        {
            // Row 0 byte 2h + b: UE4M3 of column b, k-half h.
            vUInt r0, r1, r2, r3;
            rep4<FMT>(0, a, r0, r1, r2, r3);
#pragma GCC unroll 2
            for (int h = 0; h < 2; h++)
            {
#pragma GCC unroll 2
                for (int b = 0; b < 2; b++)
                {
                    sfpi::dst_reg[PS + pidx(a, b, h)] = ue4m3_half(bits(r0, 8 * (2 * h + b), 7));
                }
            }
        }
        else if constexpr (FMT == Q6_K)
        {
            // Row TI: int8 scales of sub-blocks 2 TI + h (byte 2h + b); field 0: d.
            vUInt r0, r1, r2, r3;
            rep4<FMT>(TI / 4, a, r0, r1, r2, r3);
            const vUInt sw = TI % 4 == 0 ? r0 : TI % 4 == 1 ? r1 : TI % 4 == 2 ? r2 : r3;
#pragma GCC unroll 2
            for (int b = 0; b < 2; b++)
            {
                const vFloat d = pf32<FMT>(0, b, a);
#pragma GCC unroll 2
                for (int h = 0; h < 2; h++)
                {
                    const vFloat s                    = d * (ufloat(bits(sw, 8 * (2 * h + b), 8) ^ 0x80u) + -128.0f);
                    sfpi::dst_reg[PS + pidx(a, b, h)] = s;
                    sfpi::dst_reg[PM + pidx(a, b, h)] = s * -32.0f;
                }
            }
        }
        else if constexpr ((FMT == Q4_K || FMT == Q5_K) && GGUF_K4_PIPE)
        {
#pragma GCC unroll 2
            for (int b = 0; b < 2; b++)
            {
                const int w     = K4 + k4_off<TI>() + 4 * (2 * a + b) + TI / 4;
                const vUInt sc = bits(ldu(w), 8 * (TI % 4), 6);
                const vUInt mn = bits(ldu(w + 2), 8 * (TI % 4), 6);
                const vFloat d = sfpi::dst_reg[pf32_idx<FMT>(0, b, a) + k4_off<TI>()];
                const vFloat m = sfpi::dst_reg[pf32_idx<FMT>(1, b, a) + k4_off<TI>()];
                sfpi::dst_reg[PS + pidx(a, b, 0)] = d * ufloat(sc);
                sfpi::dst_reg[PM + pidx(a, b, 0)] = -(m * ufloat(mn));
            }
        }
        else if constexpr (FMT == Q4_K || FMT == Q5_K)
        {
            // Rows 0..5: 12 scale bytes per column; fields 0 / 1: d / dmin.
            rep4_to<FMT>(0, a, 0);
            rep4_to<FMT>(1, a, 4);
            constexpr int j = TI;
#pragma GCC unroll 2
            for (int b = 0; b < 2; b++)
            {
                const int o = 12 * b;
                vUInt sc, mn;
                if constexpr (j < 4)
                {
                    sc = byte_bits(0, o + j, 0, 6);
                    mn = byte_bits(0, o + j + 4, 0, 6);
                }
                else
                {
                    sc = byte_bits(0, o + j + 4, 0, 4) | (byte_bits(0, o + j - 4, 6, 2) << 4);
                    mn = byte_bits(0, o + j + 4, 4, 4) | (byte_bits(0, o + j, 6, 2) << 4);
                }
                sfpi::dst_reg[PS + pidx(a, b, 0)] = pf32<FMT>(0, b, a) * ufloat(sc);
                sfpi::dst_reg[PM + pidx(a, b, 0)] = -(pf32<FMT>(1, b, a) * ufloat(mn));
            }
        }
        else if constexpr (FMT == Q3_K)
        {
            // Rows 4g + 2s + b (prepared tile-major), byte 2 (TI % 2) + h: the 6-bit scale 2 TI + h of tile
            // TI = 4g + 2s + TI % 2; field 0: d.
            vUInt r0, r1, r2, r3;
            rep4<FMT>(TI / 4, a, r0, r1, r2, r3);
            const vUInt w0 = TI / 2 % 2 ? r2 : r0;
            const vUInt w1 = TI / 2 % 2 ? r3 : r1;
#pragma GCC unroll 2
            for (int b = 0; b < 2; b++)
            {
                const vFloat d = pf32<FMT>(0, b, a);
#pragma GCC unroll 2
                for (int h = 0; h < 2; h++)
                {
                    const vFloat s = d * (ufloat(bits(b ? w1 : w0, 8 * (2 * (TI % 2) + h), 6)) + -32.0f);
                    sfpi::dst_reg[PS + pidx(a, b, h)] = s;
                    sfpi::dst_reg[PM + pidx(a, b, h)] = s * -4.0f;
                }
            }
        }
        else if constexpr (FMT == Q2_K)
        {
            // Row TI: bytes (sc | m << 4) of sub-blocks 2 TI + h at byte 2h + b; fields 0 / 1: d / dmin.
            vUInt r0, r1, r2, r3;
            rep4<FMT>(TI / 4, a, r0, r1, r2, r3);
            const vUInt sw = TI % 4 == 0 ? r0 : TI % 4 == 1 ? r1 : TI % 4 == 2 ? r2 : r3;
#pragma GCC unroll 2
            for (int b = 0; b < 2; b++)
            {
#pragma GCC unroll 2
                for (int h = 0; h < 2; h++)
                {
                    const int k                       = 8 * (2 * h + b);
                    sfpi::dst_reg[PS + pidx(a, b, h)] = pf32<FMT>(0, b, a) * ufloat(bits(sw, k, 4));
                    sfpi::dst_reg[PM + pidx(a, b, h)] = -(pf32<FMT>(1, b, a) * ufloat(bits(sw, k + 4, 4)));
                }
            }
        }
        else if constexpr (FMT == IQ4_XS && GGUF_IQ4X_PARAMS)
        {
            // Rows 0..2: 96-bit string of 6-bit scales, ls_j(column b) at bit 48b + 6j; field 0: d. The replicated
            // words stay in registers, and the two columns' chains interleave (no SFPMAD result used at once).
            vUInt r0, r1, r2, r3;
            rep4<FMT>(0, a, r0, r1, r2, r3);
            (void)r3;
            constexpr int B0 = 6 * TI, B1 = 48 + 6 * TI;
            constexpr int k0 = B0 / 32, s0 = B0 % 32, k1 = B1 / 32, s1 = B1 % 32;
            const vUInt w0 = k0 == 0 ? r0 : r1;
            const vUInt w1 = k1 == 1 ? r1 : r2;
            vUInt l0, l1;
            if constexpr (s0 <= 26)
            {
                l0 = bits(w0, s0, 6);
            }
            else
            {
                l0 = (w0 >> static_cast<unsigned>(s0)) | (bits(r1, 0, s0 - 26) << static_cast<unsigned>(32 - s0));
            }
            if constexpr (s1 <= 26)
            {
                l1 = bits(w1, s1, 6);
            }
            else
            {
                l1 = (w1 >> static_cast<unsigned>(s1)) | (bits(r2, 0, s1 - 26) << static_cast<unsigned>(32 - s1));
            }
            vFloat f0 = ufloat(l0);
            vFloat f1 = ufloat(l1);
            f0        = f0 + -32.0f;
            f1        = f1 + -32.0f;
            const vFloat d0 = pf32<FMT>(0, 0, a);
            const vFloat d1 = pf32<FMT>(0, 1, a);
            f0 = d0 * f0;
            f1 = d1 * f1;
            sfpi::dst_reg[PS + pidx(a, 0, 0)] = f0;
            sfpi::dst_reg[PS + pidx(a, 1, 0)] = f1;
        }
        else if constexpr (FMT == IQ4_XS)
        {
            // Rows 0..2: 96-bit string of 6-bit scales, ls_j(column b) at bit 48b + 6j; field 0: d.
            rep4_to<FMT>(0, a, 0);
#pragma GCC unroll 2
            for (int b = 0; b < 2; b++)
            {
                constexpr int dummy = 0;
                (void)dummy;
                const int B = 48 * b + 6 * TI;
                const int k = B / 32;
                const int s = B % 32;
                vUInt ls;
                if (s <= 26)
                {
                    ls = bits(ldu(k), s, 6);
                }
                else
                {
                    ls = (ldu(k) >> static_cast<unsigned>(s)) |
                         (bits(ldu(k + 1), 0, s - 26) << static_cast<unsigned>(32 - s));
                }
                sfpi::dst_reg[PS + pidx(a, b, 0)] = pf32<FMT>(0, b, a) * (ufloat(ls) + -32.0f);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Phase 2: codes. A linear format's code is a B = lo + hi bit field (Q6_K: lo | hi << 4) in the tile's B code
// word-vectors (pair pages: tile CP's from word-vector B CP). Stream position k is row o = mrow(k), with
// (a, h, i) = (k / 16, k / 8 % 2, k % 8) and o = 16 h + 8 a + i; mrow is its own inverse. When B divides 32, row o is
// field o % F of word o / F (F = 32 / B fields a word). Otherwise stream position k < F B is field k % F of word k / F,
// and the last two rows take the words' top 32 - F B = 2 bits: bit j of the string (word 0 bits 30, 31, word 1 bits
// 30, 31, ..) is bit j % B of stream position F B + j / B.

template <int FMT>
struct mfield
{
    static constexpr int B     = traits<FMT>::lo + traits<FMT>::hi;
    static constexpr int F     = 32 / B;
    static constexpr int clean = 32 % B == 0 ? 32 : F * B; // stream positions with their field in one word
};

constexpr int mrow(const int k)
{
    return 16 * (k / 8 % 2) + 8 * (k / 16) + k % 8;
}

template <int FMT, int CP>
constexpr int mbase()
{
    return traits<FMT>::pair ? CP * mfield<FMT>::B : 0;
}

template <int FMT, int CP>
constexpr int mword(const int k)
{
    using M = mfield<FMT>;
    return mbase<FMT, CP>() + (32 % M::B == 0 ? mrow(k) / M::F : k / M::F);
}

template <int FMT>
constexpr int mlsb(const int k)
{
    using M = mfield<FMT>;
    return M::B * (32 % M::B == 0 ? mrow(k) % M::F : k % M::F);
}

// Field f (LO bits wide) of word w, as an unsigned value: two shifts, one for the top field (no mask constant).
template <int LO>
sfpi_inline vUInt field(const vUInt w, const int f)
{
    constexpr int per = 32 / LO;
    if (f == per - 1)
    {
        return w >> static_cast<unsigned>(32 - LO);
    }
    return (w << static_cast<unsigned>(32 - LO - LO * f)) >> static_cast<unsigned>(32 - LO);
}

// Code of row o, unsigned; w is the row's word when B divides 32. Q8_0: offset binary (M = -128 S) through
// programmable constant 1 = 0x80.
template <int FMT, int CP>
sfpi_inline vUInt code_of(const int o, const vUInt w)
{
    using M     = mfield<FMT>;
    const int k = mrow(o);
    vUInt q;
    if (32 % M::B == 0)
    {
        q = field<M::B>(w, o % M::F);
    }
    else if (k < M::clean)
    {
        q = bits(ldu(CO + mword<FMT, CP>(k)), mlsb<FMT>(k), M::B);
    }
    else
    {
        const int j0 = M::B * (k - M::clean);
        q            = 0;
#pragma GCC unroll 4
        for (int j = j0; j < j0 + M::B; j = j / 2 * 2 + 2)
        {
            const int n       = (j / 2 * 2 + 2 < j0 + M::B ? j / 2 * 2 + 2 : j0 + M::B) - j;
            const vUInt piece = bits(ldu(CO + mbase<FMT, CP>() + j / 2), M::F * M::B + j % 2, n);
            q                 = q | (j == j0 ? piece : piece << static_cast<unsigned>(j - j0));
        }
    }
    if constexpr (FMT == Q8_0)
    {
        q = q ^ sfpi::as<vUInt>(sfpi::vConstIntPrgm1);
    }
    return q;
}

// IQ4_NL value table: round(P4(q)) with P4 = minimax fit whose constant term is the integer -127 (max error 0.4397,
// exact for q = 0..15 under fp32 Horner, fused or not). The constant term is folded into the rounding constant
// 1.5 * 2^23, which keeps it exact; c4..c2 live in the three programmable constant registers (set in iq4_init).
constexpr float IQ4_C4 = 0.0014480184763669968f;
constexpr float IQ4_C3 = 0.03627324849367142f;
constexpr float IQ4_C2 = -1.4385637044906616f;
constexpr float IQ4_C1 = 24.500598907470703f;
constexpr float IQ4_C0R = 12582785.0f; // -127 + 1.5 * 2^23

sfpi_inline void iq4_init()
{
    sfpi::vConstFloatPrgm0 = IQ4_C4;
    sfpi::vConstFloatPrgm1 = IQ4_C3;
    sfpi::vConstFloatPrgm2 = IQ4_C2;
}

// E2M1 magnitudes kv = {0, 1, 2, 3, 4, 6, 8, 12} (doubled values) as nibbles, kv(e) at bits 28 - 4e .. 31 - 4e, so
// that shifting left by 4e brings it to the top nibble.
constexpr unsigned E2M1_TABLE = 0x0123468Cu;

sfpi_inline void e2m1_init()
{
    sfpi::vConstIntPrgm0 = static_cast<int>(E2M1_TABLE);
    sfpi::vConstIntPrgm1 = 0x1C;
}

// E2M1 code in field f of w (sign in the field's bit 3): +-kv as fp32.
sfpi_inline vFloat e2m1_value(const vUInt w, const int f)
{
    // 4 * (code & 7); the mask (programmable constant 1) drops the neighbouring field's bits.
    const vUInt e4 = (f == 0 ? w << 2u : w >> static_cast<unsigned>(4 * f - 2)) & sfpi::as<vUInt>(sfpi::vConstIntPrgm1);
    vUInt t        = sfpi::as<vUInt>(sfpi::vConstIntPrgm0);
    t              = t << e4;
    const vFloat m = ufloat(t >> 28u);
    const vInt sgn = sfpi::as<vInt>(f == 7 ? w : w << static_cast<unsigned>(28 - 4 * f));
    return sfpi::copysgn(m, sgn);
}

#ifndef GGUF_INT8_CODES
#define GGUF_INT8_CODES 0 // timing only (int8 route): linear formats write their codes, not q * S + M
#endif

template <int FMT, int CP>
sfpi_inline void body()
{
    using T = traits<FMT>;
    if constexpr (GGUF_INT8_CODES)
    {
        sfpi::vConstIntPrgm2 = 16 << 16; // exponent field of integer 8, upper half
    }
    if constexpr (FMT == Q8_0)
    {
        sfpi::vConstIntPrgm1 = 0x80;
    }
    vFloat c1  = 0.0f;
    vFloat c0r = 0.0f;
    if constexpr (FMT == IQ4_NL || FMT == IQ4_XS)
    {
        c1  = IQ4_C1;
        c0r = IQ4_C0R;
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
#pragma GCC unroll 2
        for (int h = 0; h < 2; h++)
        {
            // When B divides 32, the 8 outputs of (a, h) read one word (two for Q8_0).
            using MF     = mfield<FMT>;
            const int o0 = 16 * h + 8 * a;
            vUInt l0, l1;
            if constexpr (32 % MF::B == 0)
            {
                l0 = ldu(CO + mbase<FMT, CP>() + o0 / MF::F);
                l1 = MF::B == 8 ? ldu(CO + mbase<FMT, CP>() + (o0 + 4) / MF::F) : l0;
            }
#pragma GCC unroll 2
            for (int b = 0; b < 2; b++)
            {
                const int pi   = pidx(a, b, T::has_h ? h : 0);
                const vFloat S = sfpi::dst_reg[PS + pi];
                vFloat M       = 0.0f;
                if constexpr (T::linear)
                {
                    M = sfpi::dst_reg[PM + pi];
                }
// Two outputs per step, interleaved: SFPMAD results are consumed two instructions later instead of at once.
#pragma GCC unroll 2
                for (int s = 0; s < 4; s += 2)
                {
                    const int oa = o0 + 2 * s + b;
                    const int ob = oa + 2;
                    if constexpr (T::linear && GGUF_INT8_CODES)
                    {
                        // Unsigned code q as integer 8 in the upper half of the DEST word (SrcA Int8 via MOVD2A).
                        const vUInt ca    = code_of<FMT, CP>(oa, s < 2 ? l0 : l1);
                        const vUInt cb    = code_of<FMT, CP>(ob, s < 2 ? l0 : l1);
                        const vUInt e     = sfpi::as<vUInt>(sfpi::vConstIntPrgm2);
                        sfpi::dst_reg[oa].mode<sfpi::DataLayout::HI16>() = (ca << 21u) | e;
                        sfpi::dst_reg[ob].mode<sfpi::DataLayout::HI16>() = (cb << 21u) | e;
                    }
                    else if constexpr (T::linear)
                    {
                        const vFloat xa  = ufloat(code_of<FMT, CP>(oa, s < 2 ? l0 : l1));
                        const vFloat xb  = ufloat(code_of<FMT, CP>(ob, s < 2 ? l0 : l1));
                        const vFloat va  = xa * S + M;
                        const vFloat vb  = xb * S + M;
                        sfpi::dst_reg[oa] = va;
                        sfpi::dst_reg[ob] = vb;
                    }
                    else if constexpr (FMT == IQ4_NL || FMT == IQ4_XS)
                    {
                        const vFloat xa = ufloat(field<4>(l0, oa % 8));
                        const vFloat xb = ufloat(field<4>(l0, ob % 8));
                        vFloat pa       = xa * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
                        vFloat pb       = xb * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
                        pa              = pa * xa + sfpi::vConstFloatPrgm2;
                        pb              = pb * xb + sfpi::vConstFloatPrgm2;
                        pa              = pa * xa + c1;
                        pb              = pb * xb + c1;
                        pa              = pa * xa + c0r;
                        pb              = pb * xb + c0r;
                        pa              = pa + -12582912.0f;
                        pb              = pb + -12582912.0f;
                        // Both products before either store: a store right after its SFPMUL stalls a cycle.
                        const vFloat ra   = pa * S;
                        const vFloat rb   = pb * S;
                        sfpi::dst_reg[oa] = ra;
                        sfpi::dst_reg[ob] = rb;
                    }
                    else
                    {
                        const vFloat va  = e2m1_value(l0, oa % 8);
                        const vFloat vb  = e2m1_value(l0, ob % 8);
                        sfpi::dst_reg[oa] = va * S;
                        sfpi::dst_reg[ob] = vb * S;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// body() of the linear formats through SFPLOADMACRO: per output, a macro on the output's row schedules q >> (32 - B),
// its conversion to fp32, S q + M into LReg16 and that store, while the regular instruction after it moves the field to
// the top of its code word. The same arithmetic as body(). The issue stream is planned at compile time (make_mplan):
// three slots per output, the third without a Simple instruction, where the Round shift runs (a Simple and a Round
// instruction in one cycle must not both write LRegs 0..7). Code-word and S / M loads go into third slots once their
// register is free and before their first reader, into extra slots where no third slot is left. v alternates L0 / L1,
// code words L3 / L2 (one per load), S / M of column half b sit in L4 / L5 (b = 0) and L6 / L7 (b = 1). Q8_0 keeps
// body() (slower through the macros); Q4_0, Q4_1 and Q4_K keep a hand schedule of the same stream (body_macro_q4).

template <int FMT>
#ifdef DISABLE_SFPLOADMACRO
constexpr bool macro_body = false;
#else
constexpr bool macro_body = traits<FMT>::linear && FMT != TQ1_0 && FMT != Q8_0;
#endif

template <int FMT>
#ifdef DISABLE_SFPLOADMACRO
constexpr bool macro_iq4 = false;
#else
constexpr bool macro_iq4 = FMT == IQ4_NL || FMT == IQ4_XS;
#endif

constexpr unsigned LOAD_NONE      = 11; // SFPLOAD MOD0_FMT_ZERO: the macro's load only sets the row
constexpr unsigned SHIFT_IMM_OF_C = 5;  // SFPSHFT: VD = LReg[VC] shifted by the immediate

// IQ4 level polynomial (body_macro_iq4).
constexpr std::uint32_t IQ4M_C4  = 0x3ACFE2C4;
constexpr std::uint32_t IQ4M_C3  = 0x3CFEA8FD;
constexpr std::uint32_t IQ4M_C2  = 0xBFAF9B4E;
constexpr std::uint32_t IQ4M_C1  = 0x41C16401;
constexpr std::uint32_t IQ4M_C0K = 0xC4CFD224; // c0 - 1536
constexpr std::uint32_t IQ4M_NEG_K = 0x44C0;   // 1536, bf16

template <int REG, std::uint32_t BITS>
sfpi_inline void lreg_bits()
{
    TTI_SFPLOADI(REG, sfpi::SFPLOADI_MOD0_LOWER, BITS & 0xFFFF);
    TTI_SFPLOADI(REG, sfpi::SFPLOADI_MOD0_UPPER, BITS >> 16);
}

// Templates: 0 = x >> (32 - B) (amount in LReg14), 1 = int to fp32, 2 / 3 = S x + M with S, M in L4, L5 / L6, L7.
// Macro b (column half b): the shift, cast, MAD (into LReg16) and store of LReg16 run 1, 2, 3 and 5 instructions on.
// MXFP4 / NVFP4 through SFPLOADMACRO (body_macro_fp4).
template <int FMT>
#ifdef DISABLE_SFPLOADMACRO
constexpr bool fp4_macro_body = false;
#else
constexpr bool fp4_macro_body = FMT == MXFP4 || FMT == NVFP4;
#endif

// Templates: 0 = E2M1_TABLE (LReg12) << x, 1 = x with the sign of S (LReg4) replaced by z's, 2 / 3 = L0 / L1 times z.
// Macro 0 (v): the table shift 2 instructions on. Macro 1 / 2 (z, v = L0 / L1): the sign 4 on, the product into
// LReg16 5 on, its store 7 on.
template <int FMT>
inline void macro_init_fp4()
{
    TTI_SFPSHFT2(12, 0, 12, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
    TTI_SFPSETSGN(0, 4, 13, 0);
    TTI_SFPMAD(0, 0, 9, 14, sfpi::SFPMAD_MOD1_OFFSET_NONE);
    TTI_SFPMAD(1, 0, 9, 15, sfpi::SFPMAD_MOD1_OFFSET_NONE);
    constexpr std::uint32_t table = (1 << 3) | 4;
    constexpr std::uint32_t sign  = 0x80 | (3 << 3) | 5;
    constexpr std::uint32_t mul0  = 0xC0 | (4 << 3) | 6;
    constexpr std::uint32_t store = 0x40 | (6 << 3) | 3;
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, table);
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mul0 << 8) | sign);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, store << 8);
    TTI_SFPCONFIG(0, 5, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, ((mul0 + 1) << 8) | sign);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, store << 8);
    TTI_SFPCONFIG(0, 6, 0);
    TTI_SFPCONFIG(0xF00, 8, sfpi::SFPCONFIG_MOD1_ARG_IMM);
    TTI_SFPNOP;
}

template <int FMT>
inline void macro_init()
{
    if constexpr (fp4_macro_body<FMT>)
    {
        macro_init_fp4<FMT>();
    }
    if constexpr (macro_body<FMT>)
    {
        sfpi::vConstIntPrgm2 = mfield<FMT>::B - 32;
        TTI_SFPSHFT2(0, 14, 12, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
        TTI_SFPCAST(0, 13, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPMAD(4, 0, 5, 14, sfpi::SFPMAD_MOD1_OFFSET_NONE);
        TTI_SFPMAD(6, 0, 7, 15, sfpi::SFPMAD_MOD1_OFFSET_NONE);
        constexpr std::uint32_t simple = (2 << 3) | 5;
        constexpr std::uint32_t round  = 0x80 | (1 << 3) | 4;
        constexpr std::uint32_t store  = 0x40 | (5 << 3) | 3;
        constexpr std::uint32_t mad0   = 0xC0 | (3 << 3) | 6;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad0 << 8) | simple);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store << 8) | round);
        TTI_SFPCONFIG(0, 4, 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, ((mad0 + 1) << 8) | simple);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store << 8) | round);
        TTI_SFPCONFIG(0, 5, 0);
        TTI_SFPCONFIG(0xF00, 8, sfpi::SFPCONFIG_MOD1_ARG_IMM); // stores as sfpi's; delays count instructions
        TTI_SFPNOP;
    }
    else if constexpr (macro_iq4<FMT>)
    {
        // Templates (body_macro_iq4): 0 = v >> 28 (amount in L7), 1 = int to fp32, 2 = TF32 round to nearest,
        // 3 = S u + M (L5, L6). Macro 0: shift and cast 2 and 3 instructions on; macro 1: round, MAD (into LReg16)
        // and store of LReg16 4, 5 and 7 instructions on.
        TTI_SFPSHFT2(0, 7, 12, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
        TTI_SFPCAST(0, 13, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, 9, 0, 14, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16A);
        TTI_SFPMAD(5, 0, 6, 15, sfpi::SFPMAD_MOD1_OFFSET_NONE);
        constexpr std::uint32_t cast  = (2 << 3) | 5;
        constexpr std::uint32_t shift = 0x80 | (1 << 3) | 4;
        constexpr std::uint32_t mad   = 0xC0 | (4 << 3) | 7;
        constexpr std::uint32_t round = (3 << 3) | 6;
        constexpr std::uint32_t store = 0x40 | (6 << 3) | 3;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, cast);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, shift);
        TTI_SFPCONFIG(0, 4, 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, mad << 8);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store << 8) | round);
        TTI_SFPCONFIG(0, 5, 0);
        TTI_SFPCONFIG(0xF00, 8, sfpi::SFPCONFIG_MOD1_ARG_IMM);
        // c3, c2 for the whole kernel: no other SFPU code between IQ4 tiles writes L13 or L14. c0K (L7), c1 and c4
        // (L11, L12) are set again per tile (body_macro_iq4; IQ4_NL's params set L12); L11 then gets back sfpi's -1.0.
        lreg_bits<0, IQ4M_C3>();
        TTI_SFPCONFIG(0, 13, 0);
        lreg_bits<0, IQ4M_C2>();
        TTI_SFPCONFIG(0, 14, 0);
        lreg_bits<7, IQ4M_C0K>();
        TTI_SFPNOP;
    }
}

enum : int
{
    MS_NOP,
    MS_MACRO, // macro x (column half), v = y, row z
    MS_SHIFT, // v x = word register y << z
    MS_LOAD,  // register x, SFPLOAD mode y, row z
};

enum : int
{
    MT_WORD,
    MT_PARAM,
};

enum : int
{
    MA_NONE,
    MA_SHIFT, // stream position dep's shift has run
    MA_MAD,   // stream position dep's MAD has run
};

struct mslot
{
    int kind, x, y, z; // MACRO: column half, v, row; SHIFT: v, word register, left shift; LOAD: register, mode, row
};

struct mtask
{
    int kind, k, reg, row, after, dep, late, done;
};

constexpr int MSLOTS = 144;

struct mplan
{
    mslot s[MSLOTS];
    int n;
};

// Task x may run in slot t: its register is free.
constexpr bool mready(const mtask& x, const int* T, const int t)
{
    switch (x.after)
    {
        case MA_SHIFT:
            return T[x.dep] >= 0 && t > T[x.dep] + 1;
        case MA_MAD:
            return T[x.dep] >= 0 && t > T[x.dep] + 4;
        default:
            return true;
    }
}

// Last slot task x may take if stream position knext's macro issues in slot tnext and every later one 3 slots on:
// before its position's macro, or for the second S / M load up to that position's third slot.
constexpr int mdeadline(const mtask& x, const int tnext, const int knext)
{
    return tnext + 3 * (x.k - knext) + (x.late ? 2 : -1);
}

// The ready task with the earliest deadline (S / M loads first on ties, else in creation order); -1 if none.
constexpr int mpick(const mtask* tk, const int nt, const int* T, const int t, const int knext)
{
    int best = -1;
    for (int i = 0; i < nt; i++)
    {
        if (tk[i].done >= 0 || !mready(tk[i], T, t))
        {
            continue;
        }
        if (best < 0)
        {
            best = i;
            continue;
        }
        const int d  = mdeadline(tk[i], t + 1, knext);
        const int db = mdeadline(tk[best], t + 1, knext);
        if (d < db || (d == db && tk[i].kind == MT_PARAM && tk[best].kind != MT_PARAM))
        {
            best = i;
        }
    }
    return best;
}

template <int FMT, int CP>
constexpr mplan make_mplan()
{
    using M = mfield<FMT>;
    mplan p{};
    mtask tk[48]{};
    int nt = 0;
    int wreg[32]{};
    // Code words, one load per change of word, alternating L3 / L2.
    for (int k = 0, r = 2; k < M::clean; k++)
    {
        if (k == 0 || mword<FMT, CP>(k) != mword<FMT, CP>(k - 1))
        {
            r       = 5 - r;
            int dep = -1;
            for (int j = 0; j < k; j++)
            {
                dep = wreg[j] == r ? j : dep;
            }
            tk[nt++] = {MT_WORD, k, r, CO + mword<FMT, CP>(k), dep < 0 ? MA_NONE : MA_SHIFT, dep, 0, -1};
        }
        wreg[k] = r;
    }
    // S, M of column half b = k % 2 whenever its scale group (a, h) changes.
    for (int k = 0, last[2] = {-1, -1}, group[2] = {-1, -1}; k < M::clean; k++)
    {
        const int b = k % 2, a = k / 16, h = traits<FMT>::has_h ? k / 8 % 2 : 0;
        if (group[b] != 2 * a + h)
        {
            const int after = last[b] < 0 ? MA_NONE : MA_MAD;
            tk[nt++]        = {MT_PARAM, k, 4 + 2 * b, PS + pidx(a, b, h), after, last[b], 0, -1};
            tk[nt++]        = {MT_PARAM, k, 5 + 2 * b, PM + pidx(a, b, h), after, last[b], 1, -1};
        }
        last[b]  = k;
        group[b] = 2 * a + h;
    }
    int T[32]{};
    for (int k = 0; k < 32; k++)
    {
        T[k] = -1;
    }
    const auto issue = [&](const int i)
    {
        if (i < 0)
        {
            p.s[p.n++] = {MS_NOP, 0, 0, 0};
            return;
        }
        tk[i].done = p.n;
        const int mode = tk[i].kind == MT_WORD ? sfpi::SFPLOAD_MOD0_FMT_INT32 : sfpi::SFPLOAD_MOD0_FMT_SRCB;
        p.s[p.n++]     = {MS_LOAD, tk[i].reg, mode, tk[i].row};
    };
    for (int k = 0; k < M::clean; k++)
    {
        // Extra slots until every task of position k but its second S / M loads has run.
        for (;;)
        {
            bool due = false;
            for (int i = 0; i < nt; i++)
            {
                due = due || (tk[i].done < 0 && tk[i].k <= k && !tk[i].late);
            }
            if (!due)
            {
                break;
            }
            issue(mpick(tk, nt, T, p.n, k));
        }
        T[k]       = p.n;
        p.s[p.n++] = {MS_MACRO, k % 2, k % 2, mrow(k)};
        p.s[p.n++] = {MS_SHIFT, k % 2, wreg[k], 32 - M::B - mlsb<FMT>(k)};
        issue(mpick(tk, nt, T, p.n, k + 1));
    }
    for (int i = 0; i < 4; i++)
    {
        p.s[p.n++] = {MS_NOP, 0, 0, 0};
    }
    return p;
}

template <int FMT, int CP>
constexpr mplan mplan_v = make_mplan<FMT, CP>();

template <int FMT, int CP, int I>
sfpi_inline void mslot_issue()
{
    constexpr mslot s = mplan_v<FMT, CP>.s[I];
    if constexpr (s.kind == MS_MACRO)
    {
        TTI_SFPLOADMACRO((s.x << 2) | s.y, LOAD_NONE, ADDR_MOD_7, 2 * s.z);
    }
    else if constexpr (s.kind == MS_SHIFT)
    {
        TTI_SFPSHFT(s.z, s.y, s.x, SHIFT_IMM_OF_C);
    }
    else if constexpr (s.kind == MS_LOAD)
    {
        TTI_SFPLOAD(s.x, s.y, ADDR_MOD_7, 2 * s.z);
    }
    else
    {
        TTI_SFPNOP;
    }
}

template <int FMT, int CP, int... I>
sfpi_inline void mslots_issue(std::integer_sequence<int, I...>)
{
    (mslot_issue<FMT, CP, I>(), ...);
}

#ifndef GGUF_FMT_PHASE
#define GGUF_FMT_PHASE 0 // timing only: 1 = params alone, 2 = body alone (reads stale S / M)
#endif
#ifndef GGUF_FMT_EXTRA
// Timing only: 1 / 2 = params / body twice (same result), so a compute-bound run grows by its cost.
#define GGUF_FMT_EXTRA 0
#endif
#ifndef GGUF_K4_REGS
#define GGUF_K4_REGS 1 // Q4_K (GGUF_K4_PIPE): params leave a = 0's S / M in L4..L7 for the body (0: through DEST)
#endif

template <int FMT>
constexpr bool k4_regs = GGUF_K4_REGS && FMT == Q4_K && GGUF_K4_PIPE && macro_body<FMT> && GGUF_FMT_PHASE == 0 &&
                         GGUF_FMT_EXTRA == 0;

// k4_regs: params<Q4_K, TI>'s ops (same operands) in a fixed register plan. Column (a, b): the 6-bit scale / min of
// byte TI % 4 of words w, w + 2 (two shifts), cast, S = d sc, M = (-m) mn. a = 0 first: codes in L0..L3, d / m into
// L4 + 2b, L5 + 2b, which keep S / M for body_macro_q4<true> (in place of its first four loads). Then a = 1 in
// L0..L3, stored. The body's first macro starts six instructions after the last SFPMUL, as after params(): with
// four, two of three p150b dies decoded wrong tiles (five passed).
template <int TI>
sfpi_inline void k4_ld(const unsigned r, const int a, const int b, const int v)
{
    TTI_SFPLOAD(r, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, 2 * (K4 + k4_off<TI>() + 4 * (2 * a + b) + TI / 4 + 2 * v));
}

template <int TI>
sfpi_inline void k4_ldf(const unsigned r, const int a, const int b, const int F)
{
    TTI_SFPLOAD(r, 0, ADDR_MOD_7, 2 * (pf32_idx<Q4_K>(F, b, a) + k4_off<TI>()));
}

template <int TI>
sfpi_inline void k4_codes(const unsigned r0, const unsigned n)
{
    constexpr unsigned shl = 26 - 8 * (TI % 4), shr = static_cast<unsigned>(-26) & 0xFFFu;
#pragma GCC unroll 4
    for (unsigned r = r0; r < r0 + n; r++)
    {
        TTI_SFPSHFT(shl, r, r, SHIFT_IMM_OF_C);
    }
#pragma GCC unroll 4
    for (unsigned r = r0; r < r0 + n; r++)
    {
        TTI_SFPSHFT(shr, r, r, SHIFT_IMM_OF_C);
    }
#pragma GCC unroll 4
    for (unsigned r = r0; r < r0 + n; r++)
    {
        TTI_SFPCAST(r, r, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
    }
}

template <int TI>
sfpi_inline void k4_params_regs()
{
    // a = 0.
#pragma GCC unroll 2
    for (int b = 0; b < 2; b++)
    {
        k4_ld<TI>(2 * b, 0, b, 0);
        k4_ld<TI>(2 * b + 1, 0, b, 1);
    }
    k4_codes<TI>(0, 4);
#pragma GCC unroll 2
    for (int b = 0; b < 2; b++)
    {
        k4_ldf<TI>(4 + 2 * b, 0, b, 0);
        k4_ldf<TI>(5 + 2 * b, 0, b, 1);
    }
#pragma GCC unroll 2
    for (unsigned b = 0; b < 2; b++)
    {
        TTI_SFPMUL(4 + 2 * b, 2 * b, 9, 4 + 2 * b, 0);
        TTI_SFPMUL(5 + 2 * b, 2 * b + 1, 9, 5 + 2 * b, 1);
    }
    // a = 1, b = 0 in L0, L1 (d / m in L2, L3). b = 1's codes in L2, L3, its d and m in turn in L0 (freed by b = 0's
    // S store); three stores and two NOPs after the last SFPMUL.
    k4_ld<TI>(0, 1, 0, 0);
    k4_ld<TI>(1, 1, 0, 1);
    k4_codes<TI>(0, 2);
    k4_ldf<TI>(2, 1, 0, 0);
    k4_ldf<TI>(3, 1, 0, 1);
    TTI_SFPMUL(2, 0, 9, 0, 0);
    TTI_SFPMUL(3, 1, 9, 1, 1);
    k4_ld<TI>(2, 1, 1, 0);
    k4_ld<TI>(3, 1, 1, 1);
    constexpr unsigned shl = 26 - 8 * (TI % 4), shr = static_cast<unsigned>(-26) & 0xFFFu;
    TTI_SFPSHFT(shl, 2, 2, SHIFT_IMM_OF_C);
    TTI_SFPSHFT(shl, 3, 3, SHIFT_IMM_OF_C);
    TTI_SFPSTORE(0, 0, ADDR_MOD_7, 2 * (PS + pidx(1, 0, 0)));
    TTI_SFPSHFT(shr, 2, 2, SHIFT_IMM_OF_C);
    TTI_SFPSHFT(shr, 3, 3, SHIFT_IMM_OF_C);
    k4_ldf<TI>(0, 1, 1, 0);
    TTI_SFPCAST(2, 2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
    TTI_SFPMUL(0, 2, 9, 2, 0);
    k4_ldf<TI>(0, 1, 1, 1);
    TTI_SFPCAST(3, 3, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
    TTI_SFPMUL(0, 3, 9, 3, 1);
    TTI_SFPSTORE(1, 0, ADDR_MOD_7, 2 * (PM + pidx(1, 0, 0)));
    TTI_SFPSTORE(2, 0, ADDR_MOD_7, 2 * (PS + pidx(1, 1, 0)));
    TTI_SFPSTORE(3, 0, ADDR_MOD_7, 2 * (PM + pidx(1, 1, 0)));
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// Q4_0, Q4_1, Q4_K: a hand schedule of the same stream (fewer cycles than the planned one for these). Output
// field i of code word 2h + a (L3) through macro i % 2 with L0..L2 in turn. Each output takes three slots:
// the macro, the shift and one without a Simple instruction, where its round-unit shift runs (a Simple and a Round
// instruction in one cycle must not both write LRegs 0..7); that slot loads the next code word or S, M when due.
// S, M of the next a load once the MADs reading the old ones have run; the last store runs before the body returns.
// IN_REGS: a = 0's S / M are already in L4..L7 (k4_params_regs).
template <bool IN_REGS = false>
sfpi_inline void body_macro_q4()
{
    TTI_SFPLOAD(3, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, 2 * CO);
    if constexpr (!IN_REGS)
    {
        TTI_SFPLOAD(4, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * (PS + pidx(0, 0, 0)));
        TTI_SFPLOAD(5, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * (PM + pidx(0, 0, 0)));
        TTI_SFPLOAD(6, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * (PS + pidx(0, 1, 0)));
        TTI_SFPLOAD(7, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * (PM + pidx(0, 1, 0)));
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
#pragma GCC unroll 2
        for (int h = 0; h < 2; h++)
        {
#pragma GCC unroll 8
            for (int i = 0; i < 8; i++)
            {
                const int v = (16 * a + 8 * h + i) % 3;
                TTI_SFPLOADMACRO(((i % 2) << 2) | v, LOAD_NONE, ADDR_MOD_7, 2 * (16 * h + 8 * a + i));
                TTI_SFPSHFT(28 - 4 * i, 3, v, SHIFT_IMM_OF_C);
                if (i == 7 && (h == 0 || a == 0))
                {
                    TTI_SFPLOAD(3, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, 2 * (CO + (h == 0 ? 2 + a : 1)));
                }
                else if (a == 1 && h == 0 && i < 2)
                {
                    TTI_SFPLOAD(
                        6 + i, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * ((i == 0 ? PS : PM) + pidx(1, 1, 0)));
                }
                else
                {
                    TTI_SFPNOP;
                }
            }
            if (a == 0 && h == 1)
            {
                TTI_SFPLOAD(4, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * (PS + pidx(1, 0, 0)));
                TTI_SFPLOAD(5, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * (PM + pidx(1, 0, 0)));
            }
        }
    }
#pragma GCC unroll 4
    for (int n = 0; n < 4; n++)
    {
        TTI_SFPNOP;
    }
}

// MXFP4 / NVFP4: body()'s arithmetic, copysgn(kv, s) S + 0 as kv (+-S) + 0 (equal bits, also for zeros). Groups
// (a, h, b) of four outputs o = 16h + 8a + 2j + b read nibbles i = 2j + b of code word 2h + a, masked to their parity
// (x, L3) so that x >> (4i - 2) is 4 code3 below zero bits: the table shift amount. Per output six instructions: macro
// 0 on v (table shift), x >> (4i - 2) into v, macro 1 / 2 on z (sign, product, store), v >> 28, x << (28 - 4i) into z
// (the sign at bit 31), the cast of v. Between groups: the code word, its mask, S (L4), after the last reads of x / S.
template <int FMT>
sfpi_inline void body_macro_fp4()
{
    sfpi::vConstIntPrgm0 = static_cast<int>(E2M1_TABLE);
    sfpi::vConstIntPrgm1 = 0x0F0F0F0F;
    sfpi::vConstIntPrgm2 = static_cast<int>(0xF0F0F0F0u);
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
#pragma GCC unroll 2
        for (int h = 0; h < 2; h++)
        {
#pragma GCC unroll 2
            for (int b = 0; b < 2; b++)
            {
                TTI_SFPLOAD(3, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, 2 * (CO + 2 * h + a));
                TTI_SFPAND(0, 13 + b, 3, 0);
                TTI_SFPLOAD(
                    4, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * (PS + pidx(a, b, traits<FMT>::has_h ? h : 0)));
#pragma GCC unroll 4
                for (int j = 0; j < 4; j++)
                {
                    const int i = 2 * j + b;
                    const int o = 16 * h + 8 * a + i;
                    const int v = j % 2;
                    TTI_SFPLOADMACRO(v, LOAD_NONE, ADDR_MOD_7, 2 * o);
                    TTI_SFPSHFT((2 - 4 * i) & 0xFFF, 3, v, SHIFT_IMM_OF_C);
                    TTI_SFPLOADMACRO(((1 + v) << 2) | 2, LOAD_NONE, ADDR_MOD_7, 2 * o);
                    TTI_SFPSHFT(-28 & 0xFFF, v, v, SHIFT_IMM_OF_C);
                    TTI_SFPSHFT(28 - 4 * i, 3, 2, SHIFT_IMM_OF_C);
                    TTI_SFPCAST(v, v, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
                }
            }
        }
    }
#pragma GCC unroll 5
    for (int n = 0; n < 5; n++)
    {
        TTI_SFPNOP;
    }
}

// The split rows (B not dividing 32) through body()'s arithmetic, then the planned stream.
template <int FMT, int CP>
sfpi_inline void body_macro_plan()
{
    using M = mfield<FMT>;
#pragma GCC unroll 2
    for (int k = M::clean; k < 32; k++)
    {
        const int o       = mrow(k);
        const int pi      = pidx(o / 8 % 2, o % 2, traits<FMT>::has_h ? o / 16 : 0);
        const vFloat x    = ufloat(code_of<FMT, CP>(o, vUInt(0)));
        sfpi::dst_reg[o] = x * sfpi::dst_reg[PS + pi] + sfpi::dst_reg[PM + pi];
    }
    mslots_issue<FMT, CP>(std::make_integer_sequence<int, mplan_v<FMT, CP>.n>{});
}

template <int FMT, int CP>
sfpi_inline void body_macro()
{
    if constexpr (FMT == Q4_0 || FMT == Q4_1 || FMT == Q4_K)
    {
        body_macro_q4<k4_regs<FMT>>();
    }
    else
    {
        body_macro_plan<FMT, CP>();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// IQ4_NL / IQ4_XS through SFPLOADMACRO. The level is a degree-4 polynomial of q (minimax, max error 0.433) whose
// constant term carries K = -1536, so a TF32 round to nearest gives kv + K exactly, and S (kv + K) + M with M = -K S
// rounds once to kv S, as body() does. Stream position k (macro_init: templates and macros):
//   7k     macro 0 on v = L[k % 2] loads the code word; v >> 28 and the cast run 2 and 3 instructions on
//   7k + 1 v <<= 28 - 4i
//   7k + 4, 6, 9 Horner into t = L[3 + k % 2] (c4, c3, c2, c1 in L12, L13, L14, L11)
//   7k + 10 macro 1 on L2 (loads zero, output row); 7k + 12 L2 = t v + c0K (L7); the round, S L2 + M into LReg16
//   and its store run at 7k + 14, 15 and 17.
// Outputs go by scale group (a, b), b = i % 2. S, M (L5, L6) reload right after the group's last MAD, where only the
// first two macro ops of a later output are pending. The low five bits of c0K make L7 the shift amount -28.

enum : int
{
    QS_NOP,
    QS_WORD,  // macro 0, v = x, code word row y
    QS_SHIFT, // v x <<= y
    QS_STEP,  // Horner step z (1..4) of t x, v y
    QS_OUT,   // macro 1, output row x
    QS_SCALE, // register x = S of row y
    QS_NEGK,  // register x *= -K
    QS_M1,    // L11 = -1.0 (sfpi)
};

constexpr int QBASE  = 7 * 31 + 18;
constexpr int QSLOTS = QBASE + 9;

struct qplan
{
    mslot s[QSLOTS];
    int n;
};

// Stream position k: scale group g = k / 8 = (a, b), then h, then i = b, b + 2, b + 4, b + 6.
constexpr qplan make_qplan()
{
    qplan p{};
    mslot base[QBASE]{};
    for (int k = 0; k < 32; k++)
    {
        const int g = k / 8, a = g / 2, b = g % 2, h = k / 4 % 2, i = b + 2 * (k % 4);
        const int v = k % 2, t = 3 + k % 2, s = 7 * k;
        base[s]      = {QS_WORD, v, CO + 2 * h + a, 0};
        base[s + 1]  = {QS_SHIFT, v, 28 - 4 * i, 0};
        base[s + 4]  = {QS_STEP, t, v, 1};
        base[s + 6]  = {QS_STEP, t, v, 2};
        base[s + 9]  = {QS_STEP, t, v, 3};
        base[s + 10] = {QS_OUT, 16 * h + 8 * a + i, 0, 0};
        base[s + 12] = {QS_STEP, t, v, 4};
    }
    // Free slots of the first and last outputs: group 0's S / M, and L11's -1.0 after the last c1 reader.
    base[2]           = {QS_SCALE, 5, PS + pidx(0, 0, 0), 0};
    base[3]           = {QS_SCALE, 6, PS + pidx(0, 0, 0), 0};
    base[5]           = {QS_NEGK, 6, 0, 0};
    base[7 * 31 + 11] = {QS_M1, 0, 0, 0};
    for (int q = 0; q < QBASE; q++)
    {
        p.s[p.n++] = base[q];
        const int k = (q - 15) / 7;
        if (q >= 15 && (q - 15) % 7 == 0 && k % 8 == 7 && k < 31)
        {
            const int g = k / 8 + 1;
            p.s[p.n++]  = {QS_SCALE, 5, PS + pidx(g / 2, g % 2, 0), 0};
            p.s[p.n++]  = {QS_SCALE, 6, PS + pidx(g / 2, g % 2, 0), 0};
            p.s[p.n++]  = {QS_NEGK, 6, 0, 0};
        }
    }
    return p;
}

constexpr qplan qplan_iq4 = make_qplan();

template <int I>
sfpi_inline void qslot_issue()
{
    constexpr mslot s = qplan_iq4.s[I];
    if constexpr (s.kind == QS_WORD)
    {
        TTI_SFPLOADMACRO(s.x, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, 2 * s.y);
    }
    else if constexpr (s.kind == QS_SHIFT)
    {
        TTI_SFPSHFT(s.y, s.x, s.x, SHIFT_IMM_OF_C);
    }
    else if constexpr (s.kind == QS_STEP)
    {
        constexpr int a = s.z == 1 ? 12 : s.x;
        constexpr int c = s.z == 1 ? 13 : s.z == 2 ? 14 : s.z == 3 ? 11 : 7;
        TTI_SFPMAD(a, s.y, c, s.z == 4 ? 2 : s.x, sfpi::SFPMAD_MOD1_OFFSET_NONE);
    }
    else if constexpr (s.kind == QS_OUT)
    {
        TTI_SFPLOADMACRO((1 << 2) | 2, LOAD_NONE, ADDR_MOD_7, 2 * s.x);
    }
    else if constexpr (s.kind == QS_SCALE)
    {
        TTI_SFPLOAD(s.x, sfpi::SFPLOAD_MOD0_FMT_SRCB, ADDR_MOD_7, 2 * s.y);
    }
    else if constexpr (s.kind == QS_NEGK)
    {
        TTI_SFPMULI(IQ4M_NEG_K, s.x, 0);
    }
    else if constexpr (s.kind == QS_M1)
    {
        TTI_SFPCONFIG(0, 11, sfpi::SFPCONFIG_MOD1_ARG_IMM);
    }
    else
    {
        TTI_SFPNOP;
    }
}

template <int... I>
sfpi_inline void qslots_issue(std::integer_sequence<int, I...>)
{
    (qslot_issue<I>(), ...);
}

sfpi_inline void body_macro_iq4()
{
    // c0K (and the shift amount in its low bits) per tile: the params' transp4 writes L4..L7 with SFPI's
    // eight-register subvec_transp.
    lreg_bits<7, IQ4M_C0K>();
    lreg_bits<0, IQ4M_C1>();
    TTI_SFPCONFIG(0, 11, 0);
    lreg_bits<0, IQ4M_C4>();
    TTI_SFPCONFIG(0, 12, 0);
    qslots_issue(std::make_integer_sequence<int, qplan_iq4.n>{});
}

// One copy for IQ4_XS's eight tile indices (inlined per tile index, its fetches are slower).
inline __attribute__((noinline)) void body_macro_iq4_shared()
{
    body_macro_iq4();
}

// ---------------------------------------------------------------------------------------------------------------
// TQ1_0 (gguf-pack.cpp group_tq1_0): one page holds the group's eight K tiles as the GGUF bytes. Byte j of lane (r, c):
//   word-vector 4a + 2h + b (tiles 0..4): qs[16h + 4j + r] of column 16a + 2c + b;
//   word-vector 8 + 2a + b (tiles 5..7): qs[32 + 4j + r];
//   scale rows 0 / 1, word 2c + a: qh of columns (a, 0) / (a, 1); row 2: d.
// Output o = 16h + 8a + 2j + b of tile TI is trit D of its byte, ((x 3^D) mod 256) 3 >> 8 as in dequantize_row_tq1_0:
// D = TI for tiles 0..4, 2 (TI - 5) + h for tiles 5 and 6, 4 for h = 0 of tile 7; h = 1 of tile 7 is trit j of qh[r].
// Value = trit * d - d.
constexpr int QH = 2 * TILE; // tile 7: qh[r] of column (a, b) at QH + 2a + b
constexpr int NQ = QH + 4;   // -8r per lane

// Trit D of the bytes in bits 0..7 and 16..23 of x, at bits 8..9 and 24..25 (x 3^D < 2^16: no carry between halves).
// Programmable constant 0 = 0x00FF00FF.
template <int D>
sfpi_inline vUInt tq1_0_trits(vUInt x)
{
    if constexpr (D % 2 == 1)
    {
        x = x + (x << 1u);
    }
    if constexpr (D >= 2)
    {
        x = x + (x << 3u);
    }
    if constexpr (D == 4)
    {
        x = x + (x << 3u);
    }
    if constexpr (D > 0)
    {
        x = x & sfpi::as<vUInt>(sfpi::vConstIntPrgm0);
    }
    return x + (x << 1u);
}

// Outputs o0 + 2j, j = 0..3: trit D of byte j of w.
template <int D>
sfpi_inline void tq1_0_word(const vUInt w, const int o0, const vFloat S, const vFloat M)
{
    const vUInt lo        = tq1_0_trits<D>(w & sfpi::as<vUInt>(sfpi::vConstIntPrgm0)); // bytes 0, 2
    const vFloat v0       = ufloat(bits(lo, 8, 2)) * S + M;
    const vFloat v2       = ufloat(lo >> 24u) * S + M;
    sfpi::dst_reg[o0]     = v0;
    sfpi::dst_reg[o0 + 4] = v2;
    const vUInt hi        = tq1_0_trits<D>((w >> 8u) & sfpi::as<vUInt>(sfpi::vConstIntPrgm0)); // bytes 1, 3
    const vFloat v1       = ufloat(bits(hi, 8, 2)) * S + M;
    const vFloat v3       = ufloat(hi >> 24u) * S + M;
    sfpi::dst_reg[o0 + 2] = v1;
    sfpi::dst_reg[o0 + 6] = v3;
}

template <int TI>
sfpi_inline void tq1_0_body()
{
    sfpi::vConstIntPrgm0 = 0x00FF00FF;
    if constexpr (TI == 7)
    {
        // qh[r] of column (a, b): scale row b of word 2c + a to every lane, its byte r.
        sfpi::dst_reg[NQ].mode<sfpi::DataLayout::U32>() =
            sfpi::as<vUInt>(vInt(0) - sfpi::as<vInt>(sfpi::as<vUInt>(lane_row()) << 3u));
#pragma GCC unroll 2
        for (int a = 0; a < 2; a++)
        {
            vUInt r0, r1, r2, r3;
            rep4<TQ1_0>(0, a, r0, r1, r2, r3);
            sfpi::dst_reg[QH + 2 * a].mode<sfpi::DataLayout::U32>()     = (shift_after_transp(r0, NQ) << 24u) >> 24u;
            sfpi::dst_reg[QH + 2 * a + 1].mode<sfpi::DataLayout::U32>() = (shift_after_transp(r1, NQ) << 24u) >> 24u;
        }
    }
#pragma GCC unroll 2
    for (int a = 0; a < 2; a++)
    {
#pragma GCC unroll 2
        for (int b = 0; b < 2; b++)
        {
            const vFloat S = sfpi::dst_reg[PS + pidx(a, b, 0)];
            const vFloat M = sfpi::dst_reg[PM + pidx(a, b, 0)];
            const int o0   = 8 * a + b;
            if constexpr (TI < 5)
            {
                tq1_0_word<TI>(ldu(CO + 4 * a + b), o0, S, M);
                tq1_0_word<TI>(ldu(CO + 4 * a + 2 + b), o0 + 16, S, M);
            }
            else
            {
                tq1_0_word<2 * (TI - 5)>(ldu(CO + 8 + 2 * a + b), o0, S, M);
                if constexpr (TI < 7)
                {
                    tq1_0_word<2 * TI - 9>(ldu(CO + 8 + 2 * a + b), o0 + 16, S, M);
                }
                else
                {
                    vUInt x = ldu(QH + 2 * a + b);
#pragma GCC unroll 4
                    for (int j = 0; j < 4; j++)
                    {
                        const vUInt t                  = x + (x << 1u);
                        sfpi::dst_reg[o0 + 16 + 2 * j] = ufloat(t >> 8u) * S + M;
                        x                              = t & sfpi::as<vUInt>(sfpi::vConstIntPrgm0);
                    }
                }
            }
        }
    }
}

#ifndef GGUF_FMT_ONE_CALL
#define GGUF_FMT_ONE_CALL 0 // debug only: 1 = IQ2_XS's body in the same call as its params (no two_calls)
#endif

template <int FMT, int TI, int PH = GGUF_FMT_PHASE>
inline void _calculate_gguf_fmt_decode_()
{
    if constexpr (FMT == IQ2_XXS)
    {
        if constexpr (PH != 2)
        {
            iq2_xxs_params();
            if constexpr (GGUF_FMT_EXTRA == 1)
            {
                iq2_xxs_params();
            }
        }
        if constexpr (PH != 1)
        {
            iq2_stage<false>();
            if constexpr (GGUF_FMT_EXTRA == 2)
            {
                iq2_stage<false>();
            }
        }
    }
    if constexpr (FMT == IQ1_S)
    {
        if constexpr (PH != 2)
        {
            iq1_s_params();
            if constexpr (GGUF_FMT_EXTRA == 1)
            {
                iq1_s_params();
            }
        }
        if constexpr (PH != 1)
        {
            iq1_stage<false>();
            if constexpr (GGUF_FMT_EXTRA == 2)
            {
                iq1_stage<false>();
            }
        }
    }
    if constexpr (FMT == IQ2_S)
    {
        if constexpr (PH != 2)
        {
            iq2_s_params();
            if constexpr (GGUF_FMT_EXTRA == 1)
            {
                iq2_s_params();
            }
        }
        if constexpr (PH != 1)
        {
            iq2_stage<true>();
            if constexpr (GGUF_FMT_EXTRA == 2)
            {
                iq2_stage<true>();
            }
        }
    }
    if constexpr (FMT == IQ3_S)
    {
        if constexpr (PH != 2)
        {
            iq3_s_params();
            if constexpr (GGUF_FMT_EXTRA == 1)
            {
                iq3_s_params();
            }
        }
        if constexpr (PH != 1)
        {
            iq3_s_body();
            if constexpr (GGUF_FMT_EXTRA == 2)
            {
                iq3_s_body();
            }
        }
    }
    if constexpr (FMT == IQ3_XXS)
    {
        if constexpr (PH != 2)
        {
            iq3_xxs_params();
            if constexpr (GGUF_FMT_EXTRA == 1)
            {
                iq3_xxs_params();
            }
        }
        if constexpr (PH != 1)
        {
            iq3_xxs_init();
            iq3_xxs_body();
            if constexpr (GGUF_FMT_EXTRA == 2)
            {
                iq3_xxs_body();
            }
        }
    }
    if constexpr (FMT == IQ2_XS && PH != 2)
    {
        iq2_xs_params<TI>();
        if constexpr (GGUF_FMT_EXTRA == 1)
        {
            iq2_xs_params<TI>();
        }
    }
    if constexpr (FMT == IQ2_XS && GGUF_FMT_ONE_CALL && PH != 1)
    {
        iq2_stage<true, true>();
    }
    if constexpr (FMT == IQ1_M)
    {
        if constexpr (PH != 2)
        {
            iq1_m_params<TI>();
            if constexpr (GGUF_FMT_EXTRA == 1)
            {
                iq1_m_params<TI>();
            }
        }
        if constexpr (PH != 1)
        {
            iq1_stage<true>();
            if constexpr (GGUF_FMT_EXTRA == 2)
            {
                iq1_stage<true>();
            }
        }
    }
    constexpr bool codebook = FMT == IQ2_XXS || FMT == IQ1_S || FMT == IQ2_S || FMT == IQ3_S || FMT == IQ3_XXS ||
                              FMT == IQ2_XS || FMT == IQ1_M;
    if constexpr (k4_regs<FMT>)
    {
        if constexpr (PH != 2)
        {
            k4_params_regs<TI>();
        }
    }
    else if constexpr (!codebook && PH != 2)
    {
        params<FMT, TI>();
        if constexpr (GGUF_FMT_EXTRA == 1)
        {
            params<FMT, TI>();
        }
    }
    if constexpr (!codebook && PH != 1)
    {
        if constexpr ((FMT == IQ4_NL || FMT == IQ4_XS) && !macro_iq4<FMT>)
        {
            iq4_init();
        }
        else if constexpr ((FMT == MXFP4 || FMT == NVFP4) && !fp4_macro_body<FMT>)
        {
            e2m1_init();
        }
        if constexpr (FMT == TQ1_0)
        {
            tq1_0_body<TI>();
            if constexpr (GGUF_FMT_EXTRA == 2)
            {
                tq1_0_body<TI>();
            }
        }
        else if constexpr (fp4_macro_body<FMT>)
        {
            body_macro_fp4<FMT>();
            if constexpr (GGUF_FMT_EXTRA == 2)
            {
                body_macro_fp4<FMT>();
            }
        }
        else if constexpr (macro_body<FMT>)
        {
            body_macro<FMT, traits<FMT>::pair ? TI % 2 : 0>();
            if constexpr (GGUF_FMT_EXTRA == 2)
            {
                body_macro<FMT, traits<FMT>::pair ? TI % 2 : 0>();
            }
        }
        else if constexpr (FMT == IQ4_XS && macro_iq4<FMT>)
        {
            body_macro_iq4_shared();
            if constexpr (GGUF_FMT_EXTRA == 2)
            {
                body_macro_iq4_shared();
            }
        }
        else if constexpr (macro_iq4<FMT>)
        {
            body_macro_iq4();
            if constexpr (GGUF_FMT_EXTRA == 2)
            {
                body_macro_iq4();
            }
        }
        else
        {
            body<FMT, traits<FMT>::pair ? TI % 2 : 0>();
            if constexpr (GGUF_FMT_EXTRA == 2)
            {
                body<FMT, traits<FMT>::pair ? TI % 2 : 0>();
            }
        }
    }
}

// The formats whose body (phase 2) runs through SFPLOADMACRO. On the pack thread such a body must not run while the
// math thread's matmul writes DEST: it decodes wrong values (iq4_nl / iq4_xs garbage, q4_0 / q4_K at 32 rows).
template <int FMT>
constexpr bool body_uses_macro = macro_body<FMT> || macro_iq4<FMT> || fp4_macro_body<FMT>;

// Formats decoded in two calls: the tile-index phase above, then this body, once for every tile index. With eight
// inlined IQ2_XS bodies (one per tile index) the decode op (gguf_mm_fmt_dest.cpp) output zeros while gguf_mm_rows.cpp
// was exact; not understood (silicon-results 21.1).
template <int FMT>
constexpr bool two_calls = FMT == IQ2_XS && !GGUF_FMT_ONE_CALL;

template <int FMT>
inline void _calculate_gguf_fmt_body_()
{
    if constexpr (FMT == IQ2_XS && GGUF_FMT_PHASE != 1)
    {
        iq2_stage<true, true>();
        if constexpr (GGUF_FMT_EXTRA == 2)
        {
            iq2_stage<true, true>();
        }
    }
}

// Zeroes the Float32 tile at the DEST base (an accumulator about to receive MVMUL results).
inline void _calculate_gguf_zero_()
{
#pragma GCC unroll 8
    for (int i = 0; i < TILE; i++)
    {
        sfpi::dst_reg[i] = 0.0f;
    }
}

} // namespace gguf_fmt
} // namespace ckernel::sfpu
