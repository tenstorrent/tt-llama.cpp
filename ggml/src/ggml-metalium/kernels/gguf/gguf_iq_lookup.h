// SPDX-License-Identifier: MIT

// Codebook lookup of the native-size IQ decode: a tile's grid indices -> its 16-bit level words, two per output word.
// GGUF_LK_VARIANT:
//   1 = IQ2_XXS: 128 grid indices (bytes) -> 128 16-bit level words from a 256-entry table.
//   5 = IQ3_S: 64 index words (256 indices, 4 elements each) -> 128 words from a 512-entry table; 12 32-bit words after
//       them: word k of 0..7 holds the high index bits of index words 8k + i, bytes 0..3 at bits i, 8 + i, 16 + i,
//       24 + i; bytes of words 8..11 = scale bytes ORed into bits 12..15 of words m with (m / 8) % 4 == 0 (byte
//       8 (m / 32) + m % 8: low nibble into the low half).
//   6 = IQ1_S, 7 = IQ2_S: 32-bit word j after the 32 index words holds the high bits of index words 2j (bytes 0..3 at
//       bits 8, 8 + w, 24, 24 + w) and 2j + 1 (at 0, w, 16, 16 + w), w = 3 (IQ1_S) or 2 (IQ2_S); the remaining bits
//       are the decoder's. Indices are built two at a time, bytes 0 / 2 and 1 / 3 as 16-bit lanes:
//       (x & 0x00ff00ff) | high bits, ((x >> 8) & 0x00ff00ff) | high bits.
//   11 = IQ3_XXS: as 5 with 8-bit indices into a 256-entry table and no high-bit or scale words.
//   12 = IQ2_XS: as 7 with 9-bit indices into a 512-entry table, the ninth bit of index word m = 8l + c's byte k at bit
//       8k + 7 of word 16 (l / 2) + 2c + l % 2 of the 32 sign words before the index words.
// All loads of a step come before its stores (in-order cores, 2-cycle local loads). A call can look up part `part` of
// `parts` equal parts of the tile's index words instead.
#pragma once

#include <cstdint>

#ifndef GGUF_LK_PARTS
#define GGUF_LK_PARTS 1  // the ops' lookup shares count parts of pages: 1 = whole pages, 2 = half pages
#endif

// The data movement kernels' level table: a copy in local data RAM up to this size, else read from its L1 copy. Of a
// data movement core's 8 KiB, the firmware takes about 3.1 KiB, and the stack grows down towards the kernel's data:
// IQ1's 4 KiB table left under 900 bytes of stack, which a deeper call chain overran into the table's last entries.
constexpr std::uint32_t lk_local_max_bytes = 2048;

template <std::uint32_t variant, typename Table, typename Out>
inline __attribute__((always_inline)) void lookup_tile(
    const std::uint8_t* rec, const Table* table, Out* out, std::uint32_t part = 0, std::uint32_t parts = 1) {
    constexpr std::uint32_t words = variant == 5 || variant == 11 ? 64 : 32;  // index words
    const std::uint32_t m_begin = part * words / parts, m_end = (part + 1) * words / parts;
    if constexpr (variant == 5 || variant == 11) {
        constexpr bool high = variant == 5;
        const auto* w = reinterpret_cast<const std::uint32_t*>(rec);
        const auto* hi = w + 64;
        const auto* sc = reinterpret_cast<const std::uint32_t*>(hi + 8);
#pragma GCC unroll 1
        for (std::uint32_t m0 = m_begin; m0 < m_end; m0 += 8) {
            // The L1 loads of a batch first (independent loads cost about 6 cycles each, dependent ones 13).
            std::uint32_t x[8];
#pragma GCC unroll 8
            for (std::uint32_t b = 0; b < 8; b++) {
                x[b] = w[m0 + b];
            }
            const std::uint32_t hw = high ? hi[m0 >> 3] : 0;
            std::uint32_t s0 = 0, s1 = 0;
            if (high && ((m0 >> 3) & 3) == 0) {  // entry-0 words: the columns' scale bytes 8 (m0 / 32) .. + 7
                s0 = sc[2 * (m0 >> 5)];
                s1 = sc[2 * (m0 >> 5) + 1];
            }
#pragma GCC unroll 8
            for (std::uint32_t b = 0; b < 8; b++) {
                constexpr std::uint32_t lo = 0x00ff00ffu, hi_mask = 0x01000100u;
                const std::uint32_t ac = (x[b] & lo) | ((hw << (8 - b)) & hi_mask);
                const std::uint32_t bd = ((x[b] >> 8) & lo) | ((hw >> b) & hi_mask);
                std::uint32_t g0 = table[ac & 0xffff];
                std::uint32_t g1 = table[bd & 0xffff];
                const std::uint32_t g2 = table[ac >> 16];
                const std::uint32_t g3 = table[bd >> 16];
                if (high && ((m0 >> 3) & 3) == 0) {
                    const std::uint32_t s = ((b < 4 ? s0 : s1) >> (8 * (b & 3))) & 0xff;
                    g0 |= (s & 15) << 12;
                    g1 |= (s >> 4) << 12;
                }
                out[2 * (m0 + b)] = g0 | (g1 << 16);
                out[2 * (m0 + b) + 1] = g2 | (g3 << 16);
            }
        }
    } else if constexpr (variant == 6 || variant == 7 || variant == 12) {
        constexpr std::uint32_t w_bits = variant == 6 ? 3 : 2;
        constexpr std::uint32_t lo = 0x00ff00ffu;
        constexpr std::uint32_t hi_mask = variant == 6 ? 0x07000700u : variant == 7 ? 0x03000300u : 0x01000100u;
        const auto* w = reinterpret_cast<const std::uint32_t*>(rec);
#pragma GCC unroll 1
        for (std::uint32_t m0 = m_begin; m0 < m_end; m0 += 8) {
            std::uint32_t x[8], hh[8];
#pragma GCC unroll 8
            for (std::uint32_t b = 0; b < 8; b++) {
                x[b] = w[m0 + b];
            }
            if constexpr (variant == 12) {
                const auto* s = w - 32 + 16 * (m0 >> 4) + ((m0 >> 3) & 1);
#pragma GCC unroll 8
                for (std::uint32_t b = 0; b < 8; b++) {
                    hh[b] = s[2 * b];
                }
            } else {
#pragma GCC unroll 4
                for (std::uint32_t b = 0; b < 4; b++) {
                    hh[b] = w[32 + m0 / 2 + b];
                }
            }
#pragma GCC unroll 8
            for (std::uint32_t b = 0; b < 8; b++) {
                const std::uint32_t h = hh[variant == 12 ? b : b / 2];
                const std::uint32_t h_ac = (variant == 12 ? h << 1 : b % 2 ? h << 8 : h) & hi_mask;
                const std::uint32_t h_bd = (variant == 12 ? h >> 7 : b % 2 ? h << (8 - w_bits) : h >> w_bits) & hi_mask;
                const std::uint32_t ac = (x[b] & lo) | h_ac;
                const std::uint32_t bd = ((x[b] >> 8) & lo) | h_bd;
                const std::uint32_t g0 = table[ac & 0xffff], g1 = table[bd & 0xffff];
                const std::uint32_t g2 = table[ac >> 16], g3 = table[bd >> 16];
                out[2 * (m0 + b)] = g0 | (g1 << 16);
                out[2 * (m0 + b) + 1] = g2 | (g3 << 16);
            }
        }
    } else {
        const auto* w = reinterpret_cast<const std::uint32_t*>(rec);
#pragma GCC unroll 1
        for (std::uint32_t m0 = m_begin; m0 < m_end; m0 += 8) {
            // The L1 loads of a batch first: 8 index words of four indices each (independent loads cost about 6
            // cycles each, dependent ones 13).
            std::uint32_t x[8];
#pragma GCC unroll 8
            for (std::uint32_t b = 0; b < 8; b++) {
                x[b] = w[m0 + b];
            }
#pragma GCC unroll 8
            for (std::uint32_t b = 0; b < 8; b++) {
                const std::uint32_t i0 = x[b] & 0xff, i1 = (x[b] >> 8) & 0xff;
                const std::uint32_t i2 = (x[b] >> 16) & 0xff, i3 = x[b] >> 24;
                const std::uint32_t g0 = table[i0], g1 = table[i1], g2 = table[i2], g3 = table[i3];
                out[2 * (m0 + b)] = g0 | (g1 << 16);
                out[2 * (m0 + b) + 1] = g2 | (g3 << 16);
            }
        }
    }
}

#if defined(__riscv_vector) && defined(GGUF_LK_RVV) && GGUF_LK_RVV
#include <riscv_vector.h>

// lookup_tile on the RISC-V vector unit (Blackhole TRISC2, ComputeConfig::enable_trisc2_rvv): 32 level words per
// indexed load (vluxei16) from the same table, the same results. A tile's level words in order are the table entries of
// its index bytes (high bits added): word 4m + k from byte k of index word m. IQ2_XXS / IQ3_XXS widen the bytes to table
// offsets; the others build the scalar path's two 16-bit index pairs per index word on 32-bit lanes and interleave them
// as 16-bit lanes (a + 0x10000 b by a widening add and multiply-add).
template <std::uint32_t variant, typename Table, typename Out>
inline __attribute__((always_inline)) void lookup_tile_rvv(
    const std::uint8_t* rec, const Table* table, Out* out_v, std::uint32_t part = 0, std::uint32_t parts = 1) {
    constexpr std::uint32_t words = variant == 5 || variant == 11 ? 64 : 32;
    const std::uint32_t m_begin = part * words / parts, m_end = (part + 1) * words / parts;
    auto* out = reinterpret_cast<std::uint16_t*>(const_cast<std::uint32_t*>(reinterpret_cast<volatile std::uint32_t*>(out_v)));
    const auto* tab = reinterpret_cast<const std::uint16_t*>(table);
    constexpr std::size_t VL8 = 8, VL32 = 32;
    if constexpr (variant == 1 || variant == 11) {
#pragma GCC unroll 1
        for (std::uint32_t m0 = m_begin; m0 < m_end; m0 += 8) {
            const vuint8m2_t b = __riscv_vle8_v_u8m2(rec + 4 * m0, VL32);
            const vuint16m4_t off = __riscv_vwaddu_vv_u16m4(b, b, VL32);  // 2 * index: byte offsets
            __riscv_vse16_v_u16m4(out + 4 * m0, __riscv_vluxei16_v_u16m4(tab, off, VL32), VL32);
        }
    } else {
        constexpr std::uint32_t lo = 0x00ff00ffu;
        const auto* w = reinterpret_cast<const std::uint32_t*>(rec);
        const vuint32m2_t lane = __riscv_vid_v_u32m2(VL8);  // b, the index word of the batch
        vuint32m2_t sh_ac = lane, sh_bd_r = lane, sh_bd_l = lane, h_at = lane;
        if constexpr (variant == 5) {  // h_ac = (hw << (8 - b)), h_bd = hw >> b
            sh_ac = __riscv_vrsub_vx_u32m2(lane, 8, VL8);
            sh_bd_r = lane;
        } else if constexpr (variant == 6 || variant == 7) {
            // word b's high bits in word b / 2; odd b: h_ac = h << 8, h_bd = h << (8 - w_bits); even: h, h >> w_bits
            constexpr std::uint32_t w_bits = variant == 6 ? 3 : 2;
            const vuint32m2_t odd = __riscv_vand_vx_u32m2(lane, 1, VL8);
            sh_ac = __riscv_vsll_vx_u32m2(odd, 3, VL8);
            sh_bd_l = __riscv_vmul_vx_u32m2(odd, 8 - w_bits, VL8);
            sh_bd_r = __riscv_vmul_vx_u32m2(__riscv_vxor_vx_u32m2(odd, 1, VL8), w_bits, VL8);
            h_at = __riscv_vsll_vx_u32m2(__riscv_vsrl_vx_u32m2(lane, 1, VL8), 2, VL8);  // byte offsets of word b / 2
        }
        const vuint16m4_t e = __riscv_vid_v_u16m4(VL32);
        vuint16m4_t sc_at = e, sc_sr = e, sc_keep = e;
        if constexpr (variant == 5) {  // entry-0 batches: scale byte b's low / high nibble into bits 12..15 of words 4b, 4b + 1
            const vuint16m4_t k = __riscv_vand_vx_u16m4(e, 3, VL32);
            sc_at = __riscv_vsrl_vx_u16m4(e, 2, VL32);
            sc_sr = __riscv_vsll_vx_u16m4(k, 2, VL32);
            sc_keep = __riscv_vmul_vx_u16m4(__riscv_vxor_vx_u16m4(__riscv_vsrl_vx_u16m4(k, 1, VL32), 1, VL32), 0xf000, VL32);
        }
#pragma GCC unroll 1
        for (std::uint32_t m0 = m_begin; m0 < m_end; m0 += 8) {
            const vuint32m2_t x = __riscv_vle32_v_u32m2(w + m0, VL8);
            vuint32m2_t h_ac, h_bd;
            if constexpr (variant == 5) {
                const vuint32m2_t hw = __riscv_vmv_v_x_u32m2(w[64 + (m0 >> 3)], VL8);
                h_ac = __riscv_vsll_vv_u32m2(hw, sh_ac, VL8);
                h_bd = __riscv_vsrl_vv_u32m2(hw, sh_bd_r, VL8);
            } else if constexpr (variant == 12) {  // word b's ninth bits in sign word 2b of the batch's row
                const vuint32m2_t h =
                    __riscv_vlse32_v_u32m2(w - 32 + 16 * (m0 >> 4) + ((m0 >> 3) & 1), 8, VL8);
                h_ac = __riscv_vsll_vx_u32m2(h, 1, VL8);
                h_bd = __riscv_vsrl_vx_u32m2(h, 7, VL8);
            } else {
                const vuint32m2_t h =
                    __riscv_vluxei32_v_u32m2(w + 32 + m0 / 2, h_at, VL8);
                h_ac = __riscv_vsll_vv_u32m2(h, sh_ac, VL8);
                h_bd = __riscv_vsll_vv_u32m2(__riscv_vsrl_vv_u32m2(h, sh_bd_r, VL8), sh_bd_l, VL8);
            }
            constexpr std::uint32_t hi_mask = variant == 6 ? 0x07000700u : variant == 7 ? 0x03000300u : 0x01000100u;
            const vuint32m2_t ac = __riscv_vor_vv_u32m2(
                __riscv_vand_vx_u32m2(x, lo, VL8), __riscv_vand_vx_u32m2(h_ac, hi_mask, VL8), VL8);
            const vuint32m2_t bd = __riscv_vor_vv_u32m2(
                __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(x, 8, VL8), lo, VL8),
                __riscv_vand_vx_u32m2(h_bd, hi_mask, VL8), VL8);
            // byte offsets (2 * index; an index has at most 11 bits, so no carry across the 16-bit halves)
            const vuint16m2_t a = __riscv_vreinterpret_v_u32m2_u16m2(__riscv_vsll_vx_u32m2(ac, 1, VL8));
            const vuint16m2_t d = __riscv_vreinterpret_v_u32m2_u16m2(__riscv_vsll_vx_u32m2(bd, 1, VL8));
            const vuint32m4_t z = __riscv_vwmaccu_vx_u32m4(__riscv_vwaddu_vv_u32m4(a, d, 2 * VL8), 0xffff, d, 2 * VL8);
            vuint16m4_t g = __riscv_vluxei16_v_u16m4(tab, __riscv_vreinterpret_v_u32m4_u16m4(z), VL32);
            if constexpr (variant == 5) {
                if (((m0 >> 3) & 3) == 0) {
                    const auto* sc8 = reinterpret_cast<const std::uint8_t*>(w + 72 + 2 * (m0 >> 5));
                    const vuint16m4_t s = __riscv_vwaddu_vx_u16m4(
                        __riscv_vluxei16_v_u8m2(sc8, sc_at, VL32), 0, VL32);
                    const vuint16m4_t nib = __riscv_vsll_vx_u16m4(__riscv_vsrl_vv_u16m4(s, sc_sr, VL32), 12, VL32);
                    g = __riscv_vor_vv_u16m4(g, __riscv_vand_vv_u16m4(nib, sc_keep, VL32), VL32);
                }
            }
            __riscv_vse16_v_u16m4(out + 4 * m0, g, VL32);
        }
    }
}
#endif
