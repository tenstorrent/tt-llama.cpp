// SPDX-License-Identifier: MIT

// Scale-block preparation for the GGUF format readers (data movement core, once per group of K-tiles). DRAM keeps the
// native bytes and the native scale page lands unchanged in rows 0 .. RAW + F16 - 1 of the block; this adds, from row
// FB = RAW + F16 rounded up to 4, the fp32 value of each fp16 field, repeated for the four SFPU row groups, so the SFPU
// decoder needs no fp16 conversion and no transpose for it (ckernel_sfpu_gguf_formats.h, prepared formats):
//   fp16 row RAW + F, half b (column 16p + 2c + b of word 2c + p) -> rows FB + 4 (2F + b) .. + 3.
// Q3_K's 16 6-bit scales of each column (raw rows 0..2: column b = 0, rows 3..5: b = 1) then become rows 4g + 2s + b
// (over the raw and fp16 rows), byte 2u + h = scale 2j + h of tile j = 4g + 2s + u.
// GGUF_PREP_FAST = 1: both halves of a word convert in 11 integer ops, branch free; a 16-word row with a zero,
// subnormal, inf or NaN field converts again exactly. 0: a branch per half (the host's choice for expert stacks).
// Writing each value once instead gains nothing: the SFPU then pays for the transpose.
// Rows are 16 words.

#pragma once

#include <cstdint>

#ifndef GGUF_PREP_FAST
#define GGUF_PREP_FAST 1
#endif

namespace gguf_prep {

// fp16 bits to fp32 bits, exact for every value (subnormal values normalized, inf and NaN kept).
inline std::uint32_t fp16_to_fp32(std::uint32_t h) {
    const std::uint32_t sign = (h & 0x8000u) << 16;
    std::uint32_t mag = h & 0x7FFFu;
    if (mag - 0x0400u < 0x7800u) {
        return sign | ((mag << 13) + 0x38000000u);
    }
    if (mag >= 0x7C00u) {
        return sign | 0x7F800000u | ((mag & 0x3FFu) << 13);
    }
    if (mag == 0) {
        return sign;
    }
    std::uint32_t exp = 113;
    while ((mag & 0x400u) == 0) {
        mag <<= 1;
        exp--;
    }
    return sign | (exp << 23) | ((mag & 0x3FFu) << 13);
}

// Writes 16 words to rows row0 .. row0 + 3 (fully unrolled stores; the loads happen first).
inline void store4(volatile tt_l1_ptr std::uint32_t* out, std::uint32_t row0, const std::uint32_t (&v)[16]) {
#pragma GCC unroll 4
    for (std::uint32_t k = 0; k < 4; k++) {
        volatile tt_l1_ptr std::uint32_t* o = out + (row0 + k) * 16;
#pragma GCC unroll 16
        for (std::uint32_t w = 0; w < 16; w++) {
            o[w] = v[w];
        }
    }
}

// Q3_K scale bytes to the tile-major rows (ggml's kmask unpack: word i / 4, byte i % 4 = scale i).
inline void k3_scales(volatile tt_l1_ptr std::uint32_t* block) {
#pragma GCC unroll 1
    for (std::uint32_t w = 0; w < 16; w++) {
        std::uint32_t q[6];
#pragma GCC unroll 6
        for (std::uint32_t r = 0; r < 6; r++) {
            q[r] = block[r * 16 + w];
        }
#pragma GCC unroll 2
        for (std::uint32_t b = 0; b < 2; b++) {
            const std::uint32_t a0 = q[3 * b], a1 = q[3 * b + 1], t = q[3 * b + 2];
            block[(0 + b) * 16 + w] = (a0 & 0x0F0F0F0Fu) | ((t & 0x03030303u) << 4);
            block[(2 + b) * 16 + w] = (a1 & 0x0F0F0F0Fu) | (((t >> 2) & 0x03030303u) << 4);
            block[(4 + b) * 16 + w] = ((a0 >> 4) & 0x0F0F0F0Fu) | (((t >> 4) & 0x03030303u) << 4);
            block[(6 + b) * 16 + w] = ((a1 >> 4) & 0x0F0F0F0Fu) | (((t >> 6) & 0x03030303u) << 4);
        }
    }
}

template <std::uint32_t RAW, std::uint32_t F16>
inline void prepare(volatile tt_l1_ptr std::uint32_t* block) {
    constexpr std::uint32_t FB = (RAW + F16 + 3) / 4 * 4;
    std::uint32_t lo[16], hi[16];
#pragma GCC unroll 1
    for (std::uint32_t f = 0; f < F16; f++) {
        if constexpr (GGUF_PREP_FAST) {
            std::uint32_t normal = 0x80008000u;
#pragma GCC unroll 16
            for (std::uint32_t w = 0; w < 16; w++) {
                const std::uint32_t x = block[(RAW + f) * 16 + w];
                // Normal halves: the 15 magnitude bits up by 13 and the exponent rebiased (127 - 15); the half's
                // exponent is neither 0 (bit 15 of e + 0x7C00 clear) nor 31 (bit 15 of e + 0x0400 set). No carry
                // crosses halves.
                const std::uint32_t e = x & 0x7C007C00u;
                normal &= (e + 0x7C007C00u) & ~(e + 0x04000400u);
                lo[w] = (((x << 13) & 0x0FFFE000u) + 0x38000000u) | ((x << 16) & 0x80000000u);
                hi[w] = (((x >> 3) & 0x0FFFE000u) + 0x38000000u) | (x & 0x80000000u);
            }
            if (normal != 0x80008000u) [[unlikely]] {
#pragma GCC unroll 1
                for (std::uint32_t w = 0; w < 16; w++) {
                    const std::uint32_t x = block[(RAW + f) * 16 + w];
                    lo[w] = fp16_to_fp32(x & 0xFFFFu);
                    hi[w] = fp16_to_fp32(x >> 16);
                }
            }
        } else {
#pragma GCC unroll 16
            for (std::uint32_t w = 0; w < 16; w++) {
                const std::uint32_t x = block[(RAW + f) * 16 + w];
                lo[w] = fp16_to_fp32(x & 0xFFFFu);
                hi[w] = fp16_to_fp32(x >> 16);
            }
        }
        store4(block, FB + 8 * f, lo);
        store4(block, FB + 8 * f + 4, hi);
    }
    if constexpr (RAW == 6 && F16 == 1) {
        k3_scales(block);
    }
}

}  // namespace gguf_prep
