// SPDX-License-Identifier: MIT

// Q8_0 and Q4_0 blocks of a quantized KV cache: the quantizers of ggml's CPU backend on x86 (quantize_row_q8_0's AVX
// path, quantize_row_q4_0_ref), and where one block lands in the GGUF decoder's records (gguf-pack.hpp). Shared by the
// K/V writer kernel and the host tests. Every float operation is one IEEE operation, so a core without an FPU (soft
// float) and the host give the same bits.

#pragma once

#include <cstdint>
#include <cstring>

namespace kvq {

constexpr std::uint32_t TYPE_Q4_0 = 2;  // ggml_type values
constexpr std::uint32_t TYPE_Q8_0 = 8;

inline std::uint32_t bits_of(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float float_of(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ggml_compute_fp32_to_fp16 in integer operations: round to nearest even, subnormal halves included, inf past the
// largest half, NaN as 0x7E00.
inline std::uint16_t fp32_to_fp16(float f) {
    const std::uint32_t w = bits_of(f);
    const std::uint32_t sign = (w >> 16) & 0x8000u;
    const std::uint32_t a = w & 0x7FFFFFFFu;
    if (a > 0x7F800000u) {
        return static_cast<std::uint16_t>(sign | 0x7E00u);
    }
    if (a >= 0x38800000u) {  // a normal half or past it: exponent rebased, 13 bits rounded off
        const std::uint32_t m = a - 0x38000000u;
        const std::uint32_t r = (m + 0x0FFFu + ((m >> 13) & 1u)) >> 13;
        return static_cast<std::uint16_t>(sign | (r < 0x7C00u ? r : 0x7C00u));
    }
    if (a < 0x33000000u) {  // at most 2^-25: rounds to zero
        return static_cast<std::uint16_t>(sign);
    }
    const std::uint32_t e = a >> 23, m = (a & 0x7FFFFFu) | 0x800000u, shift = 126 - e;
    std::uint32_t r = m >> shift;
    const std::uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1))) {
        r++;
    }
    return static_cast<std::uint16_t>(sign | r);
}

// The int8 the AVX path stores for v: nearest integer, ties to even (_mm256_round_ps), converted to int32
// (_mm256_cvtps_epi32: INT32_MIN for NaN and out of range) and saturated to int8 by the packs.
inline std::int8_t round_even_int8(float v) {
    const std::uint32_t u = bits_of(v);
    const std::int32_t e = static_cast<std::int32_t>((u >> 23) & 0xFF);
    if (e < 126) {
        return 0;
    }
    if (e >= 158) {
        return -128;
    }
    const std::uint32_t m = (u & 0x7FFFFFu) | 0x800000u;
    const std::int32_t frac = 150 - e;
    std::uint32_t q;
    if (frac > 0) {
        q = m >> frac;
        const std::uint32_t rem = m & ((1u << frac) - 1);
        const std::uint32_t half = 1u << (frac - 1);
        if (rem > half || (rem == half && (q & 1))) {
            q++;
        }
    } else {
        q = m << -frac;
    }
    if (u >> 31) {
        return q >= 128 ? -128 : static_cast<std::int8_t>(-static_cast<std::int32_t>(q));
    }
    return q >= 127 ? 127 : static_cast<std::int8_t>(q);
}

// x * id rounded to FP32 (nearest even), as sign, 24-bit significand m and exponent e (value m * 2^e), from hi, the top
// 32 bits of the product of the significands each shifted to [2^31, 2^32), sticky (whether any lower bit is set) and the
// biased exponents' sum. False for a product outside the normal range.
inline bool round_product(std::uint32_t hi, std::uint32_t sticky, std::int32_t exponents, std::uint32_t * m,
                          std::int32_t * e) {
    // hi in [2^30, 2^32): keep 24 bits
    const std::uint32_t top = hi >> 31;
    const std::uint32_t shift = 7 + top;
    std::uint32_t r = hi >> shift;
    r += ((hi & ((1u << shift) - 1)) + (1u << (shift - 1)) - 1 + ((r & 1) | sticky)) >> shift;  // nearest, ties to even
    const std::uint32_t carry = r >> 24;
    r >>= carry;
    const std::int32_t exp = exponents - 300 + 23 + static_cast<std::int32_t>(top + carry);
    // the biased exponent of the product, exp + 23 + 127, must be a normal one
    if (exp + 150 <= 0 || exp + 150 >= 0xFF) {
        return false;
    }
    *m = r;
    *e = exp;
    return true;
}

// x * id rounded to FP32 for x and id both normal (see round_product); false otherwise (zero, subnormal, inf or NaN).
// 32-bit operations only: the product's top 32 bits by a high multiply, the rest as a sticky bit.
inline bool mul_fp32(std::uint32_t x, std::uint32_t id, std::uint32_t * sign, std::uint32_t * m, std::int32_t * e) {
    const std::uint32_t ex = (x >> 23) & 0xFF, ei = (id >> 23) & 0xFF;
    if (ex == 0 || ex == 0xFF || ei == 0 || ei == 0xFF) {
        return false;
    }
    const std::uint32_t a = ((x & 0x7FFFFFu) | 0x800000u) << 8, b = ((id & 0x7FFFFFu) | 0x800000u) << 8;
    const std::uint32_t hi = static_cast<std::uint32_t>((static_cast<std::uint64_t>(a) * b) >> 32);
    *sign = (x ^ id) >> 31;
    return round_product(hi, a * b != 0, static_cast<std::int32_t>(ex + ei), m, e);
}

// x * id without the float multiply where both are normal.
inline float mul(float x, float id) {
    std::uint32_t sign, m;
    std::int32_t e;
    if (!mul_fp32(bits_of(x), bits_of(id), &sign, &m, &e)) {
        return x * id;
    }
    return float_of(sign << 31 | static_cast<std::uint32_t>(e + 150) << 23 | (m & 0x7FFFFFu));
}

// round_even_int8 of the normal float sign, m * 2^e.
inline std::int8_t round_int8(std::uint32_t sign, std::uint32_t m, std::int32_t e) {
    std::uint32_t q;
    if (e >= 8) {
        return -128;  // at least 2^31: _mm256_cvtps_epi32 gives INT32_MIN
    }
    if (e >= 0) {
        q = 128;  // at least 2^23: saturates
    } else if (e < -25) {
        q = 0;
    } else {
        const std::uint32_t frac = static_cast<std::uint32_t>(-e);
        q = m >> frac;
        q += ((m & ((1u << frac) - 1)) + (1u << (frac - 1)) - 1 + (q & 1)) >> frac;  // nearest, ties to even
    }
    if (sign) {
        return q >= 128 ? -128 : static_cast<std::int8_t>(-static_cast<std::int32_t>(q));
    }
    return q >= 127 ? 127 : static_cast<std::int8_t>(q);
}

// round_even_int8(x * id) without the float multiply where both are normal.
inline std::int8_t mul_round_int8(float x, float id) {
    std::uint32_t sign, m;
    std::int32_t e;
    if (!mul_fp32(bits_of(x), bits_of(id), &sign, &m, &e)) {
        return round_even_int8(x * id);
    }
    return round_int8(sign, m, e);
}

// Divisions by a constant stay divisions: kernels build with -ffast-math, whose reciprocal rewrite changes the rounding.
inline float divide(float a, float b) {
    volatile float divisor = b;
    return a / divisor;
}

// One block of 32 values: d as fp16 bits and the 32 codes (Q8_0: the int8 as a byte; Q4_0: the nibble 0..15). NARROW:
// every value has a BF16's 8-bit significand (low 16 bits zero), so x * id is one 32-bit product.
template <bool NARROW = false>
inline void quantize_q8_0(const float * x, std::uint16_t * d, std::uint8_t * q) {
    std::uint32_t amax = 0;
    for (int j = 0; j < 32; ++j) {
        const std::uint32_t a = bits_of(x[j]) & 0x7FFFFFFFu;
        amax = a > amax ? a : amax;
    }
    const float max = float_of(amax);
    *d = fp32_to_fp16(divide(max, 127.0f));
    const float id = amax != 0 ? divide(127.0f, max) : 0.0f;
    const std::uint32_t ib = bits_of(id), ei = (ib >> 23) & 0xFF;
    const std::uint32_t mi = (ib & 0x7FFFFFu) | 0x800000u;
    const bool id_normal = ei != 0 && ei != 0xFF;
    for (int j = 0; j < 32; ++j) {
        const std::uint32_t xb = bits_of(x[j]), ex = (xb >> 23) & 0xFF;
        std::uint32_t m;
        std::int32_t e;
        if (NARROW && id_normal && ex != 0 && ex != 0xFF &&
            round_product((((xb >> 16) & 0x7Fu) | 0x80u) * mi, 0, static_cast<std::int32_t>(ex + ei), &m, &e)) {
            q[j] = static_cast<std::uint8_t>(round_int8((xb ^ ib) >> 31, m, e));
        } else {
            q[j] = static_cast<std::uint8_t>(mul_round_int8(x[j], id));
        }
    }
}

template <bool NARROW = false>
inline void quantize_q4_0(const float * x, std::uint16_t * d, std::uint8_t * q) {
    std::uint32_t amax = 0;
    float max = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const std::uint32_t a = bits_of(x[j]) & 0x7FFFFFFFu;
        if (a > amax) {
            amax = a;
            max = x[j];
        }
    }
    const float dv = divide(max, -8.0f);
    const float id = dv != 0.0f ? divide(1.0f, dv) : 0.0f;
    *d = fp32_to_fp16(dv);
    const std::uint32_t ib = bits_of(id), ei = (ib >> 23) & 0xFF;
    const std::uint32_t mi = (ib & 0x7FFFFFu) | 0x800000u;
    const bool id_normal = ei != 0 && ei != 0xFF;
    for (int j = 0; j < 32; ++j) {
        // x * id rounded on its own, then + 8.5 rounded, as ggml does: no fused multiply-add
        const std::uint32_t xb = bits_of(x[j]), ex = (xb >> 23) & 0xFF;
        float x0;
        std::uint32_t m;
        std::int32_t e;
        if (NARROW && id_normal && ex != 0 && ex != 0xFF &&
            round_product((((xb >> 16) & 0x7Fu) | 0x80u) * mi, 0, static_cast<std::int32_t>(ex + ei), &m, &e)) {
            x0 = float_of(((xb ^ ib) & 0x80000000u) | static_cast<std::uint32_t>(e + 150) << 23 | (m & 0x7FFFFFu));
        } else {
            x0 = mul(x[j], id);
        }
        const std::int32_t v = static_cast<std::int8_t>(x0 + 8.5f);
        q[j] = static_cast<std::uint8_t>(v < 15 ? v : 15);
    }
}

// Bytes of one record (one 32-row tile by one 32-column K tile): the codes page, then the 64-byte scale page.
constexpr std::uint32_t code_bytes(std::uint32_t type) { return type == TYPE_Q8_0 ? 1024 : 512; }
constexpr std::uint32_t record_bytes(std::uint32_t type) { return code_bytes(type) + 64; }

// Writes row n (0..31) of a record: its d and its 32 codes at the decoder's lane positions (gguf_pack's pair16 and
// pack_codes for one column). The other rows' bits are kept.
inline void place(std::uint32_t type, std::uint8_t * record, std::uint32_t n, std::uint16_t d, const std::uint8_t * q) {
    const std::uint32_t B = type == TYPE_Q8_0 ? 8 : 4;
    const std::uint32_t F = 32 / B;
    const std::uint32_t c = (n % 16) / 2, h = n / 16, odd = n % 2;
    for (std::uint32_t o = 0; o < 32; ++o) {
        if ((o / 8) % 2 != h || o % 2 != odd) {
            continue;
        }
        const std::uint32_t v = o / F, j = o % F;
        for (std::uint32_t r = 0; r < 4; ++r) {
            const std::uint32_t k = 16 * (o / 16) + 4 * ((o / 2) % 4) + r;
            const std::uint32_t word = (4 * (v / 2) + r) * 16 + 2 * c + v % 2;
            const std::uint32_t bit = 32 * word + B * j;
            std::uint8_t & byte = record[bit / 8];
            const std::uint32_t mask = ((1u << B) - 1) << (bit % 8);
            byte = static_cast<std::uint8_t>((byte & ~mask) | ((static_cast<std::uint32_t>(q[k]) << (bit % 8)) & mask));
        }
    }
    std::uint8_t * scale = record + code_bytes(type) + 4 * (2 * c + h) + 2 * odd;
    scale[0] = static_cast<std::uint8_t>(d & 0xFF);
    scale[1] = static_cast<std::uint8_t>(d >> 8);
}

// place() for one type, unrolled: code k = 16 a + 4 b + r of row n lands in byte 4 word + (Q8_0) 2 (b % 2) + n % 2, or
// (Q4_0) the n % 2 nibble of byte 4 word + b.
inline void place_q8_0(std::uint8_t * record, std::uint32_t n, std::uint16_t d, const std::uint8_t * q) {
    const std::uint32_t c = (n % 16) / 2, h = n / 16, odd = n % 2;
    for (std::uint32_t a = 0; a < 2; ++a) {
        for (std::uint32_t b = 0; b < 4; ++b) {
            for (std::uint32_t r = 0; r < 4; ++r) {
                record[4 * (64 * (2 * a + h) + 16 * r + 2 * c + (b >> 1)) + 2 * (b & 1) + odd] = q[16 * a + 4 * b + r];
            }
        }
    }
    std::uint8_t * scale = record + 1024 + 4 * (2 * c + h) + 2 * odd;
    scale[0] = static_cast<std::uint8_t>(d & 0xFF);
    scale[1] = static_cast<std::uint8_t>(d >> 8);
}

inline void place_q4_0(std::uint8_t * record, std::uint32_t n, std::uint16_t d, const std::uint8_t * q) {
    const std::uint32_t c = (n % 16) / 2, h = n / 16, odd = n % 2;
    const std::uint32_t shift = 4 * odd, keep = odd ? 0x0Fu : 0xF0u;
    for (std::uint32_t a = 0; a < 2; ++a) {
        for (std::uint32_t r = 0; r < 4; ++r) {
            std::uint8_t * word = record + 4 * ((4 * a + r) * 16 + 2 * c + h);
            for (std::uint32_t b = 0; b < 4; ++b) {
                word[b] = static_cast<std::uint8_t>((word[b] & keep) | (q[16 * a + 4 * b + r] << shift));
            }
        }
    }
    std::uint8_t * scale = record + 512 + 4 * (2 * c + h) + 2 * odd;
    scale[0] = static_cast<std::uint8_t>(d & 0xFF);
    scale[1] = static_cast<std::uint8_t>(d >> 8);
}

// The block a quantizer gives, as ggml stores it (2 + 32 or 2 + 16 bytes).
inline void to_ggml(std::uint32_t type, std::uint16_t d, const std::uint8_t * q, std::uint8_t * block) {
    block[0] = static_cast<std::uint8_t>(d & 0xFF);
    block[1] = static_cast<std::uint8_t>(d >> 8);
    if (type == TYPE_Q8_0) {
        std::memcpy(block + 2, q, 32);
    } else {
        for (int j = 0; j < 16; ++j) {
            block[2 + j] = static_cast<std::uint8_t>(q[j] | (q[j + 16] << 4));
        }
    }
}

}  // namespace kvq
