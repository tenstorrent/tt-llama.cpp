// SPDX-License-Identifier: MIT

#include <cstdint>
// The MoE router of build_moe_ffn for the token rows [first, last) of this core: the gate over a row's E logits, the k
// largest selection scores (gate probabilities plus an optional selection bias), their probabilities as weights, then
// optionally a softmax over the k weights, normalization by max(sum, clamp_min) or sum + clamp_min and a scale. A row is read as its two
// 16-wide face rows of every tile of the logits' tile row, so a core reads only its rows.
//
// Selection compares the FLOAT32 scores as integers (sign-folded bits order as the floats do); without a bias the
// logits are compared directly since every gate is monotone. Grouped experts (DeepSeek V3) keep the groups whose two
// largest scores add up largest. exp(-d) for d >= 0 is computed in fixed point (Q32 argument, 64-entry table of
// 2^(-a/64), degree-4 series) to about 2^-29 before its one rounding to FLOAT32; values below 2^-126 flush to zero. The
// per-pick operations are FLOAT32 arithmetic.
//
// Writes, per row, the k ids (UINT32) and k weights (FLOAT32) into the row of the [T, k] TILE outputs, zero past k; the
// core with the last row also zeroes the tile rows past T. Equal scores take the lower expert first. On request
// the k ids also as UINT16 into the row's page of a [T, k] ROW_MAJOR output.
//
// Compile args: 0 E, 1 k, 2 Et (logit tiles per row), 3 Kt (output tiles per row), 4 the logits are BFLOAT16 (else
//               FLOAT32), 5 gate (0 identity, 1 softmax, 2 sigmoid, 3 sqrt(softplus)), 6 a selection bias, 7 a softmax over the k weights,
//               8 the normalization (1: by max(sum, clamp_min), 2: by sum + clamp_min), 9 the softmax's row sum is needed (else its weights are normalized and its
//               clamp cannot bind), 10 a scale, 11 the expert groups (1: none), 12 the groups kept, 13 the UINT16 ids
//               rows, 14 their page stride, 15 the pruned sigmoid router (route_row_fast) where it applies, then the
//               TensorAccessorArgs of the logits, the bias (the logits' when there is none), the ids, the weights and the
//               UINT16 ids (the ids' when there are none).
// Runtime args: 0 logits, 1 bias, 2 ids, 3 weights (DRAM addresses), 4 first row, 5 last row (exclusive), 6 T,
//               7 clamp_min (FLOAT32 bits), 8 scale (FLOAT32 bits), 9 this core zeroes the tile rows past T,
//               10 the UINT16 ids (DRAM address).

#ifndef TOPK_MOE_HOST_TEST
#define TOPK_MOE_L1 tt_l1_ptr
#else
#define TOPK_MOE_L1
#endif
// Phase zones for the device profiler where TOPK_MOE_ZONES is defined (kernel_profiler.hpp's DeviceZoneScopedN).
#if defined(TOPK_MOE_ZONES) && !defined(TOPK_MOE_HOST_TEST)
#include "api/debug/kernel_profiler.hpp"
#define TM_ZONE(name) DeviceZoneScopedN(name)
#else
#define TM_ZONE(name)
#endif

namespace topk_moe {

inline float as_float(uint32_t u) { union { uint32_t u; float f; } c; c.u = u; return c.f; }
inline uint32_t as_bits(float f) { union { uint32_t u; float f; } c; c.f = f; return c.u; }

// The bits of a FLOAT32 as an unsigned key that orders as the value does.
inline uint32_t order_key(uint32_t u) { return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

// A FLOAT32 in Q32 fixed point, saturated at 2^62 in magnitude (|x| >= 2^30, inf, NaN); below 2^-32 it is 0.
inline int64_t to_q32(uint32_t u) {
    const int32_t e = (int32_t) ((u >> 23) & 0xFF);
    if (e == 0) {
        return 0;
    }
    const int64_t m = (int64_t) ((u & 0x7FFFFFu) | 0x800000u);
    const int32_t shift = e - 118;   // the value is m 2^(e - 150), so m 2^(e - 118) in Q32
    int64_t v;
    if (shift >= 39) {
        v = (int64_t) 1 << 62;
    } else if (shift >= 0) {
        v = m << shift;
    } else if (shift > -25) {
        v = m >> -shift;
    } else {
        v = 0;
    }
    return (u & 0x80000000u) ? -v : v;
}

// 2^(-a/64) in Q31, a = 0 .. 63.
constexpr uint32_t exp2_table[64] = {
    2147483648u, 2124350982u, 2101467502u, 2078830522u, 2056437387u, 2034285470u, 2012372174u, 1990694927u,
    1969251188u, 1948038440u, 1927054196u, 1906295993u, 1885761398u, 1865448001u, 1845353420u, 1825475297u,
    1805811301u, 1786359126u, 1767116489u, 1748081133u, 1729250827u, 1710623359u, 1692196547u, 1673968228u,
    1655936265u, 1638098541u, 1620452965u, 1602997467u, 1585730000u, 1568648537u, 1551751076u, 1535035634u,
    1518500250u, 1502142985u, 1485961921u, 1469955159u, 1454120821u, 1438457051u, 1422962010u, 1407633882u,
    1392470869u, 1377471191u, 1362633090u, 1347954824u, 1333434672u, 1319070932u, 1304861917u, 1290805962u,
    1276901417u, 1263146652u, 1249540052u, 1236080024u, 1222764986u, 1209593378u, 1196563654u, 1183674286u,
    1170923762u, 1158310587u, 1145833280u, 1133490379u, 1121280436u, 1109202018u, 1097253708u, 1085434106u,
};

// 2^-f for a Q32 fraction f in [0, 1), in Q31: 2^(-a/64) e^-y, y = (f - a/64) ln 2 < ln 2 / 64, the series in Q31.
inline uint32_t exp2_neg_frac(uint32_t f) {
    constexpr uint32_t ln2_q32 = 2977044472u;
    const uint32_t y = (uint32_t) ((((uint64_t) (f & 0x03FFFFFFu)) * ln2_q32) >> 33);
    const uint32_t y2 = (uint32_t) (((uint64_t) y * y) >> 31);
    const uint32_t y3 = (uint32_t) (((uint64_t) y2 * y) >> 31);
    const uint32_t y4 = (uint32_t) (((uint64_t) y3 * y) >> 31);
    const uint32_t series = 2147483648u - y + (y2 >> 1) - y3 / 6 + y4 / 24;
    return (uint32_t) (((uint64_t) exp2_table[f >> 26] * series) >> 31);
}

// exp(-d) for d >= 0 in Q32, as R 2^-(31 + n) with R in [2^30, 2^31]. False past d = 104 (below 2^-150).
inline bool exp_neg(uint64_t d, uint32_t & r, uint32_t & n) {
    if (d >= ((uint64_t) 104 << 32)) {
        return false;
    }
    // t = d log2(e) = d + d (log2(e) - 1), the second term as d's two words times (log2(e) - 1) in Q32
    constexpr uint32_t log2e_minus_1 = 1901360723u;
    const uint32_t dh = (uint32_t) (d >> 32);
    const uint32_t dl = (uint32_t) d;
    const uint64_t t = d + (uint64_t) dh * log2e_minus_1 + (((uint64_t) dl * log2e_minus_1) >> 32);
    n = (uint32_t) (t >> 32);
    r = exp2_neg_frac((uint32_t) t);
    return true;
}

// R 2^-(31 + n) as FLOAT32 bits, round to nearest; 0 below 2^-126.
inline uint32_t exp_bits(uint32_t r, int32_t n) {
    uint32_t mantissa = (r + 64) >> 7;      // 24 bits, the leading one at bit 23 (2^24 when r rounds up to 2^31)
    int32_t exponent = 126 - n;
    if (mantissa >= (1u << 24)) {
        mantissa >>= 1;
        exponent += 1;
    }
    if (exponent <= 0) {
        return 0;
    }
    return ((uint32_t) exponent << 23) | (mantissa & 0x7FFFFFu);
}

// exp(-d) in Q40 for a sum of at most 2^23 terms.
inline uint64_t exp_q40(uint32_t r, uint32_t n) {
    return n <= 9 ? (uint64_t) r << (9 - n) : (n < 41 ? (uint64_t) (r >> (n - 9)) : 0);
}

// exp(x - m) for x <= m (Q32 operands), FLOAT32 bits.
inline uint32_t exp_diff_bits(int64_t m, int64_t x) {
    uint32_t r, n;
    return exp_neg((uint64_t) (m - x), r, n) ? exp_bits(r, (int32_t) n) : 0u;
}

// exp(x) for x in [0, 88] (Q32), FLOAT32 bits: 2^t = 2^(n + 1) 2^-(1 - f), t = x log2(e) = n + f.
inline uint32_t exp_pos_bits(int64_t x) {
    constexpr uint32_t log2e_minus_1 = 1901360723u;
    const uint64_t d = (uint64_t) x;
    const uint64_t t = d + (uint64_t) (uint32_t) (d >> 32) * log2e_minus_1 + (((uint64_t) (uint32_t) d * log2e_minus_1) >> 32);
    const int32_t n = (int32_t) (t >> 32);
    const uint32_t f = (uint32_t) t;
    return f == 0 ? (uint32_t) (127 + n) << 23 : exp_bits(exp2_neg_frac(0u - f), -(n + 1));
}

// ln(1 + a/64) in Q59 and 2^62 / (1 + a/64), a = 0 .. 63.
constexpr uint64_t log_table[64] = {
    0ull, 8937555034375140ull, 17738653504660993ull, 26407399603270641ull,
    34947715100412570ull, 43363349997457029ull, 51657892413790813ull, 59834777772403483ull,
    67897297343059759ull, 75848606196229526ull, 83691730615882293ull, 91429575014732262ull,
    99064928391478589ull, 106600470365966482ull, 114038776824949575ull, 121382325208219438ull,
    128633499462246939ull, 135794594686119519ull, 142867821492429481ull, 149855310103845996ull,
    156759114204365248ull, 163581214562659508ull, 170323522443519508ull, 176987882822090041ull,
    183576077414422608ull, 190089827536799137ull, 196530796805306698ull, 202900593686255065ull,
    209200773907218644ull, 215432842737743981ull, 221598257148087127ull, 227698427853725527ull,
    233734721252821374ull, 239708461263292722ull, 245620931065670738ull, 251473374757482367ull,
    257266998924493878ull, 263002974133779116ull, 268682436353233944ull, 274306488301842684ull,
    279876200734711190ull, 285392613666612187ull, 290856737537540018ull, 296269554323542036ull,
    301632018595881134ull, 306945058531386815ull, 312209576876669546ull, 317426451868703667ull,
    322596538114126863ull, 327720667429458081ull, 332799649644299963ull, 337834273369465582ull,
    342825306731851656ull, 347773498077770950ull, 352679576646354538ull, 357544253214539433ull,
    362368220715068313ull, 367152154828845215ull, 371896714552913601ull, 376602542745250855ull,
    381270266647505596ull, 385900498386740816ull, 390493835457186623ull, 395050861182950748ull,
};
constexpr uint64_t inv_table[64] = {
    4611686018427387904ull, 4540737002759274244ull, 4471937957262921604ull, 4405192614617206356ull,
    4340410370284600380ull, 4277505872164533708ull, 4216398645419326084ull, 4157012749004969378ull,
    4099276460824344804ull, 4043121988758257888ull, 3988485205126389539ull, 3935305402391371011ull,
    3883525068149379288ull, 3833089677653932803ull, 3783947502299395203ull, 3736049432650035770ull,
    3689348814741910323ull, 3643801298510528714ull, 3599364697309180803ull, 3555998857582564167ull,
    3513665537849438403ull, 3472328296227680304ull, 3431952385806428208ull, 3392504657233940527ull,
    3353953467947191203ull, 3316268597520818268ull, 3279421168659475843ull, 3243383573399481603ull,
    3208129404123400281ull, 3173633389025299203ull, 3139871331695242828ull, 3106820054519503430ull,
    3074457345618258603ull, 3042761909065493050ull, 3011713318156661488ull, 2981291971508614403ull,
    2951479051793528259ull, 2922256486924285405ull, 2893606913523066920ull, 2865513642517988601ull,
    2837960626724546402ull, 2810932430279550722ull, 2784414199805215338ull, 2758391637190213326ull,
    2732850973882896536ull, 2707778946599567210ull, 2683162774357752962ull, 2658990136750926359ull,
    2635249153387078802ull, 2611928364419051556ull, 2589016712099586192ull, 2566503523298720225ull,
    2544378492925455395ull, 2522631668199596802ull, 2501253433723329033ull, 2480234497305485932ull,
    2459565876494606882ull, 2439238885779775420ull, 2419245124420924802ull, 2399576464872787202ull,
    2380225041768974402ull, 2361183241434822607ull, 2342443691899625602ull, 2323999253380730912ull,
};

// The high 64 bits of a * b.
inline uint64_t mul_hi64(uint64_t a, uint64_t b) {
    const uint64_t al = (uint32_t) a, ah = a >> 32, bl = (uint32_t) b, bh = b >> 32;
    const uint64_t p0 = al * bl, p1 = al * bh, p2 = ah * bl, p3 = ah * bh;
    const uint64_t mid = (p0 >> 32) + (uint32_t) p1 + (uint32_t) p2;
    return p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
}

// 1 - r/2 + r^2/3 - r^3/4 + r^4/5 in Q31 for r < 2^-6 in Q31 (the series of log1p(r) / r, to within 2^-36).
inline uint32_t log1p_factor(uint32_t r) {
    const uint32_t r2 = (uint32_t) (((uint64_t) r * r) >> 31);
    const uint32_t r3 = (uint32_t) (((uint64_t) r2 * r) >> 31);
    const uint32_t r4 = (uint32_t) (((uint64_t) r3 * r) >> 31);
    return 2147483648u - (r >> 1) + r2 / 3 - (r3 >> 2) + r4 / 5;
}

// v 2^shift as FLOAT32 bits, v > 0, rounded to nearest; 0 below 2^-126.
inline uint32_t fixed_bits(uint64_t v, int32_t shift) {
    const int32_t top = 63 - __builtin_clzll(v);
    uint64_t mantissa = top > 23 ? (v + ((uint64_t) 1 << (top - 24))) >> (top - 23) : v << (23 - top);
    int32_t exponent = top + shift + 127;
    if (mantissa >= (1u << 24)) {
        mantissa >>= 1;
        exponent += 1;
    }
    return exponent <= 0 ? 0u : ((uint32_t) exponent << 23) | ((uint32_t) mantissa & 0x7FFFFFu);
}

// log1p(e) for a finite e > 0 (ggml-cpu's log1pf), rounded once: e F(e) relative to e below 2^-6, else n ln 2 +
// ln(c) + r F(r) with 1 + e = m 2^n exact in Q32, c = 1 + a/64 the table point below m and r = (m - c) / c < 2^-6.
inline float log1p_pos(float e) {
    const uint32_t b = as_bits(e);
    const int32_t ee = (int32_t) ((b >> 23) & 0xFF);
    const uint64_t me = ee == 0 ? (b & 0x7FFFFFu) : ((b & 0x7FFFFFu) | 0x800000u);
    const int32_t scale = (ee == 0 ? 1 : ee) - 150;   // e = me 2^scale
    if (scale + 24 <= -6) {
        const int32_t s31 = scale + 31;
        const uint32_t r = s31 >= 0 ? (uint32_t) (me << s31) : (s31 > -25 ? (uint32_t) (me >> -s31) : 0u);
        return as_float(fixed_bits(me * log1p_factor(r), scale - 31));
    }
    const uint64_t w = ((uint64_t) 1 << 32) + (me << (scale + 32));   // 1 + e in Q32, e < 2^30
    const int32_t n = 31 - __builtin_clzll(w);
    const uint64_t m = w << (30 - n);                                   // Q62, in [1, 2)
    const uint32_t a = (uint32_t) (m >> 56) & 63;
    const uint64_t r = mul_hi64(m - (((uint64_t) 64 + a) << 56), inv_table[a]);   // Q60
    const uint64_t rf = mul_hi64(r, (uint64_t) log1p_factor((uint32_t) (r >> 29)) << 32);   // Q59
    return as_float(fixed_bits((uint64_t) n * 399572145162582989ull + log_table[a] + rf, -59));
}

// sqrt(v) for a normal v > 0, rounded to nearest: the integer square root of the mantissa scaled to an even exponent.
inline float sqrt_pos(float v) {
    const uint32_t b = as_bits(v);
    int32_t e = (int32_t) ((b >> 23) & 0xFF) - 150;   // v = m 2^e
    uint64_t m = (b & 0x7FFFFFu) | 0x800000u;
    if (e & 1) {
        m <<= 1;
        e -= 1;
    }
    m <<= 26;                                        // m in [2^49, 2^51): its root in [2^24.5, 2^25.5)
    e -= 26;
    uint64_t root = 0, bit = (uint64_t) 1 << 50, rem = m;
    while (bit > rem) {
        bit >>= 2;
    }
    while (bit != 0) {
        if (rem >= root + bit) {
            rem -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    // root has 25 or 26 bits; keep 24, rounding on the dropped bits (a tie cannot occur for a root of a float)
    const uint32_t drop = root >= ((uint64_t) 1 << 25) ? 2 : 1;
    uint32_t mantissa = (uint32_t) ((root + ((uint64_t) 1 << (drop - 1))) >> drop);
    int32_t exponent = e / 2 + (int32_t) drop + 150;
    if (mantissa >= (1u << 24)) {
        mantissa >>= 1;
        exponent += 1;
    }
    return as_float(((uint32_t) exponent << 23) | (mantissa & 0x7FFFFFu));
}

// sigmoid(x) = 1 / (1 + exp(-x)), as e / (1 + e) with e = exp(x) for x < 0.
inline float sigmoid(uint32_t u) {
    const int64_t x = to_q32(u);
    const float e = as_float(exp_diff_bits(0, x < 0 ? x : -x));
    return x < 0 ? e / (1.0f + e) : 1.0f / (1.0f + e);
}

// sqrt(softplus(x)) as ggml-cpu computes it: x past 20, else log1p(exp(x)) of the FLOAT32 exp.
inline float sqrt_softplus(uint32_t u) {
    const float x = as_float(u);
    float v = x;
    if (!(x > 20.0f)) {
        const int64_t q = to_q32(u);
        const float e = as_float(q < 0 ? exp_diff_bits(0, q) : exp_pos_bits(q));
        v = e > 0.0f ? log1p_pos(e) : 0.0f;
    }
    return v > as_float(0x00800000u) ? sqrt_pos(v) : 0.0f;
}

// The k largest keys of a row in descending order (equal keys: lower index first), insertion into the kept window.
struct picks {
    uint32_t * key;
    uint32_t * id;
    uint32_t count;

    void offer(uint32_t k_cap, uint32_t candidate, uint32_t index) {
        if (count == k_cap && candidate <= key[k_cap - 1]) {
            return;
        }
        uint32_t j = count < k_cap ? count++ : k_cap - 1;
        while (j > 0 && key[j - 1] < candidate) {
            key[j] = key[j - 1];
            id[j] = id[j - 1];
            j--;
        }
        key[j] = candidate;
        id[j] = index;
    }
};

// One row: x the E logits (FLOAT32 bits, overwritten with the scores where they are formed), bias the E selection
// biases (or null), p scratch of E words, wk scratch of k floats, g scratch of 3 x groups words. Fills ids[0 .. k) and
// weights[0 .. k) (FLOAT32 bits).
struct row_params {
    uint32_t experts;
    uint32_t k;
    uint32_t gate;          // 0 identity, 1 softmax, 2 sigmoid, 3 sqrt(softplus)
    bool weight_softmax;
    bool norm;
    bool norm_add;          // sum + clamp_min, else max(sum, clamp_min)
    bool need_sum;
    bool scaled;
    float clamp_min;
    float scale;
    uint32_t groups;        // the expert groups (1: none); a group's score is the sum of its two largest scores
    uint32_t groups_used;   // the groups kept, the largest scores first
};

// floor(ma 2^s / mb) for 24-bit mantissas ma, mb in [2^23, 2^24) and s in {25, 26} with the quotient below 2^26, and
// whether a remainder is left: one 32-bit divide for a 15-bit reciprocal, one Newton step to ~2^-28, the quotient by a
// multiply, then at most a few exact corrections against the 64-bit dividend.
inline uint32_t div_mant(uint32_t ma, uint32_t mb, uint32_t s, bool & inexact) {
    const uint32_t y0 = (0xFFFFFFFFu / (mb >> 8)) << 14;   // ~ 2^54 / mb, below 2^31
    const int64_t e = (int64_t) ((uint64_t) 1 << 54) - (int64_t) ((uint64_t) mb * y0);
    const int64_t corr = ((int64_t) y0 * (e >> 22)) >> 32;   // y0 e / 2^54
    const uint32_t y = (uint32_t) ((int64_t) y0 + corr);
    uint32_t q = (uint32_t) (((uint64_t) ma * y) >> (54 - s));
    const uint64_t n = (uint64_t) ma << s;
    uint64_t p = (uint64_t) q * mb;
    while (p > n) {
        q--;
        p -= mb;
    }
    uint64_t r = n - p;
    while (r >= mb) {
        q++;
        r -= mb;
    }
    inexact = r != 0;
    return q;
}

// FLOAT32 add, multiply and divide of two positive normal operands, rounded to nearest even, in integer arithmetic (the
// soft-float routines' results); any other operand or a result outside the normal range takes the float operation.
inline bool pos_normal(uint32_t a) {
    return a - 0x00800000u < 0x7F000000u;   // exponent field 1 .. 254, sign clear
}

// m 2^(e - 150) for a 64-bit m > 0, rounded to 24 bits; false outside the normal range.
inline bool round_pack(uint64_t m, int32_t e, bool sticky, uint32_t & out) {
    const int32_t drop = (63 - __builtin_clzll(m)) - 23;
    uint64_t q = m;
    if (drop > 0) {
        q = m >> drop;
        const uint64_t rem = m & (((uint64_t) 1 << drop) - 1), half = (uint64_t) 1 << (drop - 1);
        if (rem > half || (rem == half && (sticky || (q & 1)))) {
            q++;
        }
        e += drop;
    } else if (drop < 0) {
        q = m << -drop;
        e += drop;
    }
    if (q == (1u << 24)) {
        q >>= 1;
        e++;
    }
    if (e <= 0 || e >= 255) {
        return false;
    }
    out = ((uint32_t) e << 23) | ((uint32_t) q & 0x7FFFFFu);
    return true;
}

// x < y as IEEE compares (false with a NaN, -0 equals +0), on the bits.
inline bool less_f(float x, float y) {
    const uint32_t a = as_bits(x), b = as_bits(y);
    if ((a & 0x7FFFFFFFu) > 0x7F800000u || (b & 0x7FFFFFFFu) > 0x7F800000u || ((a | b) & 0x7FFFFFFFu) == 0) {
        return false;
    }
    return order_key(a) < order_key(b);
}

inline float add_pos(float x, float y) {
    uint32_t a = as_bits(x), b = as_bits(y), out;
    if (pos_normal(a) && pos_normal(b)) {
        if (a < b) {
            const uint32_t t = a; a = b; b = t;
        }
        const int32_t ea = (int32_t) (a >> 23), d = ea - (int32_t) (b >> 23);
        if (d >= 26) {
            return as_float(a);
        }
        const uint64_t m = ((uint64_t) ((a & 0x7FFFFFu) | 0x800000u) << d) + ((b & 0x7FFFFFu) | 0x800000u);
        if (round_pack(m, ea - d, false, out)) {
            return as_float(out);
        }
    }
    return x + y;
}

// x + y for normal operands of either sign (the selection score p + bias), else the float add.
inline float add_normal(float x, float y) {
    uint32_t a = as_bits(x), b = as_bits(y), out;
    if (pos_normal(a & 0x7FFFFFFFu) && pos_normal(b & 0x7FFFFFFFu)) {
        if ((a & 0x7FFFFFFFu) < (b & 0x7FFFFFFFu)) {
            const uint32_t t = a; a = b; b = t;
        }
        const int32_t ea = (int32_t) ((a >> 23) & 0xFF), d = ea - (int32_t) ((b >> 23) & 0xFF);
        if (d >= 26) {
            return as_float(a);
        }
        const uint64_t ma = (uint64_t) ((a & 0x7FFFFFu) | 0x800000u) << d, mb = (b & 0x7FFFFFu) | 0x800000u;
        const bool sub = ((a ^ b) & 0x80000000u) != 0;
        const uint64_t m = sub ? ma - mb : ma + mb;
        if (m == 0) {
            return 0.0f;
        }
        if (round_pack(m, ea - d, false, out)) {
            return as_float(out | (a & 0x80000000u));
        }
    }
    return x + y;
}

inline float mul_pos(float x, float y) {
    const uint32_t a = as_bits(x), b = as_bits(y);
    uint32_t out;
    if (pos_normal(a) && pos_normal(b)) {
        const uint64_t m = (uint64_t) ((a & 0x7FFFFFu) | 0x800000u) * ((b & 0x7FFFFFu) | 0x800000u);
        if (round_pack(m, (int32_t) (a >> 23) + (int32_t) (b >> 23) - 150, false, out)) {
            return as_float(out);
        }
    }
    return x * y;
}

inline float div_pos(float x, float y) {
    const uint32_t a = as_bits(x), b = as_bits(y);
    if (pos_normal(a) && pos_normal(b)) {
        const uint32_t ma = (a & 0x7FFFFFu) | 0x800000u, mb = (b & 0x7FFFFFu) | 0x800000u;
        const int32_t bits = ma >= mb ? 25 : 26;
        bool inexact;
        const uint32_t q = div_mant(ma, mb, (uint32_t) bits, inexact);
        uint32_t out;
        // q 2^(ea - eb - bits) = q 2^((ea - eb - bits + 150) - 150)
        if (round_pack(q, (int32_t) (a >> 23) - (int32_t) (b >> 23) - bits + 150, inexact, out)) {
            return as_float(out);
        }
    }
    return x / y;
}

// The optional softmax over the k weights, the normalization and the scale; the weights' FLOAT32 bits into `weights`.
template <bool Int = false>
inline void finish_weights(const row_params & rp, float * wk, uint32_t * weights) {
    const uint32_t k = rp.k;
    if (rp.weight_softmax) {
        uint32_t best = order_key(as_bits(wk[0]));
        float top_w = wk[0];
        for (uint32_t j = 1; j < k; j++) {
            if (order_key(as_bits(wk[j])) > best) {
                best = order_key(as_bits(wk[j]));
                top_w = wk[j];
            }
        }
        const int64_t m = to_q32(as_bits(top_w));
        float sum = 0.0f;
        for (uint32_t j = 0; j < k; j++) {
            wk[j] = as_float(exp_diff_bits(m, to_q32(as_bits(wk[j]))));
            sum += wk[j];
        }
        const float inv = 1.0f / sum;
        for (uint32_t j = 0; j < k; j++) {
            wk[j] = wk[j] * inv;
        }
    }
    if (rp.norm) {
        float sum = 0.0f;
        for (uint32_t j = 0; j < k; j++) {
            if constexpr (Int) {
                sum = j == 0 && pos_normal(as_bits(wk[0])) ? wk[0] : add_pos(sum, wk[j]);
            } else {
                sum += wk[j];
            }
        }
        if (rp.norm_add) {
            if constexpr (Int) {
                sum = add_pos(sum, rp.clamp_min);
            } else {
                sum += rp.clamp_min;
            }
        } else if constexpr (Int) {
            if (less_f(sum, rp.clamp_min)) {
                sum = rp.clamp_min;
            }
        } else if (sum < rp.clamp_min) {
            sum = rp.clamp_min;
        }
        // w * (1 / sum): what w / sum compiles to here (the kernels build with -freciprocal-math), written out so the
        // host build of this file forms the same values
        if constexpr (Int) {
            const float inv = div_pos(1.0f, sum);
            for (uint32_t j = 0; j < k; j++) {
                wk[j] = mul_pos(wk[j], inv);
            }
        } else {
            const float inv = 1.0f / sum;
            for (uint32_t j = 0; j < k; j++) {
                wk[j] = wk[j] * inv;
            }
        }
    }
    for (uint32_t j = 0; j < k; j++) {
        if constexpr (Int) {
            weights[j] = as_bits(rp.scaled ? mul_pos(wk[j], rp.scale) : wk[j]);
        } else {
            weights[j] = as_bits(rp.scaled ? wk[j] * rp.scale : wk[j]);
        }
    }
}

// Int (GGML_METALIUM_ROUTE_FAST): the weights' normalization and scale in integer arithmetic and the unscored pick
// against a threshold held in a register; the same picks and bits.
template <bool Int = false>
inline void route_row(const row_params & rp, uint32_t * x, const uint32_t * bias, uint32_t * p,
                      uint32_t * key, uint32_t * ids, float * wk, uint32_t * weights, uint32_t * g) {
    const uint32_t E = rp.experts, k = rp.k;
    picks top{key, ids, 0};
    uint32_t max_bits = 0;
    float inv_sum = 1.0f;
    // the scores are the gate's values (a bias or the group scores read them), or a monotone image of the logits
    const bool scored = bias != nullptr || rp.groups > 1;
    if (!scored) {
        TM_ZONE("TM-pick");
        if constexpr (Int) {
            // the first k fill the window; later keys enter only above its smallest (equal: the lower index stays)
            uint32_t i = 0;
            for (; i < E && top.count < k; i++) {
                top.offer(k, order_key(x[i]), i);
            }
            uint32_t floor_key = key[k - 1];
            for (; i < E; i++) {
                const uint32_t kk = order_key(x[i]);
                if (kk > floor_key) {
                    top.offer(k, kk, i);
                    floor_key = key[k - 1];
                }
            }
        } else {
            for (uint32_t i = 0; i < E; i++) {
                top.offer(k, order_key(x[i]), i);
            }
        }
        max_bits = x[ids[0]];
    } else {
        {
        TM_ZONE("TM-gate");
        // the gate over the whole row, then the scores
        if (rp.gate == 1) {
            uint32_t best = order_key(x[0]);
            max_bits = x[0];
            for (uint32_t i = 1; i < E; i++) {
                const uint32_t kk = order_key(x[i]);
                if (kk > best) {
                    best = kk;
                    max_bits = x[i];
                }
            }
            const int64_t m = to_q32(max_bits);
            uint64_t sum = 0;
            for (uint32_t i = 0; i < E; i++) {
                uint32_t r, n;
                if (exp_neg((uint64_t) (m - to_q32(x[i])), r, n)) {
                    sum += exp_q40(r, n);
                    p[i] = exp_bits(r, n);
                } else {
                    p[i] = 0;
                }
            }
            inv_sum = 1.0f / ((float) sum * as_float(0x2B800000u));   // 2^-40
            for (uint32_t i = 0; i < E; i++) {
                p[i] = as_bits(as_float(p[i]) * inv_sum);
            }
        } else if (rp.gate == 2) {
            for (uint32_t i = 0; i < E; i++) {
                p[i] = as_bits(sigmoid(x[i]));
            }
        } else if (rp.gate == 3) {
            for (uint32_t i = 0; i < E; i++) {
                p[i] = as_bits(sqrt_softplus(x[i]));
            }
        } else {
            for (uint32_t i = 0; i < E; i++) {
                p[i] = x[i];
            }
        }
        }
        {
        TM_ZONE("TM-bias");
        for (uint32_t i = 0; i < E; i++) {
            x[i] = bias != nullptr ? as_bits(as_float(p[i]) + as_float(bias[i])) : p[i];
        }
        }
        if (rp.groups > 1) {
            TM_ZONE("TM-group");
            // a group's score: its two largest scores added; the groups_used largest groups keep their experts
            const uint32_t per = E / rp.groups;
            picks kept{g, g + rp.groups, 0};
            for (uint32_t grp = 0; grp < rp.groups; grp++) {
                const uint32_t first = grp * per;
                uint32_t b1 = first, b2 = first + 1;   // per >= 2; equal scores: the lower expert first
                if (order_key(x[b2]) > order_key(x[b1])) {
                    b1 = first + 1;
                    b2 = first;
                }
                for (uint32_t i = first + 2; i < first + per; i++) {
                    const uint32_t kk = order_key(x[i]);
                    if (kk > order_key(x[b1])) {
                        b2 = b1;
                        b1 = i;
                    } else if (kk > order_key(x[b2])) {
                        b2 = i;
                    }
                }
                kept.offer(rp.groups_used, order_key(as_bits(as_float(x[b1]) + as_float(x[b2]))), grp);
            }
            uint32_t * keep = g + 2 * rp.groups;
            for (uint32_t grp = 0; grp < rp.groups; grp++) {
                keep[grp] = 0;
            }
            for (uint32_t j = 0; j < kept.count; j++) {
                keep[g[rp.groups + j]] = 1;
            }
            for (uint32_t i = 0; i < E; i++) {
                if (keep[i / per]) {
                    top.offer(k, order_key(x[i]), i);
                }
            }
        } else {
            TM_ZONE("TM-pick");
            for (uint32_t i = 0; i < E; i++) {
                top.offer(k, order_key(x[i]), i);
            }
        }
    }

    TM_ZONE("TM-wts");
    if (scored) {
        for (uint32_t j = 0; j < k; j++) {
            wk[j] = as_float(p[ids[j]]);
        }
    } else if (rp.gate == 1) {
        const int64_t m = to_q32(max_bits);
        if (rp.need_sum) {
            uint64_t sum = 0;
            for (uint32_t i = 0; i < E; i++) {
                uint32_t r, n;
                if (exp_neg((uint64_t) (m - to_q32(x[i])), r, n)) {
                    sum += exp_q40(r, n);
                }
            }
            inv_sum = 1.0f / ((float) sum * as_float(0x2B800000u));
        }
        for (uint32_t j = 0; j < k; j++) {
            const float e = as_float(exp_diff_bits(m, to_q32(x[ids[j]])));
            wk[j] = rp.need_sum ? e * inv_sum : e;
        }
    } else if (rp.gate == 2) {
        for (uint32_t j = 0; j < k; j++) {
            wk[j] = sigmoid(x[ids[j]]);
        }
    } else if (rp.gate == 3) {
        for (uint32_t j = 0; j < k; j++) {
            wk[j] = sqrt_softplus(x[ids[j]]);
        }
    } else {
        for (uint32_t j = 0; j < k; j++) {
            wk[j] = as_float(x[ids[j]]);
        }
    }

    finish_weights<Int>(rp, wk, weights);
}


// ---- The pruned sigmoid router (GGML_METALIUM_ROUTE_FAST): the same picks and weights as route_row, bit for bit.
// Every expert gets a cheap bound of its selection score (a 513-point sigmoid table in Q29, linearly interpolated, plus
// the bias in Q20); the exact score (route_row's sigmoid and FLOAT32 bias add) is formed only for the experts whose bound
// can reach the k-th (or a group's second) largest: with |exact - approx| <= eps for every expert, the experts whose
// approximation lies within 2 eps of the k-th largest approximation contain the exact top k, and the exact picks among
// them in index order are route_row's. Groups likewise: a group's exact score (the FLOAT32 sum of its two largest) lies
// within 2 eps + the sum's rounding of the sum of its two largest approximations.

// sigmoid(-t / 16) in Q16, t = 0 .. 256 (and a zero past the end); 514 bytes of .rodata, which the kernel's launch
// copies into the core's local data RAM.
constexpr uint16_t sigmoid_table[258] = {
    32768, 31744, 30723, 29705, 28693, 27689, 26695, 25712, 24743, 23788, 22849, 21928,
    21025, 20143, 19282, 18442, 17625, 16832, 16062, 15316, 14595, 13898, 13226, 12579,
    11955, 11357, 10782, 10230, 9702, 9197, 8714, 8252, 7812, 7392, 6992, 6611,
    6249, 5904, 5577, 5266, 4971, 4692, 4427, 4176, 3938, 3713, 3500, 3298,
    3108, 2928, 2758, 2598, 2446, 2303, 2168, 2041, 1921, 1808, 1701, 1601,
    1506, 1417, 1333, 1253, 1179, 1109, 1042, 980, 922, 867, 815, 766,
    720, 677, 636, 598, 562, 528, 497, 467, 439, 412, 387, 364,
    342, 321, 302, 284, 267, 251, 236, 221, 208, 195, 184, 172,
    162, 152, 143, 134, 126, 119, 111, 105, 98, 92, 87, 82,
    77, 72, 68, 64, 60, 56, 53, 50, 47, 44, 41, 39,
    36, 34, 32, 30, 28, 27, 25, 23, 22, 21, 19, 18,
    17, 16, 15, 14, 13, 13, 12, 11, 10, 10, 9, 9,
    8, 8, 7, 7, 6, 6, 6, 5, 5, 5, 4, 4,
    4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2,
    2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
};

// sigmoid(x) in Q20 for the FLOAT32 bits u (finite), to within route_fast_delta: the table linearly interpolated, |x| past
// 16 taken as 16.
inline int32_t sigmoid_approx_q20(uint32_t u) {
    const uint32_t e = (u >> 23) & 0xFF;
    uint32_t t;   // |x| in Q16, at most 16
    if (e >= 131) {
        t = 16u << 16;
    } else if (e < 110) {
        t = 0;
    } else {
        t = ((u & 0x7FFFFFu) | 0x800000u) >> (134 - e);
    }
    const uint32_t i = t >> 12, f = t & 0xFFF;
    const uint32_t lo = (uint32_t) sigmoid_table[i] << 4, hi = (uint32_t) sigmoid_table[i + 1] << 4;
    const int32_t v = (int32_t) (lo - (((lo - hi) * f) >> 12));
    return (u & 0x80000000u) ? v : (1 << 20) - v;
}

// route_row's sigmoid (e / (1 + e) or 1 / (1 + e), e = exp(-|x|) rounded once, then the FLOAT32 sum and quotient, each
// rounded to nearest even) in integer arithmetic: the same bits, without the soft-float add and divide. The quotient's
// 26 bits come from 32-bit divides of 8 bits each (the divisor below 2^24). A subnormal quotient takes sigmoid().
inline uint32_t sigmoid_bits(uint32_t u) {
    const int64_t x = to_q32(u);
    const bool neg = x < 0;
    uint32_t r, n;
    if (!exp_neg((uint64_t) (neg ? -x : x), r, n)) {
        return neg ? 0u : 0x3F800000u;
    }
    const uint32_t eb = exp_bits(r, (int32_t) n);
    if (eb == 0) {
        return neg ? 0u : 0x3F800000u;
    }
    const uint32_t me = (eb & 0x7FFFFFu) | 0x800000u;
    const int32_t ee = (int32_t) (eb >> 23);   // e = me 2^(ee - 150), ee <= 127
    // s = 1 + e rounded: ms 2^(es - 150)
    uint32_t ms;
    int32_t es;
    const int32_t shift = 127 - ee;
    if (shift > 40) {
        ms = 0x800000u;
        es = 127;
    } else {
        const uint64_t sum = ((uint64_t) 1 << (23 + shift)) + me;
        const int32_t drop = (63 - __builtin_clzll(sum)) - 23;   // >= 1
        uint64_t q = sum >> drop;
        const uint64_t rem = sum & (((uint64_t) 1 << drop) - 1), half = (uint64_t) 1 << (drop - 1);
        if (rem > half || (rem == half && (q & 1))) {
            q++;
        }
        es = ee + drop;
        if (q == (1u << 24)) {
            q >>= 1;
            es++;
        }
        ms = (uint32_t) q;
    }
    const uint32_t mn = neg ? me : 0x800000u;
    const int32_t en = neg ? ee : 127;
    // mn / ms in [1/2, 2): 26 quotient bits after its leading one
    const int32_t bits = mn >= ms ? 25 : 26;
    bool inexact;
    const uint32_t q = div_mant(mn, ms, (uint32_t) bits, inexact);
    // q in [2^25, 2^26), the value q 2^(en - es - bits); round off 2 bits
    uint32_t m = q >> 2;
    const uint32_t g = q & 3;
    int32_t k = en - es - bits + 2;
    if (g > 2 || (g == 2 && (inexact || (m & 1)))) {
        m++;
    }
    if (m == (1u << 24)) {
        m >>= 1;
        k++;
    }
    const int32_t biased = k + 23 + 127;
    if (biased <= 0) {
        return as_bits(sigmoid(u));
    }
    return ((uint32_t) biased << 23) | (m & 0x7FFFFFu);
}

// The bound of |the table sigmoid in Q20 - route_row's sigmoid| (Q20 units).
constexpr int32_t route_fast_delta = 64;

// The bounds that depend on the bias: eps bounds |exact score - approximate score|, group_eps a group score's (Q20).
struct route_fast_bias {
    int32_t eps;
    int32_t group_eps;
};

// A bias b (FLOAT32 bits, |b| < 256) in Q20, rounded to nearest; below 2^-21 it is 0.
inline int32_t bias_q20(uint32_t u) {
    const uint32_t e = (u >> 23) & 0xFF;
    const uint32_t m = (u & 0x7FFFFFu) | 0x800000u;   // b = m 2^(e - 150), so m 2^(e - 130) in Q20
    int32_t v;
    if (e >= 130) {
        v = (int32_t) (m << (e - 130));
    } else if (e >= 105) {
        const uint32_t sh = 130 - e;
        v = (int32_t) ((m + (1u << (sh - 1))) >> sh);
    } else {
        v = 0;
    }
    return (u & 0x80000000u) ? -v : v;
}

#ifdef TOPK_MOE_HOST_TEST
inline int32_t route_fast_test_eps = -100000;
#endif

// eps and group_eps for biases whose largest exponent field is max_e (< 135: |b| < 256).
inline route_fast_bias route_fast_bounds(uint32_t max_e) {
    // |p + b| < 2^V with p <= 1: its FLOAT32 rounding is at most 2^(V - 25), 2^(V - 5) in Q20; a pair's sum 2^(V - 4)
    const int32_t V = (max_e > 126 ? (int32_t) max_e - 126 : 0) + 1;
    const int32_t round1 = V >= 5 ? (1 << (V - 5)) : 1;
    const int32_t round2 = V >= 4 ? (1 << (V - 4)) : 1;
    route_fast_bias out;
    out.eps = route_fast_delta + 2 + round1;   // + the bias' Q20 rounding (1/2) and slack
    out.group_eps = 2 * out.eps + round2 + 1;
#ifdef TOPK_MOE_HOST_TEST
    if (route_fast_test_eps >= -1000) {   // the host check's mutation test
        out.eps = route_fast_test_eps;
        out.group_eps = 2 * out.eps;
    }
#endif
    return out;
}

// No bias: every b is +0.
struct zero_bias {
    uint32_t operator[](uint32_t) const { return 0u; }
};

// The n largest values offered, descending (count < n until n were offered).
struct largest {
    int32_t * top;
    uint32_t n;
    uint32_t count;

    void offer(int32_t v) {
        if (count == n && v <= top[n - 1]) {
            return;
        }
        uint32_t j = count < n ? count++ : n - 1;
        while (j > 0 && top[j - 1] < v) {
            top[j] = top[j - 1];
            j--;
        }
        top[j] = v;
    }

    // four loads issued before their compares: an L1 load's latency (>= 8 cycles) overlaps the next ones
    void offer_range(const int32_t * a, uint32_t first, uint32_t last) {
        uint32_t i = first;
        for (; i + 4 <= last; i += 4) {
            const int32_t v0 = a[i], v1 = a[i + 1], v2 = a[i + 2], v3 = a[i + 3];
            offer(v0);
            offer(v1);
            offer(v2);
            offer(v3);
        }
        for (; i < last; i++) {
            offer(a[i]);
        }
    }
};

// The approximate scores a[i] = sigmoid_approx_q20(x[i]) + bias_q20(bias[i]) for i in [first, last), visit(a[i]) in
// order, four at a time with the loads issued first; the largest bias exponent field into max_e (the caller refuses 135
// and up). False at a non-finite logit.
template <typename X, typename B, typename V>
inline bool approx_range(const X & x, const B & bias, int32_t * a, uint32_t first, uint32_t last, uint32_t & max_e,
                         V visit) {
    uint32_t i = first;
    uint32_t me = max_e;
    for (; i + 4 <= last; i += 4) {
        const uint32_t u0 = x[i], u1 = x[i + 1], u2 = x[i + 2], u3 = x[i + 3];
        const uint32_t c0 = bias[i], c1 = bias[i + 1], c2 = bias[i + 2], c3 = bias[i + 3];
        if ((((~u0 & 0x7F800000u) == 0) | ((~u1 & 0x7F800000u) == 0) | ((~u2 & 0x7F800000u) == 0) |
             ((~u3 & 0x7F800000u) == 0)) != 0) {
            return false;
        }
        const uint32_t e01 = ((c0 >> 23) & 0xFF) > ((c1 >> 23) & 0xFF) ? ((c0 >> 23) & 0xFF) : ((c1 >> 23) & 0xFF);
        const uint32_t e23 = ((c2 >> 23) & 0xFF) > ((c3 >> 23) & 0xFF) ? ((c2 >> 23) & 0xFF) : ((c3 >> 23) & 0xFF);
        const uint32_t e4 = e01 > e23 ? e01 : e23;
        me = e4 > me ? e4 : me;
        if (me >= 135) {
            max_e = me;
            return true;   // the caller refuses the bias
        }
        const int32_t v0 = sigmoid_approx_q20(u0) + bias_q20(c0), v1 = sigmoid_approx_q20(u1) + bias_q20(c1);
        const int32_t v2 = sigmoid_approx_q20(u2) + bias_q20(c2), v3 = sigmoid_approx_q20(u3) + bias_q20(c3);
        a[i] = v0;
        a[i + 1] = v1;
        a[i + 2] = v2;
        a[i + 3] = v3;
        visit(v0);
        visit(v1);
        visit(v2);
        visit(v3);
    }
    for (; i < last; i++) {
        const uint32_t u = x[i], c = bias[i];
        if ((~u & 0x7F800000u) == 0) {
            return false;
        }
        const uint32_t e = (c >> 23) & 0xFF;
        me = e > me ? e : me;
        if (me >= 135) {
            max_e = me;
            return true;
        }
        const int32_t v = sigmoid_approx_q20(u) + bias_q20(c);
        a[i] = v;
        visit(v);
    }
    max_e = me;
    return true;
}

// The most experts and picks route_row_fast takes (its exact flags and the k largest approximations live on the stack).
constexpr uint32_t route_fast_max_experts = 1024;
constexpr uint32_t route_fast_max_k = 32;

// A row's logits as FLOAT32 bits, x[i] (a plain array on the host, the read windows on the device).
struct plain_logits {
    const uint32_t * x;
    uint32_t operator[](uint32_t i) const { return x[i]; }
};

// route_row for the sigmoid gate with a bias or groups, pruned (E <= route_fast_max_experts, k <= route_fast_max_k). x
// the E logits, bias the E biases (zero_bias without), a scratch of E words (the approximate scores), p and x2
// scratch of E words (the exact probabilities and scores where formed). One pass forms every approximation and the k
// largest (no groups) or each group's two largest; the exact scores follow for the candidates only. False where a logit
// is not finite or a bias not below 256 in magnitude (the caller takes route_row).
// No split: one core forms every approximation.
struct no_split {
    static constexpr bool active = false;
};

// With a split (S::active, no groups), each core forms the approximations of its range [sp.lo, sp.hi) and
// sp.exchange(a, ok, max_e) gathers them: a worker's returns 2 (its part is done, the caller writes nothing), the root's 0
// with every range in `a` and max_e the largest (1 where a core met a non-finite logit: route_row).
template <typename X, typename B, typename S = no_split>
inline bool route_row_fast(const row_params & rp, const X & x, const B & bias, bool has_bias, int32_t * a, uint32_t * p,
                           uint32_t * x2, uint32_t * key, uint32_t * ids, float * wk, uint32_t * weights, uint32_t * g,
                           S sp = {}, bool * worker_done = nullptr) {
    const uint32_t E = rp.experts, k = rp.k;
    const uint32_t per = E / rp.groups;
    uint32_t done[route_fast_max_experts / 32];   // the experts whose exact score is formed
    for (uint32_t w = 0; w < (E + 31) / 32; w++) {
        done[w] = 0;
    }
    int32_t topk[route_fast_max_k];
    largest lk{topk, k, 0};
    int32_t * s = (int32_t *) g;   // the groups' approximate scores (the two largest approximations added)
    uint32_t max_e = 0;
    {
        TM_ZONE("TM-approx");
        if constexpr (S::active) {
            const bool ok = approx_range(x, bias, a, sp.lo, sp.hi, max_e, [](int32_t) {});
            const int st = sp.exchange(a, ok, max_e);
            if (st == 2) {
                *worker_done = true;
                return true;
            }
            if (st == 1) {
                return false;
            }
            lk.offer_range(a, 0, E);
        } else if (rp.groups == 1) {
            if (!approx_range(x, bias, a, 0, E, max_e, [&](int32_t v) {
                    if (lk.count < k || v > topk[k - 1]) {
                        lk.offer(v);
                    }
                })) {
                return false;
            }
        } else {
            for (uint32_t grp = 0; grp < rp.groups; grp++) {
                int32_t t1 = INT32_MIN, t2 = INT32_MIN;
                if (!approx_range(x, bias, a, grp * per, (grp + 1) * per, max_e, [&](int32_t v) {
                        if (v > t2) {
                            if (v > t1) {
                                t2 = t1;
                                t1 = v;
                            } else {
                                t2 = v;
                            }
                        }
                    })) {
                    return false;
                }
                s[grp] = t1 + t2;
            }
        }
    }
    if (max_e >= 135) {
        return false;   // a bias of 256 or more in magnitude, or not finite: route_row
    }
    const route_fast_bias rb = route_fast_bounds(max_e);
    TM_ZONE("TM-exact");
    const auto score = [&](uint32_t i) {
        if (!(done[i >> 5] & (1u << (i & 31)))) {
            p[i] = sigmoid_bits(x[i]);
            x2[i] = has_bias ? as_bits(add_normal(as_float(p[i]), as_float(bias[i]))) : p[i];
            done[i >> 5] |= 1u << (i & 31);
        }
        return x2[i];
    };
    uint32_t * keep = g + 2 * rp.groups;
    if (rp.groups > 1) {
        int32_t two[2];
        largest lg{(int32_t *) (keep + rp.groups), rp.groups_used, 0};
        lg.offer_range(s, 0, rp.groups);
        const int32_t tau = lg.top[rp.groups_used - 1];
        uint32_t candidates = 0;
        for (uint32_t grp = 0; grp < rp.groups; grp++) {
            keep[grp] = s[grp] >= tau - 2 * rb.group_eps ? 1u : 0u;
            candidates += keep[grp];
        }
        if (candidates > rp.groups_used) {
            // the exact scores of the candidate groups: their two largest exact scores, among the experts within 2 eps
            // of the group's second largest approximation; then route_row's pick of the groups (equal: lower first)
            picks kept{(uint32_t *) s, g + rp.groups, 0};
            for (uint32_t grp = 0; grp < rp.groups; grp++) {
                if (!keep[grp]) {
                    continue;
                }
                const uint32_t first = grp * per;
                largest l2{two, 2, 0};
                l2.offer_range(a, first, first + per);
                const int32_t a2 = two[1];
                uint32_t k1 = 0, k2 = 0, b1 = 0, b2 = 0;   // the two largest exact keys (order_key) and their bits
                uint32_t n = 0;
                for (uint32_t i = first; i < first + per; i++) {
                    if (a[i] < a2 - 2 * rb.eps) {
                        continue;
                    }
                    const uint32_t bits = score(i), kk = order_key(bits);
                    if (n == 0 || kk > k1) {
                        k2 = k1; b2 = b1; k1 = kk; b1 = bits;
                    } else if (n == 1 || kk > k2) {
                        k2 = kk; b2 = bits;
                    }
                    n++;
                }
                kept.offer(rp.groups_used, order_key(as_bits(add_normal(as_float(b1), as_float(b2)))), grp);
            }
            for (uint32_t grp = 0; grp < rp.groups; grp++) {
                keep[grp] = 0;
            }
            for (uint32_t j = 0; j < kept.count; j++) {
                keep[g[rp.groups + j]] = 1;
            }
        }
        // the k largest approximations among the kept groups' experts
        for (uint32_t grp = 0; grp < rp.groups; grp++) {
            if (keep[grp]) {
                lk.offer_range(a, grp * per, (grp + 1) * per);
            }
        }
    }
    // the exact picks in index order among the experts within 2 eps of the k-th largest approximation
    const int32_t floor_a = topk[k - 1] - 2 * rb.eps;
    picks top{key, ids, 0};
    const uint32_t ranges = rp.groups;
    for (uint32_t grp = 0; grp < ranges; grp++) {
        if (rp.groups > 1 && !keep[grp]) {
            continue;
        }
        uint32_t i = grp * per;
        const uint32_t end = (grp + 1) * per;
        for (; i + 4 <= end; i += 4) {
            const int32_t v0 = a[i], v1 = a[i + 1], v2 = a[i + 2], v3 = a[i + 3];
            if (((v0 >= floor_a) | (v1 >= floor_a) | (v2 >= floor_a) | (v3 >= floor_a)) == 0) {
                continue;
            }
            if (v0 >= floor_a) top.offer(k, order_key(score(i)), i);
            if (v1 >= floor_a) top.offer(k, order_key(score(i + 1)), i + 1);
            if (v2 >= floor_a) top.offer(k, order_key(score(i + 2)), i + 2);
            if (v3 >= floor_a) top.offer(k, order_key(score(i + 3)), i + 3);
        }
        for (; i < end; i++) {
            if (a[i] >= floor_a) {
                top.offer(k, order_key(score(i)), i);
            }
        }
    }
    for (uint32_t j = 0; j < k; j++) {
        wk[j] = as_float(p[ids[j]]);
    }
    finish_weights<true>(rp, wk, weights);
    return true;
}

// route_row for a router without a bias or groups (the picks compare the logits, every gate being monotone), reading the
// logits in place: the first k fill the window, later logits enter only above its smallest (equal: the lower index
// stays); the weights as route_row forms them (a softmax gate only where its row sum is not needed).
template <typename X>
inline void route_row_unscored(const row_params & rp, const X & x, uint32_t * key, uint32_t * ids, float * wk,
                               uint32_t * weights) {
    const uint32_t E = rp.experts, k = rp.k;
    picks top{key, ids, 0};
    {
        TM_ZONE("TM-pick");
        uint32_t i = 0;
        for (; i < E && top.count < k; i++) {
            top.offer(k, order_key(x[i]), i);
        }
        uint32_t floor_key = key[k - 1];
        for (; i < E; i++) {
            const uint32_t kk = order_key(x[i]);
            if (kk > floor_key) {
                top.offer(k, kk, i);
                floor_key = key[k - 1];
            }
        }
    }
    TM_ZONE("TM-wts");
    if (rp.gate == 1) {
        const int64_t m = to_q32(x[ids[0]]);
        for (uint32_t j = 0; j < k; j++) {
            wk[j] = as_float(exp_diff_bits(m, to_q32(x[ids[j]])));
        }
    } else if (rp.gate == 2) {
        for (uint32_t j = 0; j < k; j++) {
            wk[j] = as_float(sigmoid_bits(x[ids[j]]));
        }
    } else if (rp.gate == 3) {
        for (uint32_t j = 0; j < k; j++) {
            wk[j] = sqrt_softplus(x[ids[j]]);
        }
    } else {
        for (uint32_t j = 0; j < k; j++) {
            wk[j] = as_float(x[ids[j]]);
        }
    }
    finish_weights<true>(rp, wk, weights);
}

} // namespace topk_moe

#ifndef TOPK_MOE_HOST_TEST

// A row's logits read in place from its windows (Et x 128 B: each tile's two 64-byte face-row windows; a BFLOAT16 row's
// half at `sub`).
template <bool BF16>
struct window_logits {
    uint32_t base;
    uint32_t sub;
    uint32_t operator[](uint32_t i) const {
        const uint32_t at = base + (i >> 5) * 128 + ((i >> 4) & 1) * 64;
        if constexpr (BF16) {
            return (uint32_t) ((const TOPK_MOE_L1 uint16_t *) (at + sub))[i & 15] << 16;
        } else {
            return ((const TOPK_MOE_L1 uint32_t *) at)[i & 15];
        }
    }
};

// The approximation split over the program's cores (one row): core c forms [lo, hi); a worker writes its range of `a` and
// its status (max_e, or ~0 at a non-finite logit) into the root's L1 (the same addresses: one CB layout) and counts on the
// root's semaphore; the root waits for every worker and takes the largest max_e.
struct core_split {
    static constexpr bool active = true;
    uint32_t lo, hi, c, cores, root_x, root_y, sem, stat;
    int exchange(int32_t * a, bool ok, uint32_t & max_e) const {
        volatile TOPK_MOE_L1 uint32_t * st = (volatile TOPK_MOE_L1 uint32_t *) stat;
        if (c != 0) {
            st[c * 4] = ok ? max_e : 0xFFFFFFFFu;
            noc_async_write((uint32_t) (a + lo), get_noc_addr(root_x, root_y, (uint32_t) (a + lo)), (hi - lo) * 4);
            noc_async_write(stat + c * 16, get_noc_addr(root_x, root_y, stat + c * 16), 16);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(root_x, root_y, sem), 1);
            noc_async_atomic_barrier();
            return 2;
        }
        volatile TOPK_MOE_L1 uint32_t * sp = (volatile TOPK_MOE_L1 uint32_t *) sem;
        noc_semaphore_wait(sp, cores - 1);
        noc_semaphore_set(sp, 0);
        invalidate_l1_cache();
        bool all = ok;
        for (uint32_t w = 1; w < cores; w++) {
            const uint32_t m = st[w * 4];
            all = all && m != 0xFFFFFFFFu;
            max_e = m != 0xFFFFFFFFu && m > max_e ? m : max_e;
        }
        return all ? 0 : 1;
    }
};

void kernel_main() {
    using namespace topk_moe;
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t bias_addr   = get_arg_val<uint32_t>(1);
    const uint32_t ids_addr    = get_arg_val<uint32_t>(2);
    const uint32_t weights_addr = get_arg_val<uint32_t>(3);
    const uint32_t first       = get_arg_val<uint32_t>(4);
    const uint32_t last        = get_arg_val<uint32_t>(5);
    const uint32_t rows        = get_arg_val<uint32_t>(6);
    const float clamp_min      = as_float(get_arg_val<uint32_t>(7));
    const float scale          = as_float(get_arg_val<uint32_t>(8));
    const bool zero_tail       = get_arg_val<uint32_t>(9) != 0;
    const uint32_t ids_u16_addr = get_arg_val<uint32_t>(10);

    constexpr uint32_t E = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t Et = get_compile_time_arg_val(2);
    constexpr uint32_t Kt = get_compile_time_arg_val(3);
    constexpr bool in_bf16 = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t gate = get_compile_time_arg_val(5);
    constexpr bool has_bias = get_compile_time_arg_val(6) != 0;
    constexpr bool weight_softmax = get_compile_time_arg_val(7) != 0;
    constexpr bool norm = get_compile_time_arg_val(8) != 0;
    constexpr bool norm_add = get_compile_time_arg_val(8) == 2;
    constexpr bool need_sum = get_compile_time_arg_val(9) != 0;
    constexpr bool scaled = get_compile_time_arg_val(10) != 0;
    constexpr uint32_t groups = get_compile_time_arg_val(11);
    constexpr uint32_t groups_used = get_compile_time_arg_val(12);
    constexpr bool ids_u16 = get_compile_time_arg_val(13) != 0;
    constexpr uint32_t ids_u16_page = get_compile_time_arg_val(14);
    constexpr bool fast_any = get_compile_time_arg_val(15) != 0;
    constexpr bool fast = fast_any && gate == 2 && (has_bias || groups > 1);
    constexpr bool fast_unscored = fast_any && !has_bias && groups == 1 && !(gate == 1 && need_sum);
    constexpr auto logits_args = TensorAccessorArgs<16>();
    constexpr uint32_t LA = TensorAccessorArgs<16>::num_compile_time_args();
    constexpr auto bias_args = TensorAccessorArgs<16 + LA>();
    constexpr uint32_t BA = TensorAccessorArgs<16 + LA>::num_compile_time_args();
    constexpr auto ids_args = TensorAccessorArgs<16 + LA + BA>();
    constexpr uint32_t IA = TensorAccessorArgs<16 + LA + BA>::num_compile_time_args();
    constexpr auto weights_args = TensorAccessorArgs<16 + LA + BA + IA>();
    constexpr uint32_t WA = TensorAccessorArgs<16 + LA + BA + IA>::num_compile_time_args();
    constexpr auto ids_u16_args = TensorAccessorArgs<16 + LA + BA + IA + WA>();
    // named: the weights as one column tile (T = 1, k <= 32): w[q] at (q, 0), zero elsewhere
    constexpr bool weights_column = get_named_compile_time_arg_val("weights_column") != 0;
    // named: the approximation split over this many cores (one row, the fast router without groups), 1 none
    constexpr uint32_t split = get_named_compile_time_arg_val("split");

    constexpr uint32_t face_bytes = in_bf16 ? 512 : 1024;
    constexpr uint32_t face_row_bytes = in_bf16 ? 32 : 64;
    constexpr uint32_t in_tile_bytes = 4 * face_bytes;
    constexpr uint32_t out_tile_bytes = 4096;
    const auto logits_acc = TensorAccessor(logits_args, logits_addr, in_tile_bytes);
    const auto bias_acc = TensorAccessor(bias_args, bias_addr, 4096);
    const auto ids_acc = TensorAccessor(ids_args, ids_addr, out_tile_bytes);
    const auto weights_acc = TensorAccessor(weights_args, weights_addr, out_tile_bytes);
    const auto ids_u16_acc = TensorAccessor(ids_u16_args, ids_u16_addr, ids_u16 ? ids_u16_page : out_tile_bytes);

    // L1: the 64-byte windows of a row (Et x 128 B), x, bias, p, the kept keys, the two output rows, the float weights, zeros,
    // the UINT16 ids row
    const uint32_t base = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t l1_windows = base;
    const uint32_t l1_x = l1_windows + Et * 128;
    const uint32_t l1_bias = l1_x + Et * 128;
    const uint32_t l1_p = l1_bias + Et * 128;
    const uint32_t l1_key = l1_p + Et * 128;
    const uint32_t l1_groups = l1_key + ((K * 4 + 63) & ~63u);
    const uint32_t l1_ids = l1_groups + ((groups * 16 + 63) & ~63u);
    const uint32_t l1_weights = l1_ids + Kt * 128;
    const uint32_t l1_wk = l1_weights + Kt * 128;
    const uint32_t l1_zero = l1_wk + Kt * 128;
    const uint32_t l1_ids_u16 = l1_zero + 2048;
    // route_row_fast: the bias windows, the approximate scores, the exact scores
    const uint32_t l1_bq = l1_ids_u16 + ((Kt * 64 + 63) & ~63u);
    const uint32_t l1_a = l1_bq + Et * 128;
    const uint32_t l1_x2 = l1_a + Et * 128;
    // the column weights' face rows, 64 B each (after route_row_fast's scratch where it has one)
    const uint32_t l1_col = l1_bq + (fast_any ? 3 * Et * 128 : 0);
    // the split's status slots, 16 B a core
    const uint32_t l1_stat = l1_col + (weights_column ? 2048 : 0);
    uint32_t * x = (uint32_t *) l1_x;
    uint32_t * p = (uint32_t *) l1_p;
    uint32_t * key = (uint32_t *) l1_key;
    uint32_t * ids = (uint32_t *) l1_ids;
    uint32_t * weights = (uint32_t *) l1_weights;
    float * wk = (float *) l1_wk;
    volatile TOPK_MOE_L1 uint32_t * zero = (volatile TOPK_MOE_L1 uint32_t *) l1_zero;

    // Row rr of tile row `tile_row`: the 64-byte window of each face row (the row's half, for BFLOAT16, at `sub`).
    auto read_row = [&](const auto & acc, uint32_t tile_row, uint32_t rr, uint32_t bytes_per_face, uint32_t row_bytes,
                        uint32_t dst = 0) {
        const uint32_t windows = dst != 0 ? dst : l1_windows;
        const uint32_t offset = (rr / 16) * 2 * bytes_per_face + (rr % 16) * row_bytes;
        for (uint32_t c = 0; c < Et; c++) {
            const uint32_t page = tile_row * Et + c;
            noc_async_read(acc.get_noc_addr(page, offset & ~63u), windows + c * 128, 64);
            noc_async_read(acc.get_noc_addr(page, (offset + bytes_per_face) & ~63u), windows + c * 128 + 64, 64);
        }
        noc_async_read_barrier();
        asm volatile("" ::: "memory");
        return offset & 63u;
    };
    auto unpack_row = [&](uint32_t * dst, uint32_t sub, bool bf16, uint32_t src = 0) {
        for (uint32_t c = 0; c < Et; c++) {
            const uint32_t window = (src != 0 ? src : l1_windows) + c * 128;
            for (uint32_t j = 0; j < 32 && c * 32 + j < E; j++) {
                const uint32_t at = window + (j / 16) * 64;
                dst[c * 32 + j] = bf16 ? (uint32_t) ((volatile TOPK_MOE_L1 uint16_t *) (at + sub))[j % 16] << 16
                                       : ((volatile TOPK_MOE_L1 uint32_t *) at)[j % 16];
            }
        }
    };

    const uint32_t * bias = nullptr;
    // ROUTE_FAST reads the bias in place from its windows (at l1_bw); route_row's unpacked copy is made when a row needs it
    const uint32_t l1_bw = l1_bq;
    bool bias_unpacked = false;
    auto unpack_bias = [&]() {
        if constexpr (has_bias) {
            if (!bias_unpacked) {
                unpack_row((uint32_t *) l1_bias, 0, false, fast ? l1_bw : 0);
                bias_unpacked = true;
            }
        }
    };
    if constexpr (has_bias) {
        // the bias is one FLOAT32 row of [1, E] tiles
        read_row(bias_acc, 0, 0, 1024, 64, fast ? l1_bw : 0);
        bias = (const uint32_t *) l1_bias;
        if constexpr (!fast) {
            unpack_bias();
        }
    }
    // ROUTE_FAST: the tail zeroes come from the firmware's zero block (MEM_ZEROS_BASE, 512 B) in 512-byte writes
    constexpr bool fw_zeros = get_compile_time_arg_val(15) != 0;
    if constexpr (!fw_zeros) {
    TM_ZONE("TM-zero");
    for (uint32_t i = 0; i < 512; i++) {
        zero[i] = 0;
    }
    }

    auto zero_write = [&](uint64_t dst, uint32_t bytes) {
        if constexpr (fw_zeros) {
            for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
                noc_async_write(MEM_ZEROS_BASE, dst + done, bytes - done < MEM_ZEROS_SIZE ? bytes - done : MEM_ZEROS_SIZE);
            }
        } else {
            for (uint32_t done = 0; done < bytes; done += 2048) {
                noc_async_write(l1_zero, dst + done, bytes - done < 2048 ? bytes - done : 2048);
            }
        }
    };

    const row_params rp{E, K, gate, weight_softmax, norm, norm_add, need_sum, scaled, clamp_min, scale, groups, groups_used};
    for (uint32_t r = first; r < last; r++) {
        const uint32_t tile_row = r / 32, rr = r % 32;
        uint32_t sub;
        {
        TM_ZONE("TM-read");
        sub = read_row(logits_acc, tile_row, rr, face_bytes, face_row_bytes);
        if constexpr (!fast && !fast_unscored) {
            unpack_row(x, sub, in_bf16);
        }
        }
        noc_async_write_barrier();   // the previous row's writes read the output rows
        for (uint32_t j = K; j < Kt * 32; j++) {
            ids[j] = 0;
            weights[j] = 0;
        }
        {
        TM_ZONE("TM-route");
        bool routed = false;
        if constexpr (fast) {
            // straight from the read windows (the core's L0 data cache may hold the previous row's lines)
            invalidate_l1_cache();
            if constexpr (has_bias && split > 1) {
                // runtime args 11 c, 12 root x, 13 root y, 14 the semaphore id
                const uint32_t c = get_arg_val<uint32_t>(11);
                const core_split cs{c * E / split, (c + 1) * E / split, c, split, get_arg_val<uint32_t>(12), get_arg_val<uint32_t>(13),
                                    get_semaphore(get_arg_val<uint32_t>(14)), l1_stat};
                bool worker_done = false;
                routed = route_row_fast(rp, window_logits<in_bf16>{l1_windows, sub}, window_logits<false>{l1_bw, 0}, true,
                                        (int32_t *) l1_a, p, (uint32_t *) l1_x2, key, ids, wk, weights,
                                        (uint32_t *) l1_groups, cs, &worker_done);
                if (worker_done) {
                    return;   // a worker writes nothing else
                }
            } else if constexpr (has_bias) {
                routed = route_row_fast(rp, window_logits<in_bf16>{l1_windows, sub}, window_logits<false>{l1_bw, 0}, true,
                                        (int32_t *) l1_a, p, (uint32_t *) l1_x2, key, ids, wk, weights,
                                        (uint32_t *) l1_groups);
            } else {
                routed = route_row_fast(rp, window_logits<in_bf16>{l1_windows, sub}, zero_bias{}, false, (int32_t *) l1_a, p,
                                        (uint32_t *) l1_x2, key, ids, wk, weights, (uint32_t *) l1_groups);
            }
            if (!routed) {
                unpack_bias();
                unpack_row(x, sub, in_bf16);
            }
        } else if constexpr (fast_unscored) {
            invalidate_l1_cache();
            route_row_unscored(rp, window_logits<in_bf16>{l1_windows, sub}, key, ids, wk, weights);
            routed = true;
        }
        if (!routed) {
            if constexpr (fast_any) {
                route_row<true>(rp, x, bias, p, key, ids, wk, weights, (uint32_t *) l1_groups);
            } else {
                route_row(rp, x, bias, p, key, ids, wk, weights, (uint32_t *) l1_groups);
            }
        }
        }
        asm volatile("" ::: "memory");
        // the row's 64 bytes in each face row of the output tiles: columns 0-15 in the left face, 16-31 in the right
        const uint32_t offset = (rr / 16) * 2048 + (rr % 16) * 64;
        for (uint32_t c = 0; c < Kt; c++) {
            const uint32_t page = tile_row * Kt + c;
            noc_async_write(l1_ids + c * 128, ids_acc.get_noc_addr(page, offset), 64);
            noc_async_write(l1_ids + c * 128 + 64, ids_acc.get_noc_addr(page, offset + 1024), 64);
            if constexpr (!weights_column) {
                noc_async_write(l1_weights + c * 128, weights_acc.get_noc_addr(page, offset), 64);
                noc_async_write(l1_weights + c * 128 + 64, weights_acc.get_noc_addr(page, offset + 1024), 64);
            }
        }
        if constexpr (weights_column) {
            // the zero tile first, then the left face rows q (rows 16-31 in the lower left face) with w[q] in column 0
            zero_write(weights_acc.get_noc_addr(0, 0), 4096);
            volatile TOPK_MOE_L1 uint32_t * col = (volatile TOPK_MOE_L1 uint32_t *) l1_col;
            for (uint32_t q = 0; q < K; q++) {
                for (uint32_t j = 0; j < 16; j++) {
                    col[q * 16 + j] = j == 0 ? weights[q] : 0;
                }
            }
            noc_async_write_barrier();
            for (uint32_t q = 0; q < K; q++) {
                noc_async_write(l1_col + q * 64, weights_acc.get_noc_addr(0, q < 16 ? q * 64 : 2048 + (q - 16) * 64), 64);
            }
        }
        if constexpr (ids_u16) {
            volatile TOPK_MOE_L1 uint16_t * row = (volatile TOPK_MOE_L1 uint16_t *) l1_ids_u16;
            for (uint32_t j = 0; j < K; j++) {
                row[j] = (uint16_t) ids[j];
            }
            noc_async_write(l1_ids_u16, ids_u16_acc.get_noc_addr(r), K * 2);
        }
    }
    if (zero_tail && rows % 32 != 0) {
        // the rows of the last tile row past T: the rest of the upper faces, then the lower faces (or the rest of them)
        const uint32_t tile_row = (rows - 1) / 32, rr = rows % 32;
        auto zero_rows = [&](const auto & acc, uint32_t page) {
            if (rr < 16) {
                zero_write(acc.get_noc_addr(page, rr * 64), (16 - rr) * 64);
                zero_write(acc.get_noc_addr(page, 1024 + rr * 64), (16 - rr) * 64);
                zero_write(acc.get_noc_addr(page, 2048), 2048);
            } else {
                zero_write(acc.get_noc_addr(page, 2048 + (rr - 16) * 64), (32 - rr) * 64);
                zero_write(acc.get_noc_addr(page, 3072 + (rr - 16) * 64), (32 - rr) * 64);
            }
        };
        for (uint32_t c = 0; c < Kt; c++) {
            zero_rows(ids_acc, tile_row * Kt + c);
            if constexpr (!weights_column) {
                zero_rows(weights_acc, tile_row * Kt + c);
            }
        }
    }
    noc_async_write_barrier();
}

#endif
