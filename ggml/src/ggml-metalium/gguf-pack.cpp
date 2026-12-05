// SPDX-License-Identifier: MIT

// GGUF blocks -> decoder records; each function mirrors the fmt_prepare.py function it names.
#include "gguf-pack.hpp"

#include "ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <array>
#include <cstring>
#include <mutex>
#include <random>

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#    error "gguf_pack: GGUF fields and the records are little-endian words"
#endif

namespace {

enum : int {
    Q4_0 = GGML_TYPE_Q4_0, Q8_0 = GGML_TYPE_Q8_0, Q2_K = GGML_TYPE_Q2_K, Q3_K = GGML_TYPE_Q3_K, Q4_K = GGML_TYPE_Q4_K,
    Q5_K = GGML_TYPE_Q5_K, Q6_K = GGML_TYPE_Q6_K, IQ2_XXS = GGML_TYPE_IQ2_XXS, IQ2_XS = GGML_TYPE_IQ2_XS,
    IQ3_XXS = GGML_TYPE_IQ3_XXS, IQ1_S = GGML_TYPE_IQ1_S, IQ4_NL = GGML_TYPE_IQ4_NL, IQ3_S = GGML_TYPE_IQ3_S,
    IQ2_S = GGML_TYPE_IQ2_S, IQ4_XS = GGML_TYPE_IQ4_XS, IQ1_M = GGML_TYPE_IQ1_M, TQ2_0 = GGML_TYPE_TQ2_0,
    MXFP4 = GGML_TYPE_MXFP4, NVFP4 = GGML_TYPE_NVFP4, Q1_0 = GGML_TYPE_Q1_0, Q2_0 = GGML_TYPE_Q2_0,
    Q4_1 = GGML_TYPE_Q4_1, Q5_0 = GGML_TYPE_Q5_0, Q5_1 = GGML_TYPE_Q5_1, TQ1_0 = GGML_TYPE_TQ1_0,
};

}  // namespace

const gguf_format gguf_formats[25] = {
    // name      id  ggml     blk  bb   G  cpp  code  scale  page
    { "Q8_0",    1,  Q8_0,    32,  34,  1, 1,   1024, 1,     16 },
    { "Q4_0",    2,  Q4_0,    32,  18,  1, 1,   512,  1,     16 },
    { "IQ4_NL",  3,  IQ4_NL,  32,  18,  1, 1,   512,  1,     16 },
    { "MXFP4",   4,  MXFP4,   32,  17,  2, 1,   512,  1,     16 },
    { "NVFP4",   5,  NVFP4,   64,  36,  1, 1,   512,  1,     16 },
    { "Q6_K",    6,  Q6_K,    256, 210, 8, 1,   768,  9,     16 },
    { "Q4_K",    7,  Q4_K,    256, 144, 8, 1,   512,  8,     16 },
    { "Q5_K",    8,  Q5_K,    256, 176, 8, 2,   1280, 8,     32 },
    { "Q3_K",    9,  Q3_K,    256, 110, 8, 2,   768,  7,     16 },
    { "Q2_K",    10, Q2_K,    256, 84,  8, 1,   256,  10,    16 },
    { "IQ4_XS",  11, IQ4_XS,  256, 136, 8, 1,   512,  4,     16 },
    { "TQ2_0",   12, TQ2_0,   256, 66,  8, 1,   256,  1,     16 },
    { "Q2_0",    13, Q2_0,    64,  18,  2, 2,   512,  1,     16 },
    { "Q1_0",    14, Q1_0,    128, 18,  4, 2,   256,  1,     16 },
    { "IQ2_XXS", 15, IQ2_XXS, 256, 66,  8, 1,   256,  1,     32 },
    { "IQ1_S",   16, IQ1_S,   256, 50,  8, 1,   192,  1,     32 },
    { "IQ2_S",   17, IQ2_S,   256, 82,  8, 1,   320,  1,     32 },
    { "IQ3_S",   18, IQ3_S,   256, 110, 8, 1,   432,  1,     32 },
    { "IQ3_XXS", 19, IQ3_XXS, 256, 98,  8, 1,   384,  1,     32 },
    { "IQ2_XS",  20, IQ2_XS,  256, 74,  8, 1,   256,  5,     32 },
    { "IQ1_M",   21, IQ1_M,   256, 56,  8, 1,   192,  4,     32 },
    { "Q4_1",    22, Q4_1,    32,  20,  1, 1,   512,  2,     16 },
    { "Q5_0",    23, Q5_0,    32,  22,  2, 2,   1280, 2,     32 },
    { "Q5_1",    24, Q5_1,    32,  24,  2, 2,   1280, 4,     32 },
    { "TQ1_0",   25, TQ1_0,   256, 54,  8, 8,   1536, 3,     32 },
};

namespace {

uint16_t rd16(const uint8_t * p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

uint32_t rd32(const uint8_t * p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

uint8_t * put(uint8_t * out, const uint32_t * words, int n) {
    memcpy(out, words, 4 * size_t(n));
    return out + 4 * size_t(n);
}

// The GGUF rows of one N tile.
struct tile_rows {
    const uint8_t * base;
    size_t          row_bytes;
    int             bb;

    const uint8_t * block(int n, int64_t b) const { return base + size_t(n) * row_bytes + size_t(b) * bb; }
};

// lane_cols: scale-page word w covers columns lane_col(w) + b, b = 0, 1.
int lane_col(int w) {
    return 16 * (w % 2) + 2 * (w / 2);
}

// cols: byte k of lane column c's index word is column idx_col(c, k) (2c, 2c + 1, 16 + 2c, 17 + 2c).
int idx_col(int c, int k) {
    return 16 * (k / 2) + 2 * c + k % 2;
}

// nib_col: half m % 2 of high-bits word m / 2 carries column nib_col(m)'s fields.
int nib_col(int m) {
    return 16 * ((m % 4) / 2) + 2 * (m / 4) + m % 2;
}

// KIDX / NIDX: SFPU output o of lane (r, c) is element (out_k, out_n) of a 32x32 [K][N] tile; lane_word: its word in
// word-vector wv of a codes page.
int out_k(int o, int r) {
    return 16 * (o / 16) + 4 * ((o / 2) % 4) + r;
}

int out_n(int o, int c) {
    return 16 * ((o / 8) % 2) + o % 2 + 2 * c;
}

int lane_word(int wv, int r, int c) {
    return (4 * (wv / 2) + r) * 16 + 2 * c + wv % 2;
}

// A scale-page row: word w = the 16-bit field at byte off of block b of column lane_col(w), then of the next column.
void pair16(const tile_rows & t, int64_t b, int off, uint32_t * row) {
    for (int w = 0; w < 16; ++w) {
        row[w] = rd16(t.block(lane_col(w), b) + off) | uint32_t(rd16(t.block(lane_col(w) + 1, b) + off)) << 16;
    }
}

// A scale-page row of two byte fields: word w = (b0, o0) of column lane_col(w), of the next column, then (b1, o1).
void quad8(const tile_rows & t, int64_t b0, int o0, int64_t b1, int o1, uint32_t * row) {
    for (int w = 0; w < 16; ++w) {
        const int n = lane_col(w);
        row[w] = uint32_t(t.block(n, b0)[o0]) | uint32_t(t.block(n + 1, b0)[o0]) << 8 |
                 uint32_t(t.block(n, b1)[o1]) << 16 | uint32_t(t.block(n + 1, b1)[o1]) << 24;
    }
}

// Word n = column n's 32-bit field at byte off of block b.
void col_words(const tile_rows & t, int64_t b, int off, uint8_t * out) {
    for (int n = 0; n < 32; ++n) {
        memcpy(out + 4 * n, t.block(n, b) + off, 4);
    }
}

// IQ2_XXS / IQ3_XXS sign word: byte l = the 7-bit sign index l (aux bits 7 l ..), the scale bit l (aux bit 28 + l) in
// bit 7.
uint32_t sign_word(uint32_t aux) {
    uint32_t sw = 0;
    for (int l = 0; l < 4; ++l) {
        sw |= ((aux >> 7 * l & 0x7F) | (aux >> (28 + l) & 1) << 7) << 8 * l;
    }
    return sw;
}

// Index words m = 8 l + c: byte k = index byte off + l (entry l) of column idx_col(c, k), block b.
void idx_words(const tile_rows & t, int64_t b, int off, uint8_t * out) {
    for (int l = 0; l < 4; ++l) {
        for (int c = 0; c < 8; ++c) {
            for (int k = 0; k < 4; ++k) {
                out[4 * (8 * l + c) + k] = t.block(idx_col(c, k), b)[off + l];
            }
        }
    }
}

// IQ3_S / IQ3_XXS index words m = 8 (4a + g) + c: entries g and g + 4 (bytes off + e) of columns 16a + 2c and
// 16a + 2c + 1, in byte order (col, g), (col + 1, g), (col, g + 4), (col + 1, g + 4).
void idx3_words(const tile_rows & t, int64_t b, int off, uint8_t * out) {
    for (int m = 0; m < 64; ++m) {
        const int a = m / 32, g = m / 8 % 4, c = m % 8;
        for (int k = 0; k < 4; ++k) {
            out[4 * m + k] = t.block(16 * a + 2 * c + k % 2, b)[off + g + 4 * (k / 2)];
        }
    }
}

// lane_highs: high index bits hn (32 index words x 4 bytes, w bits each) for the lookup's 16-bit index lanes: word j
// holds index word 2j's bytes at bits 8, 8 + w, 24, 24 + w and word 2j + 1's at 0, w, 16, 16 + w.
void lane_highs(const uint32_t (&hn)[32][4], int w, uint32_t * hi) {
    const int pos[2][4] = {
        { 8, 8 + w, 24, 24 + w },
        { 0, w,     16, 16 + w },
    };
    memset(hi, 0, 16 * sizeof(uint32_t));
    for (int m = 0; m < 32; ++m) {
        for (int k = 0; k < 4; ++k) {
            hi[m / 2] |= hn[m][k] << pos[m % 2][k];
        }
    }
}

// ------------------------------------------------------------------------------------------------ plane formats

// parse's lo / hi plane: element w of a block is (block[byte[w]] >> shift[w]) & (2^bits - 1).
struct code_plane {
    int     bits = 0;
    uint8_t byte[256]  = {};
    uint8_t shift[256] = {};

    uint32_t at(const uint8_t * block, int w) const { return block[byte[w]] >> shift[w] & ((1u << bits) - 1); }
};

struct code_planes {
    code_plane lo, hi;
};

// parse, as byte / shift tables over one block (h, t, e, j: parse's index names).
code_planes planes_of(int type, int blk) {
    code_planes p;
    const bool two = type == Q3_K || type == Q2_K || type == TQ2_0 || type == Q2_0;
    p.lo.bits = type == Q8_0 ? 8 : type == Q1_0 ? 1 : two ? 2 : 4;
    p.hi.bits = type == Q6_K ? 2 : type == Q5_K || type == Q3_K || type == Q5_0 || type == Q5_1 ? 1 : 0;
    for (int w = 0; w < blk; ++w) {
        const int h = w / 128, t = w % 128 / 32, e = w % 32, j = w / 32;
        uint8_t & lb = p.lo.byte[w];
        uint8_t & ls = p.lo.shift[w];
        uint8_t & hb = p.hi.byte[w];
        uint8_t & hs = p.hi.shift[w];
        switch (type) {
            case Q8_0:   lb = 2 + w; break;
            case Q4_0:
            case IQ4_NL: lb = 2 + w % 16; ls = 4 * (w / 16); break;
            case Q4_1:   lb = 4 + w % 16; ls = 4 * (w / 16); break;
            case Q5_0:   lb = 6 + w % 16; ls = 4 * (w / 16); hb = 2 + w / 8; hs = w % 8; break;
            case Q5_1:   lb = 8 + w % 16; ls = 4 * (w / 16); hb = 4 + w / 8; hs = w % 8; break;
            case MXFP4:  lb = 1 + w % 16; ls = 4 * (w / 16); break;
            case NVFP4:  lb = 4 + 8 * (w / 16) + w % 8; ls = 4 * (w % 16 / 8); break;
            case Q6_K:   lb = 64 * h + w % 64; ls = 4 * (w % 128 / 64); hb = 128 + 32 * h + e; hs = 2 * t; break;
            case Q4_K:   lb = 16 + 32 * (j / 2) + e; ls = 4 * (j % 2); break;
            case Q5_K:   lb = 48 + 32 * (j / 2) + e; ls = 4 * (j % 2); hb = 16 + e; hs = j; break;
            case Q3_K:   lb = 32 + 32 * h + e; ls = 2 * t; hb = e; hs = j; break;
            case Q2_K:   lb = 16 + 32 * h + e; ls = 2 * t; break;
            case IQ4_XS: lb = 8 + 16 * j + w % 16; ls = 4 * (w % 32 / 16); break;
            case TQ2_0:  lb = 32 * h + e; ls = 2 * t; break;
            case Q2_0:   lb = 2 + w / 4; ls = 2 * (w % 4); break;
            case Q1_0:   lb = 2 + w / 8; ls = w % 8; break;
            default:     break;
        }
    }
    return p;
}

// pack_codes: the codes of K tiles cpp * page .. into a codes page at the SFPU positions (ckernel_sfpu_gguf_formats.h
// mrow / mword / mlsb): code q = lo | hi << lo bits as one B-bit field, tile i's B word-vectors from word-vector B i.
// Stream position k is row o = 16 (k / 8 % 2) + 8 (k / 16) + k % 8. When B divides 32, row o is field o % F of word
// o / F (F = 32 / B fields a word); otherwise position k < F B is field k % F of word k / F, and positions F B .. 31
// take the words' top two bits: bit s of that string (word 0 bits 30, 31, word 1 bits 30, 31, ..) is bit s % B of
// position F B + s / B. Every word of the page is assembled in registers and written once.
template <int LB, int HB>
void pack_codes(const gguf_format & f, const code_planes & p, const tile_rows & t, int64_t page, uint32_t * words) {
    constexpr int      B = LB + HB, F = 32 / B, clean = F * B;
    constexpr uint32_t lmask = (1u << LB) - 1, hmask = (1u << HB) - 1;
    for (int i = 0; i < f.cpp; ++i) {
        const int64_t   kt = f.cpp * page + i, b = 32 * kt / f.blk;
        const int       w0 = int(32 * kt % f.blk);
        const uint8_t * col[32];  // column n's block b
        for (int n = 0; n < 32; ++n) {
            col[n] = t.block(n, b);
        }
        const auto code = [&p, w0](const uint8_t * blk, int o, int r) {
            const int w = w0 + out_k(o, r);
            uint32_t  q = uint32_t(blk[p.lo.byte[w]] >> p.lo.shift[w]) & lmask;
            if constexpr (HB != 0) {
                q |= (uint32_t(blk[p.hi.byte[w]] >> p.hi.shift[w]) & hmask) << LB;
            }
            return q;
        };
        if constexpr (32 % B == 0) {
            for (int v = 0; v < B; ++v) {  // word-vector B i + v: rows o = F v + j
                for (int r = 0; r < 4; ++r) {
                    uint32_t acc[8] = {};
                    for (int j = 0; j < F; ++j) {
                        const int o = F * v + j, n0 = out_n(o, 0);
                        for (int c = 0; c < 8; ++c) {
                            acc[c] |= code(col[n0 + 2 * c], o, r) << B * j;
                        }
                    }
                    for (int c = 0; c < 8; ++c) {
                        words[lane_word(B * i + v, r, c)] = acc[c];
                    }
                }
            }
        } else {
            for (int r = 0; r < 4; ++r) {
                uint32_t acc[8][B] = {};
                for (int k = 0; k < 32; ++k) {
                    const int o = 16 * (k / 8 % 2) + 8 * (k / 16) + k % 8, n0 = out_n(o, 0);
                    if (k < clean) {
                        for (int c = 0; c < 8; ++c) {
                            acc[c][k / F] |= code(col[n0 + 2 * c], o, r) << B * (k % F);
                        }
                        continue;
                    }
                    for (int c = 0; c < 8; ++c) {
                        const uint32_t q = code(col[n0 + 2 * c], o, r);
                        for (int j = 0; j < B; ++j) {
                            const int bit = B * (k - clean) + j;
                            acc[c][bit / 2] |= (q >> j & 1) << (clean + bit % 2);
                        }
                    }
                }
                for (int c = 0; c < 8; ++c) {
                    for (int v = 0; v < B; ++v) {
                        words[lane_word(B * i + v, r, c)] = acc[c][v];
                    }
                }
            }
        }
    }
}

void pack_codes(const gguf_format & f, const code_planes & p, const tile_rows & t, int64_t page, uint32_t * words) {
    switch (p.lo.bits * 8 + p.hi.bits) {
        case 8 * 8: pack_codes<8, 0>(f, p, t, page, words); break;
        case 4 * 8: pack_codes<4, 0>(f, p, t, page, words); break;
        case 2 * 8: pack_codes<2, 0>(f, p, t, page, words); break;
        case 1 * 8: pack_codes<1, 0>(f, p, t, page, words); break;
        case 4 * 8 + 2: pack_codes<4, 2>(f, p, t, page, words); break;
        case 4 * 8 + 1: pack_codes<4, 1>(f, p, t, page, words); break;
        case 2 * 8 + 1: pack_codes<2, 1>(f, p, t, page, words); break;
        default: GGML_ASSERT(false);
    }
}

// build for the plane formats: group g's scale page and its G / cpp codes pages.
uint8_t * group_planes(const gguf_format & f, const code_planes & p, const tile_rows & t, int64_t g, uint8_t * out) {
    uint32_t S[10][16] = {};
    switch (f.ggml_type) {
        case Q8_0:
        case Q4_0:
        case IQ4_NL:
        case Q2_0:
        case Q1_0:   pair16(t, g, 0, S[0]); break;
        case TQ2_0:  pair16(t, g, 64, S[0]); break;
        case Q4_1:   pair16(t, g, 0, S[0]); pair16(t, g, 2, S[1]); break;  // d, m
        case Q5_0:   pair16(t, 2 * g, 0, S[0]); pair16(t, 2 * g + 1, 0, S[1]); break;  // K tile 2g's d, 2g + 1's
        case Q5_1:
            for (int i = 0; i < 2; ++i) {  // K tile 2g + i's d, m
                pair16(t, 2 * g + i, 0, S[2 * i]);
                pair16(t, 2 * g + i, 2, S[2 * i + 1]);
            }
            break;
        case MXFP4:  quad8(t, 2 * g, 0, 2 * g + 1, 0, S[0]); break;
        case NVFP4:  quad8(t, g / 2, 2 * (g % 2), g / 2, 2 * (g % 2) + 1, S[0]); break;  // K tile g's two scales
        case Q6_K:
        case Q2_K:
            {  // rows 0..7: the 16-element scales 2i, 2i + 1; d (, dmin)
                const int sc = f.ggml_type == Q6_K ? 192 : 0;
                for (int i = 0; i < 8; ++i) {
                    quad8(t, g, sc + 2 * i, g, sc + 2 * i + 1, S[i]);
                }
                pair16(t, g, f.ggml_type == Q6_K ? 208 : 80, S[8]);
                if (f.ggml_type == Q2_K) {
                    pair16(t, g, 82, S[9]);
                }
                break;
            }
        case Q4_K:
        case Q5_K:
        case Q3_K:
            {  // rows 0..2: the 12 scale bytes of column lane_col(w), rows 3..5: of the next column; d (, dmin)
                const int sc = f.ggml_type == Q3_K ? 96 : 4;
                for (int q = 0; q < 6; ++q) {
                    for (int w = 0; w < 16; ++w) {
                        S[q][w] = rd32(t.block(lane_col(w) + q / 3, g) + sc + 4 * (q % 3));
                    }
                }
                pair16(t, g, f.ggml_type == Q3_K ? 108 : 0, S[6]);
                if (f.ggml_type != Q3_K) {
                    pair16(t, g, 2, S[7]);
                }
                break;
            }
        case IQ4_XS:
            // rows 0..2 as one 96-bit field per word: the 6-bit scale j of column lane_col(w) + b at bit 48 b + 6 j; d
            for (int w = 0; w < 16; ++w) {
                uint64_t ls[2] = {};
                for (int b = 0; b < 2; ++b) {
                    const uint8_t * B = t.block(lane_col(w) + b, g);
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t v = (B[4 + j / 2] >> 4 * (j % 2) & 15) | (rd16(B + 2) >> 2 * j & 3) << 4;
                        ls[b] |= uint64_t(v) << 6 * j;
                    }
                }
                S[0][w] = uint32_t(ls[0]);
                S[1][w] = uint32_t(ls[0] >> 32 | ls[1] << 16);
                S[2][w] = uint32_t(ls[1] >> 16);
            }
            pair16(t, g, 0, S[3]);
            break;
        default: GGML_ASSERT(false);
    }
    // One codes page per group: codes, then the scale page, so one contiguous read fills an L1 page in the decoder's
    // order (codes from row 0, scale fields from the next 4-row boundary).
    const int pages = f.G / f.cpp;
    uint32_t  words[320];  // the largest codes page, Q5_K's
    if (pages > 1) {
        out = put(out, S[0], 16 * f.scale_rows);
    }
    for (int i = 0; i < pages; ++i) {
        pack_codes(f, p, t, pages * g + i, words);
        out = put(out, words, f.code_bytes / 4);
    }
    if (pages == 1) {
        out = put(out, S[0], 16 * f.scale_rows);
    }
    return out;
}

// TQ1_0: one codes page of the base-3 bytes for the group's eight K tiles, then the scale page.
// Codes, byte j of lane (r, c): word-vector 4a + 2h + b (K tiles 0..4) holds qs[16h + 4j + r] of column 16a + 2c + b,
// word-vector 8 + 2a + b (K tiles 5..7) qs[32 + 4j + r] (ckernel_sfpu_gguf_formats.h tq1_0_body).
// Scale page: rows 0 and 1 word w = qh of column lane_col(w), of the next column; row 2 = d.
uint8_t * group_tq1_0(const tile_rows & t, int64_t g, uint8_t * out) {
    uint32_t words[384] = {};
    for (int v = 0; v < 12; ++v) {
        const int a = v < 8 ? v / 4 : (v - 8) / 2, b = v % 2, first = v < 8 ? 16 * (v / 2 % 2) : 32;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 8; ++c) {
                for (int j = 0; j < 4; ++j) {
                    words[lane_word(v, r, c)] |= uint32_t(t.block(16 * a + 2 * c + b, g)[first + 4 * j + r]) << 8 * j;
                }
            }
        }
    }
    out = put(out, words, 384);
    uint32_t S[3][16];
    for (int w = 0; w < 16; ++w) {
        S[0][w] = rd32(t.block(lane_col(w), g) + 48);
        S[1][w] = rd32(t.block(lane_col(w) + 1, g) + 48);
    }
    pair16(t, g, 52, S[2]);
    return put(out, S[0], 48);
}

// --------------------------------------------------------------------------------------------- codebook formats
// Each: per 256-element block a scale page, then per K tile (sub-block s) a codes page whose layout the reader's grid
// lookup (gguf_iq_lookup.h) and the decoder (ckernel_sfpu_gguf_formats.h) define; see fmt_prepare's build_<fmt>.

// build_iq2_xxs: d; per K tile: column n's sign word (128 B), index words (128 B).
uint8_t * group_iq2_xxs(const tile_rows & t, int64_t g, uint8_t * out) {
    uint32_t d[16];
    pair16(t, g, 0, d);
    out = put(out, d, 16);
    for (int s = 0; s < 8; ++s, out += 256) {
        for (int n = 0; n < 32; ++n) {
            const uint32_t sw = sign_word(rd32(t.block(n, g) + 6 + 8 * s));
            memcpy(out + 4 * n, &sw, 4);
        }
        idx_words(t, g, 2 + 8 * s, out + 128);
    }
    return out;
}

// build_iq1_s: d; per K tile: index words (128 B), high bits (64 B; in half b of word j bits 6, 7, 14 the scale and
// bit 15 the delta sign of column nib_col(2j + b)).
uint8_t * group_iq1_s(const tile_rows & t, int64_t g, uint8_t * out) {
    uint32_t d[16];
    pair16(t, g, 0, d);
    out = put(out, d, 16);
    for (int s = 0; s < 8; ++s) {
        idx_words(t, g, 2 + 4 * s, out);
        uint32_t hn[32][4], hi[16];
        for (int m = 0; m < 32; ++m) {
            for (int k = 0; k < 4; ++k) {
                hn[m][k] = rd16(t.block(idx_col(m % 8, k), g) + 34 + 2 * s) >> 3 * (m / 8) & 7;
            }
        }
        lane_highs(hn, 3, hi);
        for (int m = 0; m < 32; ++m) {
            const uint32_t nib = rd16(t.block(nib_col(m), g) + 34 + 2 * s) >> 12;
            const int      o   = 16 * (m % 2);
            hi[m / 2] |= (nib & 3) << (o + 6) | (nib >> 2 & 1) << (o + 14) | (nib >> 3) << (o + 15);
        }
        out = put(out + 128, hi, 16);
    }
    return out;
}

// build_iq2_s: d; per K tile: column n's sign bits (128 B), index low bytes (128 B), high bits (64 B; in half b of
// word j bits 4..7 / 12..15 the scales of column nib_col(2j + b)).
uint8_t * group_iq2_s(const tile_rows & t, int64_t g, uint8_t * out) {
    uint32_t d[16];
    pair16(t, g, 0, d);
    out = put(out, d, 16);
    for (int s = 0; s < 8; ++s) {
        col_words(t, g, 34 + 4 * s, out);
        idx_words(t, g, 2 + 4 * s, out + 128);
        uint32_t hn[32][4], hi[16];
        for (int m = 0; m < 32; ++m) {
            for (int k = 0; k < 4; ++k) {
                hn[m][k] = t.block(idx_col(m % 8, k), g)[66 + s] >> 2 * (m / 8) & 3;
            }
        }
        lane_highs(hn, 2, hi);
        for (int m = 0; m < 32; ++m) {
            const uint32_t s8 = t.block(nib_col(m), g)[74 + s];
            const int      o  = 16 * (m % 2);
            hi[m / 2] |= (s8 & 15) << (o + 4) | (s8 >> 4) << (o + 12);
        }
        out = put(out + 256, hi, 16);
    }
    return out;
}

// build_iq3_s: d; per K tile: column n's sign bits (128 B), IQ3 index words (256 B), 48 B: word i < 8 holds the high
// index bits of index words 8i + j, bytes 0..3 at bits j, 8 + j, 16 + j, 24 + j; byte 8a + c of words 8..11 = the
// scales of columns 16a + 2c (low nibble) and 16a + 2c + 1.
uint8_t * group_iq3_s(const tile_rows & t, int64_t g, uint8_t * out) {
    uint32_t d[16];
    pair16(t, g, 0, d);
    out = put(out, d, 16);
    for (int s = 0; s < 8; ++s) {
        col_words(t, g, 74 + 4 * s, out);
        idx3_words(t, g, 2 + 8 * s, out + 128);
        uint32_t W[12] = {};
        for (int m = 0; m < 64; ++m) {
            const int a = m / 32, gg = m / 8 % 4, c = m % 8;
            for (int k = 0; k < 4; ++k) {
                const uint32_t qh = t.block(16 * a + 2 * c + k % 2, g)[66 + s];
                W[m / 8] |= (qh >> (gg + 4 * (k / 2)) & 1) << (8 * k + m % 8);
            }
        }
        uint8_t * scb = reinterpret_cast<uint8_t *>(W + 8);
        const int sh  = 4 * (s % 2);  // sub-block s's scale nibble
        for (int i = 0; i < 16; ++i) {
            const int n = 16 * (i / 8) + 2 * (i % 8);
            scb[i] = uint8_t((t.block(n, g)[106 + s / 2] >> sh & 15) |
                             (t.block(n + 1, g)[106 + s / 2] >> sh & 15) << 4);
        }
        out = put(out + 384, W, 12);
    }
    return out;
}

// build_iq3_xxs: d; per K tile: column n's sign word as IQ2_XXS's (128 B), IQ3 index words (256 B).
uint8_t * group_iq3_xxs(const tile_rows & t, int64_t g, uint8_t * out) {
    uint32_t d[16];
    pair16(t, g, 0, d);
    out = put(out, d, 16);
    for (int s = 0; s < 8; ++s, out += 384) {
        for (int n = 0; n < 32; ++n) {
            const uint32_t sw = sign_word(rd32(t.block(n, g) + 66 + 4 * s));
            memcpy(out + 4 * n, &sw, 4);
        }
        idx3_words(t, g, 2 + 8 * s, out + 128);
    }
    return out;
}

// build_iq2_xs: 320-byte scale page (row u < 4, word w: byte 2t + b = the scale byte of column lane_col(w) + b for K
// tile 2u + t; row 4: d); per K tile: 128 B, word 16 (l / 2) + 2c + l % 2, byte k: entry l of column idx_col(c, k), its
// 7-bit sign index and grid index bit 8 in bit 7; 128 B, word 8 l + c: the same entries' grid index bits 0..7.
uint8_t * group_iq2_xs(const tile_rows & t, int64_t g, uint8_t * out) {
    uint32_t S[5][16] = {};
    for (int u = 0; u < 4; ++u) {
        for (int j = 0; j < 4; ++j) {
            for (int w = 0; w < 16; ++w) {
                S[u][w] |= uint32_t(t.block(lane_col(w) + j % 2, g)[66 + 2 * u + j / 2]) << 8 * j;
            }
        }
    }
    pair16(t, g, 0, S[4]);
    out = put(out, S[0], 80);
    for (int s = 0; s < 8; ++s, out += 256) {
        for (int m = 0; m < 32; ++m) {
            const int l = m / 8, c = m % 8, sign = 16 * (l / 2) + l % 2 + 2 * c;
            for (int k = 0; k < 4; ++k) {
                const uint16_t e = rd16(t.block(idx_col(c, k), g) + 2 + 8 * s + 2 * l);
                out[4 * sign + k]    = uint8_t(e >> 9 | (e >> 8 & 1) << 7);
                out[128 + 4 * m + k] = uint8_t(e);
            }
        }
    }
    return out;
}

// build_iq1_m: 256-byte scale page (rows 0..2, word w: the 3-bit scale of column lane_col(w) + b, elements 16h ..
// 16h + 15 of K tile s as field f = 4s + 2b + h at bit 3 (f % 10) of row f / 10, f < 30; fields 30, 31: bits 0..1 at
// bits 30..31 of rows 0 and 1, bit 2 at bit f of row 2; row 3: d, the fp16 in the scale words' top nibbles); per K
// tile: index words (128 B), high bits as IQ1_S's with column nib_col(2j + b)'s four delta signs at bits 6, 7, 14, 15.
uint8_t * group_iq1_m(const tile_rows & t, int64_t g, uint8_t * out) {
    uint32_t S[4][16] = {};
    for (int w = 0; w < 16; ++w) {
        for (int f = 0; f < 32; ++f) {
            const int      j = 2 * (f / 4) + f % 2;  // scale j of the block: sub-block j / 2, half j % 2
            const uint32_t v = rd16(t.block(lane_col(w) + f / 2 % 2, g) + 48 + 2 * (j / 4)) >> 3 * (j % 4) & 7;
            if (f < 30) {
                S[f / 10][w] |= v << 3 * (f % 10);
            } else {
                S[f - 30][w] |= (v & 3) << 30;
                S[2][w] |= (v >> 2) << f;
            }
        }
        for (int b = 0; b < 2; ++b) {
            const uint8_t * sc = t.block(lane_col(w) + b, g) + 48;
            const uint32_t  d  = rd16(sc) >> 12 | (rd16(sc + 2) >> 8 & 0xF0) | (rd16(sc + 4) >> 4 & 0xF00) |
                               (rd16(sc + 6) & 0xF000);
            S[3][w] |= d << 16 * b;
        }
    }
    out = put(out, S[0], 64);
    for (int s = 0; s < 8; ++s) {
        idx_words(t, g, 4 * s, out);
        // qh nibble l of sub-block s: 3 high index bits, the delta sign in bit 3
        const auto qh = [&t, g, s](int n, int l) {
            return uint32_t(t.block(n, g)[32 + 2 * s + l / 2] >> 4 * (l % 2) & 15);
        };
        uint32_t hn[32][4], hi[16];
        for (int m = 0; m < 32; ++m) {
            for (int k = 0; k < 4; ++k) {
                hn[m][k] = qh(idx_col(m % 8, k), m / 8) & 7;
            }
        }
        lane_highs(hn, 3, hi);
        const int pos[4] = { 6, 7, 14, 15 };
        for (int m = 0; m < 32; ++m) {
            for (int e = 0; e < 4; ++e) {
                hi[m / 2] |= (qh(nib_col(m), e) >> 3) << (16 * (m % 2) + pos[e]);
            }
        }
        out = put(out + 128, hi, 16);
    }
    return out;
}

// level_table of one grid: entry -> code[byte i] at bits w i.
template <typename T, size_t n>
std::vector<uint16_t> grid_levels(const T (&grid)[n], const uint8_t (&code)[256], int w) {
    std::vector<uint16_t> levels(n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t e = 0; e < sizeof(T); ++e) {
            const uint8_t v = uint8_t(grid[i] >> 8 * e);
            GGML_ASSERT(code[v] != 0xFF);
            levels[i] |= uint16_t(code[v] << w * e);
        }
    }
    return levels;
}

}  // namespace

const gguf_format * gguf_format_of(int ggml_type) {
    for (const gguf_format & f : gguf_formats) {
        if (f.ggml_type == ggml_type) {
            return &f;
        }
    }
    return nullptr;
}

size_t gguf_records_size(int ggml_type, int64_t N, int64_t K) {
    const gguf_format * f = gguf_format_of(ggml_type);
    if (!f || N <= 0 || K <= 0 || N % 32 || K % (32 * f->G) || K % f->blk) {
        return 0;
    }
    return size_t(N) * size_t(K / f->blk) * size_t(f->bb);
}

int64_t gguf_records_k(int ggml_type, int64_t K) {
    const gguf_format * f = gguf_format_of(ggml_type);
    if (!f || K <= 0 || K % f->blk) {
        return 0;
    }
    int64_t step = 32 * f->G;
    while (step % f->blk) {
        step += 32 * f->G;
    }
    return (K + step - 1) / step * step;
}

namespace {

// planes_of for every format, built once.
const code_planes & planes_for(const gguf_format & f) {
    static const std::vector<code_planes> all = [] {
        std::vector<code_planes> v;
        for (const gguf_format & g : gguf_formats) {
            v.push_back(planes_of(g.ggml_type, g.blk));
        }
        return v;
    }();
    return all[size_t(&f - gguf_formats)];
}

}  // namespace

void gguf_pack_groups(int ggml_type, const uint8_t * blocks, int64_t N, int64_t K, int64_t nt, int64_t g0, int64_t g1,
                      uint8_t * out) {
    const gguf_format * f      = gguf_format_of(ggml_type);
    const int64_t       groups = f ? K / 32 / f->G : 0;
    GGML_ASSERT(gguf_records_size(ggml_type, N, K) != 0 && nt >= 0 && 32 * nt < N && 0 <= g0 && g0 <= g1 && g1 <= groups);
    const code_planes & p         = planes_for(*f);
    const size_t        row_bytes = size_t(K / f->blk) * f->bb;
    const tile_rows     t         = { blocks + size_t(32 * nt) * row_bytes, row_bytes, f->bb };
    uint8_t * const     first     = out;
    for (int64_t g = g0; g < g1; ++g) {
        switch (ggml_type) {
            case IQ2_XXS: out = group_iq2_xxs(t, g, out); break;
            case IQ1_S:   out = group_iq1_s(t, g, out); break;
            case IQ2_S:   out = group_iq2_s(t, g, out); break;
            case IQ3_S:   out = group_iq3_s(t, g, out); break;
            case IQ3_XXS: out = group_iq3_xxs(t, g, out); break;
            case IQ2_XS:  out = group_iq2_xs(t, g, out); break;
            case IQ1_M:   out = group_iq1_m(t, g, out); break;
            case TQ1_0:   out = group_tq1_0(t, g, out); break;
            default:      out = group_planes(*f, p, t, g, out); break;
        }
    }
    GGML_ASSERT(out == first + size_t(g1 - g0) * (32 * row_bytes / size_t(groups)));  // records size == native
}

void gguf_pack(int ggml_type, const uint8_t * blocks, int64_t N, int64_t K, uint8_t * records) {
    const gguf_format * f = gguf_format_of(ggml_type);
    GGML_ASSERT(gguf_records_size(ggml_type, N, K) != 0);
    const size_t row_bytes = size_t(K / f->blk) * f->bb;
    for (int64_t nt = 0; nt < N / 32; ++nt) {
        gguf_pack_groups(ggml_type, blocks, N, K, nt, 0, K / 32 / f->G, records + size_t(32 * nt) * row_bytes);
    }
}

namespace {

// Where gguf_pack puts each bit of one period of an N tile: P groups whose K span is whole blocks (P = 1 unless a block
// spans groups). src[o] is the GGUF bit that records bit o of the period holds: bit s % 8 of byte s / 8 of the 32 rows
// of in_bytes bytes, row s / (8 in_bytes).
struct unpack_map {
    int64_t               period_k = 0;
    size_t                in_bytes = 0;
    std::vector<uint32_t> src;
    const char *          refusal = nullptr;
};

unpack_map make_unpack_map(const gguf_format & f) {
    unpack_map m;
    int64_t groups = 1;
    while (32 * f.G * groups % f.blk) {
        groups++;
    }
    m.period_k            = 32 * f.G * groups;
    m.in_bytes            = size_t(m.period_k / f.blk) * f.bb;
    const size_t bytes    = 32 * m.in_bytes, bits = 8 * bytes;
    std::vector<uint8_t> in(bytes), out(bytes);
    std::vector<uint32_t> code(bits, 0);
    // pass j sets each input bit whose index + 1 has bit j: an output bit then spells its source's index + 1
    for (int j = 0; (bits + 1) >> j; ++j) {
        for (size_t i = 0; i < bits; ++i) {
            in[i / 8] = uint8_t((in[i / 8] & ~(1u << i % 8)) | ((i + 1) >> j & 1) << i % 8);
        }
        gguf_pack(f.ggml_type, in.data(), 32, m.period_k, out.data());
        for (size_t o = 0; o < bits; ++o) {
            code[o] |= uint32_t(out[o / 8] >> o % 8 & 1) << j;
        }
    }
    std::vector<bool> seen(bits, false);
    m.src.resize(bits);
    for (size_t o = 0; o < bits; ++o) {
        if (code[o] == 0 || code[o] > bits || seen[code[o] - 1]) {
            m.refusal = "the packer does not move each GGUF bit to one record bit";
            return m;
        }
        seen[code[o] - 1] = true;
        m.src[o]          = code[o] - 1;
    }
    // the map holds only if the packer is a pure bit move: check it on random blocks
    std::mt19937 rng(1234);
    std::vector<uint8_t> back(bytes);
    for (int t = 0; t < 4; ++t) {
        for (uint8_t & b : in) {
            b = uint8_t(rng());
        }
        gguf_pack(f.ggml_type, in.data(), 32, m.period_k, out.data());
        std::fill(back.begin(), back.end(), uint8_t(0));
        for (size_t o = 0; o < bits; ++o) {
            back[m.src[o] / 8] |= uint8_t((out[o / 8] >> o % 8 & 1) << m.src[o] % 8);
        }
        if (back != in) {
            m.refusal = "the packer is not a pure bit move";
            return m;
        }
    }
    return m;
}

const unpack_map & unpack_map_for(const gguf_format & f) {
    static std::array<std::once_flag, 25> once;
    static std::array<unpack_map, 25>     maps;
    const size_t                          i = size_t(&f - gguf_formats);
    std::call_once(once[i], [&] { maps[i] = make_unpack_map(f); });
    return maps[i];
}

}  // namespace

const char * gguf_unpack_refusal(int ggml_type) {
    const gguf_format * f = gguf_format_of(ggml_type);
    return f == nullptr ? "the decoder has no format for this type" : unpack_map_for(*f).refusal;
}

void gguf_unpack(int ggml_type, const uint8_t * records, int64_t N, int64_t K, uint8_t * blocks) {
    const gguf_format * f = gguf_format_of(ggml_type);
    GGML_ASSERT(gguf_records_size(ggml_type, N, K) != 0);
    const unpack_map & m = unpack_map_for(*f);
    GGML_ASSERT(m.refusal == nullptr && K % m.period_k == 0);
    const size_t row_bytes = size_t(K / f->blk) * f->bb, period_bytes = 32 * m.in_bytes, row_bits = 8 * m.in_bytes;
    memset(blocks, 0, size_t(N) * row_bytes);
    // records of rows [32 nt, 32 nt + 32) sit where those rows' GGUF bytes sit, period p after period p - 1
    for (int64_t nt = 0; nt < N / 32; ++nt) {
        const uint8_t * rec = records + size_t(32 * nt) * row_bytes;
        uint8_t *       out = blocks + size_t(32 * nt) * row_bytes;
        for (int64_t p = 0; p < K / m.period_k; ++p, rec += period_bytes) {
            uint8_t * base = out + size_t(p) * m.in_bytes;
            for (size_t ob = 0; ob < period_bytes; ++ob) {
                for (uint32_t v = rec[ob], o = uint32_t(8 * ob); v; v >>= 1, ++o) {
                    if (v & 1) {
                        const uint32_t s = m.src[o];
                        base[size_t(s / row_bits) * row_bytes + s % row_bits / 8] |= uint8_t(1u << s % 8);
                    }
                }
            }
        }
    }
}

void gguf_tq1_0_to_tq2_0(const uint8_t * blocks, int64_t count, uint8_t * out) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    for (int64_t i = 0; i < count; ++i) {
        const block_tq1_0 * x = reinterpret_cast<const block_tq1_0 *>(blocks) + i;
        block_tq2_0 *       y = reinterpret_cast<block_tq2_0 *>(out) + i;
        memset(y->qs, 0, sizeof(y->qs));
        for (int e = 0; e < QK_K; ++e) {
            // element e: trit n of byte q (dequantize_row_tq1_0's order)
            const int     n = e < 160 ? e / 32 : e < 240 ? (e - 160) / 16 : (e - 240) / 4;
            const uint8_t q = e < 160 ? x->qs[e % 32] : e < 240 ? x->qs[32 + (e - 160) % 16] : x->qh[(e - 240) % 4];
            const uint8_t m = uint8_t(q * pow3[n]);
            y->qs[32 * (e / 128) + e % 32] |= uint8_t((uint16_t(m) * 3 >> 8) << 2 * (e % 128 / 32));
        }
        y->d = x->d;
    }
}

void gguf_tq2_0_to_tq1_0(const uint8_t * blocks, int64_t count, uint8_t * out) {
    for (int64_t i = 0; i < count; ++i) {
        const block_tq2_0 * x = reinterpret_cast<const block_tq2_0 *>(blocks) + i;
        block_tq1_0 *       y = reinterpret_cast<block_tq1_0 *>(out) + i;
        const auto trit = [x](int e) {
            const int t = x->qs[32 * (e / 128) + e % 32] >> 2 * (e % 128 / 32) & 3;
            GGML_ASSERT(t < 3 && "TQ2_0 code 3 has no TQ1_0 value");
            return t;
        };
        // byte b: trits n = 0..4 (most significant first) of elements first + stride n; qh's fifth trit is 0
        const auto encode = [&trit](int first, int stride, int n_trits) {
            uint32_t q = 0;
            for (int n = 0; n < 5; ++n) {
                q = 3 * q + (n < n_trits ? trit(first + stride * n) : 0);
            }
            return uint8_t((q * 256 + 242) / 243);
        };
        for (int m = 0; m < 32; ++m) {
            y->qs[m] = encode(m, 32, 5);
        }
        for (int m = 0; m < 16; ++m) {
            y->qs[32 + m] = encode(160 + m, 16, 5);
        }
        for (int j = 0; j < 4; ++j) {
            y->qh[j] = encode(240 + j, 4, 4);
        }
        y->d = x->d;
    }
}

bool gguf_tq1_0_is_canonical(const uint8_t * blocks, int64_t count) {
    std::vector<uint8_t> tq2(sizeof(block_tq2_0)), back(sizeof(block_tq1_0));
    for (int64_t i = 0; i < count; ++i) {
        const uint8_t * b = blocks + size_t(i) * sizeof(block_tq1_0);
        gguf_tq1_0_to_tq2_0(b, 1, tq2.data());
        gguf_tq2_0_to_tq1_0(tq2.data(), 1, back.data());
        if (memcmp(back.data(), b, sizeof(block_tq1_0)) != 0) {
            return false;
        }
    }
    return true;
}

std::vector<uint16_t> gguf_level_table(int ggml_type) {
    // The level code of each grid value: IQ2 grids (8, 25, 43), IQ1 (-1, 0, 1), IQ3_S (1, 3, .., 15): its index;
    // IQ3_XXS (4, 12, .., 52, 62): f = 0..6 and 8 for 62, so that the value is 65 - |61 - 8 f|.
    uint8_t code[256];
    memset(code, 0xFF, sizeof(code));
    switch (ggml_type) {
        case IQ2_XXS:
        case IQ2_XS:
        case IQ2_S:
            code[0x08] = 0, code[0x19] = 1, code[0x2b] = 2;
            return ggml_type == IQ2_XXS ? grid_levels(iq2xxs_grid, code, 2) :
                   ggml_type == IQ2_XS  ? grid_levels(iq2xs_grid, code, 2) :
                                          grid_levels(iq2s_grid, code, 2);
        case IQ1_S:
        case IQ1_M:
            code[0xff] = 0, code[0x00] = 1, code[0x01] = 2;
            return grid_levels(iq1s_grid, code, 2);
        case IQ3_S:
            for (int i = 0; i < 8; ++i) {
                code[2 * i + 1] = uint8_t(i);
            }
            return grid_levels(iq3s_grid, code, 3);
        case IQ3_XXS:
            for (int i = 0; i < 7; ++i) {
                code[4 + 8 * i] = uint8_t(i);
            }
            code[62] = 8;
            return grid_levels(iq3xxs_grid, code, 4);
        default:
            return {};
    }
}
