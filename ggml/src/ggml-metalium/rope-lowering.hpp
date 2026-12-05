// SPDX-License-Identifier: MIT

#pragma once

// Host side of the RoPE lowering: the admission predicate, the column plan the reader follows and the coefficient rows the
// compute kernel turns into angles. ggml and <cmath> only, so the no-device test runs it against the CPU reference.

#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

// A 32 x 32 tile is four 16 x 16 faces; face (r / 16) * 2 + c / 16 holds element (r, c) at (r % 16) * 16 + c % 16
// (must match rope_reader.cpp).
constexpr uint32_t GGML_METALIUM_ROPE_TILE = 32;
// The plan words per tile of the head the reader consumes (must match rope_reader.cpp): the run count, then up to six runs
// of (destination column, count, source tile, source column) that copy the partner columns into the partner tile. A tile
// holds at most four column roles; the pair members' sources cross at most one tile boundary each.
constexpr uint32_t GGML_METALIUM_ROPE_RUNS_MAX = 6;
constexpr uint32_t GGML_METALIUM_ROPE_RUN_WORDS = 4;
constexpr uint32_t GGML_METALIUM_ROPE_PLAN_STRIDE = 1 + GGML_METALIUM_ROPE_RUNS_MAX * GGML_METALIUM_ROPE_RUN_WORDS;
// The coefficient tile gives each position section four rows, the first three the terms its split position
// multiplies (must match rope_compute.cpp).
constexpr uint32_t GGML_METALIUM_ROPE_SECTION_ROWS = 4;
constexpr uint32_t GGML_METALIUM_ROPE_TERMS = 3;

struct ggml_metalium_rope_params {
    int32_t n_dims;
    int32_t mode;
    int32_t n_ctx_orig;
    int32_t n_offs;
    std::array<int32_t, GGML_MROPE_SECTIONS> sections;
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    int64_t head_dim;       // ne0 of the rotated tensor
    int64_t factor_width;   // ne0 of the frequency factors, 0 without them
};

inline ggml_metalium_rope_params ggml_metalium_rope_params_of(const ggml_tensor * node)
{
    ggml_metalium_rope_params p{};
    const int32_t * words = reinterpret_cast<const int32_t *>(node->op_params);
    p.n_dims = words[1];
    p.mode = words[2];
    p.n_ctx_orig = words[4];
    std::memcpy(&p.freq_base, words + 5, sizeof(float));
    std::memcpy(&p.freq_scale, words + 6, sizeof(float));
    std::memcpy(&p.ext_factor, words + 7, sizeof(float));
    std::memcpy(&p.attn_factor, words + 8, sizeof(float));
    std::memcpy(&p.beta_fast, words + 9, sizeof(float));
    std::memcpy(&p.beta_slow, words + 10, sizeof(float));
    std::memcpy(p.sections.data(), words + 11, sizeof(p.sections));
    p.n_offs = words[15];
    p.head_dim = node->ne[0];
    p.factor_width = node->src[2] != nullptr ? node->src[2]->ne[0] : 0;
    return p;
}

// MROPE, IMROPE and VISION read four position rows (t, h, w, e) per token.
inline bool ggml_metalium_rope_multi_section(int32_t mode) { return (mode & GGML_ROPE_TYPE_MROPE) != 0; }

// The rotated pairs: n_dims / 2, except VISION, whose pairs are n_dims apart over a head of 2 * n_dims.
inline int64_t ggml_metalium_rope_pairs(const ggml_metalium_rope_params & p)
{
    return p.mode == GGML_ROPE_TYPE_VISION ? p.n_dims : p.n_dims / 2;
}

// The parameters' part of ggml_metalium_rope_refusal: the mode, the rotated window inside the head and the sections.
inline const char * ggml_metalium_rope_params_refusal(const ggml_metalium_rope_params & p)
{
    switch (p.mode) {
        case GGML_ROPE_TYPE_NORMAL:
        case GGML_ROPE_TYPE_NEOX:
        case GGML_ROPE_TYPE_MROPE:
        case GGML_ROPE_TYPE_IMROPE:
        case GGML_ROPE_TYPE_VISION:
            break;
        default:
            return "the mode is none of NORMAL, NEOX, MROPE, IMROPE, VISION";
    }
    // n_dims 0 rotates nothing and is admitted: it is the form of the model loader's placement probe, and admitting it places
    // the factors on the device next to the nodes that read them (one scheduler split fewer per graph). The table of no pair
    // is all zero, so the kernel passes every column through, as the CPU does. The factors' F32 values stay on the host in the
    // whole-upload shadow whichever buffer holds them.
    if (p.n_dims < 0) {
        return "n_dims is not negative";
    }
    if (p.n_dims % 2 != 0 || p.n_offs < 0 || p.n_offs % 2 != 0) {
        return "n_dims and the window offset are even";
    }
    if (p.mode == GGML_ROPE_TYPE_VISION) {
        if (p.n_offs != 0 || 2 * static_cast<int64_t>(p.n_dims) != p.head_dim) {
            return "VISION rotates pairs n_dims apart over a head of 2 * n_dims";
        }
    } else if (p.n_offs + static_cast<int64_t>(p.n_dims) > p.head_dim) {
        return "the rotated window [n_offs, n_offs + n_dims) lies inside the head";
    }
    if (ggml_metalium_rope_multi_section(p.mode) && p.sections[0] <= 0 && p.sections[1] <= 0 && p.sections[2] <= 0) {
        return "a multi-section node names at least one section";
    }
    return nullptr;
}

// nullptr when the device runs the node, else why it stays on the host. Every condition is ggml's own contract for the op
// or a dtype the kernel unpacks; the shapes themselves are unrestricted.
inline const char * ggml_metalium_rope_refusal(const ggml_tensor * node)
{
    if (node == nullptr || node->op != GGML_OP_ROPE || node->src[0] == nullptr || node->src[1] == nullptr) {
        return "not a ROPE node";
    }
    const ggml_type type = node->src[0]->type;
    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        return "the rotated tensor is F32, F16 or BF16";
    }
    if (node->src[1]->type != GGML_TYPE_I32) {
        return "positions are I32";
    }
    const ggml_metalium_rope_params p = ggml_metalium_rope_params_of(node);
    if (const char * refusal = ggml_metalium_rope_params_refusal(p)) {
        return refusal;
    }
    const bool multi = ggml_metalium_rope_multi_section(p.mode);
    if (node->src[1]->ne[0] != (multi ? 4 : 1) * node->ne[2]) {
        return "one position per token (four rows for a multi-section node)";
    }
    if (node->src[2] != nullptr) {
        if (node->src[2]->type != GGML_TYPE_F32) {
            return "frequency factors are F32";
        }
        if (node->src[2]->ne[0] < ggml_metalium_rope_pairs(p)) {
            return "the frequency factors cover every rotated pair";
        }
    }
    return nullptr;
}

// The two column pairings the kernel rotates: adjacent columns (NORMAL) and columns half the window apart (NEOX,
// MROPE, IMROPE; VISION over the whole head).
enum class ggml_metalium_rope_pairing : uint32_t {
    adjacent = 0,
    half = 1,
};

struct ggml_metalium_rope_lowering {
    ggml_metalium_rope_pairing pairing;
    uint32_t position_rows;      // 1, or the four (t, h, w, e) rows of a multi-section node
    uint32_t head_cols;          // head_dim rounded up to whole tiles
    uint32_t window_begin;       // rotated columns [window_begin, window_end)
    uint32_t window_end;
    uint32_t first_active_tile;  // tiles meeting the window; the others pass through untouched
    uint32_t active_tiles;
    float mscale;                // the YaRN magnitude scale on cos and sin (rope_yarn)
};

// Requires ggml_metalium_rope_refusal(node) == nullptr.
inline ggml_metalium_rope_lowering ggml_metalium_rope_lowering_of(const ggml_metalium_rope_params & p)
{
    ggml_metalium_rope_lowering l{};
    l.pairing = p.mode == GGML_ROPE_TYPE_NORMAL ? ggml_metalium_rope_pairing::adjacent : ggml_metalium_rope_pairing::half;
    l.position_rows = ggml_metalium_rope_multi_section(p.mode) ? GGML_MROPE_SECTIONS : 1;
    l.head_cols = static_cast<uint32_t>((p.head_dim + GGML_METALIUM_ROPE_TILE - 1) / GGML_METALIUM_ROPE_TILE) * GGML_METALIUM_ROPE_TILE;
    l.window_begin = static_cast<uint32_t>(p.n_offs);
    l.window_end = l.window_begin + 2 * static_cast<uint32_t>(ggml_metalium_rope_pairs(p));
    l.first_active_tile = l.window_begin / GGML_METALIUM_ROPE_TILE;
    l.active_tiles = (l.window_end + GGML_METALIUM_ROPE_TILE - 1) / GGML_METALIUM_ROPE_TILE - l.first_active_tile;
    l.mscale = p.attn_factor * (p.ext_factor != 0.0f ? 1.0f + 0.1f * logf(1.0f / p.freq_scale) : 1.0f);
    return l;
}

// The column that column j is rotated against; j itself outside the window.
inline uint32_t ggml_metalium_rope_partner(const ggml_metalium_rope_lowering & l, uint32_t j)
{
    if (j < l.window_begin || j >= l.window_end) {
        return j;
    }
    if (l.pairing == ggml_metalium_rope_pairing::adjacent) {
        return j ^ 1u;   // window_begin is even, so the pair (2m, 2m + 1) is aligned to it
    }
    const uint32_t half = (l.window_end - l.window_begin) / 2;
    return j - l.window_begin < half ? j + half : j - half;
}

// The plan words (GGML_METALIUM_ROPE_PLAN_STRIDE per tile of the head): the runs of partner columns the reader copies into
// the partner tile of every active tile. The adjacent pairing finds its partner in the other lane parity of the tile
// itself and carries no run.
inline std::vector<uint32_t> ggml_metalium_rope_plan(const ggml_metalium_rope_lowering & l)
{
    std::vector<uint32_t> words((l.head_cols / GGML_METALIUM_ROPE_TILE) * GGML_METALIUM_ROPE_PLAN_STRIDE, 0u);
    if (l.pairing != ggml_metalium_rope_pairing::half) {
        return words;
    }
    for (uint32_t tile = l.first_active_tile; tile < l.first_active_tile + l.active_tiles; ++tile) {
        uint32_t * plan = words.data() + tile * GGML_METALIUM_ROPE_PLAN_STRIDE;
        const uint32_t end = (tile + 1) * GGML_METALIUM_ROPE_TILE;
        for (uint32_t j = tile * GGML_METALIUM_ROPE_TILE; j < end;) {
            const uint32_t begin = j;
            const uint32_t source = ggml_metalium_rope_partner(l, begin);
            while (j + 1 < end && ggml_metalium_rope_partner(l, j + 1) == source + (j + 1 - begin) &&
                   (source + (j + 1 - begin)) / GGML_METALIUM_ROPE_TILE == source / GGML_METALIUM_ROPE_TILE) {
                ++j;
            }
            ++j;
            GGML_ASSERT(plan[0] < GGML_METALIUM_ROPE_RUNS_MAX);
            uint32_t * run = plan + 1 + plan[0]++ * GGML_METALIUM_ROPE_RUN_WORDS;
            run[0] = begin % GGML_METALIUM_ROPE_TILE;
            run[1] = j - begin;
            run[2] = source / GGML_METALIUM_ROPE_TILE;
            run[3] = source % GGML_METALIUM_ROPE_TILE;
        }
    }
    return words;
}

// A position as c + 2^11 b + 2^22 a with b, c in [0, 2047] and a in [-512, 512], whole numbers fp32 holds exactly, of the
// value ggml-cpu starts the angle from: the position rounded to the nearest float, ties to even (must match
// rope_compute.cpp split_position).
inline std::array<int32_t, GGML_METALIUM_ROPE_TERMS> ggml_metalium_rope_position_split(int32_t position)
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
    return {static_cast<int32_t>(q & 2047), static_cast<int32_t>((q >> 11) & 2047), static_cast<int32_t>(q >> 22)};
}

// Per section (position_rows x head_cols), the factor that turns the section's position into the column's rotation phase in
// units of pi: -(theta / ff) * yarn / pi for the first member of a pair, + for the second, 0 outside the window and in
// other sections. theta is ggml-cpu's theta_scale raised to the pair's frequency exponent in double. The sign stands in for
// the -sin of the first member, so the kernel computes x * cos + partner * sin for every column alike.
inline std::vector<double> ggml_metalium_rope_phase_factors(
        const ggml_metalium_rope_params & p, const ggml_metalium_rope_lowering & l, const float * factors)
{
    std::vector<double> rows(static_cast<size_t>(l.position_rows) * l.head_cols, 0.0);
    const int64_t pairs = ggml_metalium_rope_pairs(p);
    if (pairs == 0) {
        return rows;   // n_dims 0: no column rotates; nothing below is defined for it (the probe's freq_base is 0)
    }
    float corr_dims[2];
    ggml_rope_yarn_corr_dims(p.n_dims, p.n_ctx_orig, p.freq_base, p.beta_fast, p.beta_slow, corr_dims);
    const double theta_scale = powf(p.freq_base, -2.0f / static_cast<float>(p.n_dims));
    const bool multi = ggml_metalium_rope_multi_section(p.mode);
    const bool interleaved = p.mode == GGML_ROPE_TYPE_IMROPE;
    const bool independent_sections = p.mode == GGML_ROPE_TYPE_VISION;
    const int32_t sec_h = p.sections[0];
    const int32_t sec_w = sec_h + p.sections[1];
    const int32_t sec_e = sec_w + p.sections[2];
    const int32_t sect_dims = sec_e + p.sections[3];
    // The frequency each section runs from: ggml_mrope_cache_init's theta_t / theta_h / theta_w / theta_e over a
    // position of 1, all advanced every pair and, with independent sections, reset where a section starts.
    std::array<double, GGML_MROPE_SECTIONS> power{1.0, 1.0, 1.0, 1.0};
    for (int64_t i = 0; i < pairs; ++i) {
        int section = 0;
        if (multi) {
            const int32_t sector = static_cast<int32_t>(i % sect_dims);
            if (independent_sections) {
                if (sector == 0) {
                    power[0] = 1.0;
                } else if (sector == sec_h) {
                    power[1] = 1.0;
                } else if (sector == sec_w) {
                    power[2] = 1.0;
                } else if (sector == sec_e) {
                    power[3] = 1.0;
                }
            }
            if (interleaved) {
                section = sector % 3 == 1 && sector < 3 * p.sections[1] ? 1
                        : sector % 3 == 2 && sector < 3 * p.sections[2] ? 2
                        : sector % 3 == 0 && sector < 3 * p.sections[0] ? 0 : 3;
            } else {
                section = sector >= sec_h && sector < sec_w ? 1 : sector >= sec_w && sector < sec_e ? 2 : sector >= sec_e ? 3 : 0;
            }
        }
        const double theta_extrap = power[section] / (factors != nullptr ? factors[i] : 1.0f);
        const double theta_interp = p.freq_scale * theta_extrap;
        double theta = theta_interp;
        if (p.ext_factor != 0.0f) {
            const float y = (static_cast<float>(i) - corr_dims[0]) / std::max(0.001f, corr_dims[1] - corr_dims[0]);
            const float mix = (1.0f - std::min(1.0f, std::max(0.0f, y))) * p.ext_factor;
            theta = theta_interp * (1.0 - mix) + theta_extrap * mix;
        }
        const double phase = theta / M_PI;
        const uint32_t first = l.pairing == ggml_metalium_rope_pairing::adjacent
            ? l.window_begin + 2 * static_cast<uint32_t>(i) : l.window_begin + static_cast<uint32_t>(i);
        rows[static_cast<size_t>(section) * l.head_cols + first] = -phase;
        rows[static_cast<size_t>(section) * l.head_cols + ggml_metalium_rope_partner(l, first)] = phase;
        for (double & e : power) {
            e *= theta_scale;
        }
    }
    return rows;
}

// The coefficient rows of the table (GGML_METALIUM_ROPE_SECTION_ROWS * position_rows x head_cols): row 4 s + k holds, per
// column, section s's phase factor C scaled by 2^(11 k) and reduced mod 2 to [-1, 1]. A position split into its terms
// turns them into c * C + b * 2^11 C + a * 2^22 C, which is position * C mod 2 and at most 4608 in magnitude.
inline std::vector<float> ggml_metalium_rope_coefficients(
        const ggml_metalium_rope_params & p, const ggml_metalium_rope_lowering & l, const float * factors)
{
    const std::vector<double> phase = ggml_metalium_rope_phase_factors(p, l, factors);
    std::vector<float> rows(static_cast<size_t>(GGML_METALIUM_ROPE_SECTION_ROWS) * l.position_rows * l.head_cols, 0.0f);
    for (uint32_t s = 0; s < l.position_rows; ++s) {
        for (uint32_t j = 0; j < l.head_cols; ++j) {
            double scaled = phase[static_cast<size_t>(s) * l.head_cols + j];
            for (uint32_t k = 0; k < GGML_METALIUM_ROPE_TERMS; ++k) {
                const size_t row = static_cast<size_t>(GGML_METALIUM_ROPE_SECTION_ROWS) * s + k;
                rows[row * l.head_cols + j] = static_cast<float>(scaled - 2.0 * std::nearbyint(scaled / 2.0));
                scaled *= 2048.0;
            }
        }
    }
    return rows;
}

// FNV-1a over the factor bits: the part of a table's identity its parameters do not carry.
inline uint64_t ggml_metalium_rope_factors_hash(const float * factors, size_t count)
{
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, factors + i, sizeof(bits));
        for (int byte = 0; byte < 4; ++byte) {
            hash = (hash ^ ((bits >> (8 * byte)) & 0xffu)) * 1099511628211ull;
        }
    }
    return hash;
}

// A table's identity: every parameter the rows and the plan depend on, and the factor values.
using ggml_metalium_rope_table_key = std::array<uint32_t, 18>;

inline ggml_metalium_rope_table_key ggml_metalium_rope_table_key_of(const ggml_metalium_rope_params & p, uint64_t factors_hash)
{
    ggml_metalium_rope_table_key key{};
    const float floats[6] = {p.freq_base, p.freq_scale, p.ext_factor, p.attn_factor, p.beta_fast, p.beta_slow};
    key[0] = static_cast<uint32_t>(p.mode);
    key[1] = static_cast<uint32_t>(p.n_dims);
    key[2] = static_cast<uint32_t>(p.n_offs);
    key[3] = static_cast<uint32_t>(p.n_ctx_orig);
    for (int s = 0; s < GGML_MROPE_SECTIONS; ++s) {
        key[4 + s] = static_cast<uint32_t>(p.sections[s]);
    }
    std::memcpy(key.data() + 8, floats, sizeof(floats));
    key[14] = static_cast<uint32_t>(p.head_dim);
    key[15] = static_cast<uint32_t>(p.factor_width);
    key[16] = static_cast<uint32_t>(factors_hash);
    key[17] = static_cast<uint32_t>(factors_hash >> 32);
    return key;
}
