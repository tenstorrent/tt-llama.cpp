// SPDX-License-Identifier: MIT

#pragma once

// The prefill matmul planner: ttnn's 2D multicast program configs for a matmul of two or more tile rows, enumerated over
// every weight store a prefill can read (interleaved DRAM, the DRAM-sharded decode store in place by bank or by page, or that
// store through a transient interleaved copy), filtered by L1 fit and destination capacity, and ranked by a cost model:
// per core, max(math, operand reads, multicast) per K block, plus per-block and per-op overheads, with coefficients fitted on
// device (tests/metalium/cpp/test-metalium-matmul-sweep.cpp). Host-only: no ttnn types.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <tuple>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// The interleaved factory's small buffers (the bias, the padding CB) and the CB alignment: kept free of the plan's buffers.
constexpr uint32_t GGML_METALIUM_MATMUL_INTERLEAVED_MARGIN = 64 * 1024;

enum class ggml_metalium_matmul_read : uint8_t {
    interleaved,   // interleaved weight, the whole grid
    sharded,       // the DRAM-sharded store in place: one column of cores a bank shard, out_block_w = the shard width
    sharded_copy,  // the DRAM-sharded store copied back to the interleaved order, then the interleaved program
    sharded_view,  // the DRAM-sharded store in place, read a page at a time (an ND-sharded view): the interleaved program's plans
};

inline const char * ggml_metalium_matmul_read_name(ggml_metalium_matmul_read read)
{
    switch (read) {
        case ggml_metalium_matmul_read::interleaved:  return "interleaved";
        case ggml_metalium_matmul_read::sharded:      return "sharded";
        case ggml_metalium_matmul_read::sharded_copy: return "sharded_copy";
        case ggml_metalium_matmul_read::sharded_view: return "sharded_view";
    }
    return "?";
}

struct ggml_metalium_matmul_problem {
    uint32_t m_tiles = 0;
    uint32_t k_tiles = 0;
    uint32_t n_tiles = 0;
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;
    uint32_t shard_tiles = 0;        // the DRAM-sharded store's shard width in tiles; 0 for an interleaved weight
    uint32_t act_tile_bytes = 0;
    uint32_t weight_tile_bytes = 0;
    uint32_t out_tile_bytes = 0;
    bool fp32_output = false;
    bool fp32_dest_acc = false;
    bool packer_l1_acc = false;
    uint32_t fidelity_phases = 1;    // LoFi 1, HiFi2 2, HiFi3 3, HiFi4 4
    uint32_t l1_budget = 0;          // L1 bytes free above the live buffers (ggml_metalium_l1_budget_above_tenants)
    uint32_t required_k_block = 0;   // nonzero: only this in0_block_w (keeps the accumulation order of another plan)
};

struct ggml_metalium_matmul_candidate {
    ggml_metalium_matmul_read read = ggml_metalium_matmul_read::interleaved;
    uint32_t columns = 0;
    uint32_t rows = 0;
    uint32_t per_core_M = 0;
    uint32_t per_core_N = 0;
    uint32_t out_block_h = 0;
    uint32_t out_block_w = 0;
    uint32_t in0_block_w = 0;
    uint32_t out_subblock_h = 0;
    uint32_t out_subblock_w = 0;
    double cost_us = 0;      // the model's estimate
    double math_us = 0;      // its parts, per core (before the max over parts per K block)
    double read_us = 0;
    double mcast_us = 0;
    double dram_us = 0;
    double copy_us = 0;
};

// Coefficients in cycles of the core clock, bytes per cycle, or microseconds (*_us).
struct ggml_metalium_matmul_cost_model {
    double clock_mhz;
    double tile_cycles;          // one 32x32x32 tile product at LoFi; each fidelity phase adds as much again
    double unpack_cycles;        // per operand tile unpacked into a source register, fixed part
    double unpack_cycles_per_kb; // and per KiB of the tile
    double pack_cycles;          // per output tile packed out of the destination, fixed part
    double pack_cycles_per_kb;   // and per KiB of the packed tile
    double reload_factor;        // a partial reloaded between K blocks (no packer L1 accumulation), relative to a pack
    double subblock_cycles;      // per subblock per K block (destination acquire, release)
    double k_block_cycles;       // per K block (circular-buffer handshakes, semaphores)
    double out_block_cycles;     // per output block (the writer's turn)
    double core_read_bpc;        // one sender core's DRAM read rate
    double mcast_bpc;            // one multicast's rate
    double mcast_cycles;         // per multicast, fixed
    double dram_bpc;             // the chip's DRAM rate
    double bank_bpc;             // one bank's rate (the sharded reader reads its own bank)
    double op_us;                // per program
    double copy_bpc;             // the store's transient copy, bytes read + written per cycle
    double copy_us;              // per copy, fixed
    double fixed_margin;         // a pick replaces the fixed rules' plan only where its estimate x (1 + margin) is below that plan's
    double interleaved_margin;   // the same over an interleaved weight (not the store's copy, which the store decides)
};

// Fitted on a p150b (11x10 die) by the calibration sweep (tests/metalium/cpp/test-metalium-matmul-sweep.cpp), in cycles at the nominal
// clock. The margin is the smallest that keeps every swept matmul over a DRAM-sharded store at or better than the fixed
// plan. Over an interleaved weight the model misses by more than any margin that keeps the store's gains, so there the
// fixed rules' plan stays.
inline constexpr ggml_metalium_matmul_cost_model ggml_metalium_matmul_cost_model_blackhole()
{
    return {1350.0, 15.8215, 6.21868, 10.6921, 10.9102, 6.52101, 0.998917, 19.4509, 234.428, 405.07, 10.862, 31.5261, 197.639,
            136.612, 39.6326, 8.12271, 184.814, 8.82518, 0.20, 1e9};
}

inline constexpr ggml_metalium_matmul_cost_model ggml_metalium_matmul_cost_model_wormhole()
{
    return {1000.0, 16.0, 8.0, 16.0, 16.0, 16.0, 1.0, 24.0, 300.0, 400.0, 32.0, 32.0, 200.0, 250.0, 22.0, 8.0, 200.0, 8.0, 0.20, 1e9};
}

// "name=value,name=value" over the model's fields (GGML_METALIUM_MATMUL_MODEL_COEFFS); false on an unknown name or a bad value.
inline bool ggml_metalium_matmul_cost_model_parse(const char * text, ggml_metalium_matmul_cost_model * model)
{
    if (text == nullptr) {
        return true;
    }
    struct field { const char * name; double ggml_metalium_matmul_cost_model::*member; };
    static constexpr field fields[] = {
        {"clock_mhz", &ggml_metalium_matmul_cost_model::clock_mhz},
        {"tile_cycles", &ggml_metalium_matmul_cost_model::tile_cycles},
        {"unpack_cycles", &ggml_metalium_matmul_cost_model::unpack_cycles},
        {"unpack_cycles_per_kb", &ggml_metalium_matmul_cost_model::unpack_cycles_per_kb},
        {"pack_cycles", &ggml_metalium_matmul_cost_model::pack_cycles},
        {"pack_cycles_per_kb", &ggml_metalium_matmul_cost_model::pack_cycles_per_kb},
        {"reload_factor", &ggml_metalium_matmul_cost_model::reload_factor},
        {"subblock_cycles", &ggml_metalium_matmul_cost_model::subblock_cycles},
        {"k_block_cycles", &ggml_metalium_matmul_cost_model::k_block_cycles},
        {"out_block_cycles", &ggml_metalium_matmul_cost_model::out_block_cycles},
        {"core_read_bpc", &ggml_metalium_matmul_cost_model::core_read_bpc},
        {"mcast_bpc", &ggml_metalium_matmul_cost_model::mcast_bpc},
        {"mcast_cycles", &ggml_metalium_matmul_cost_model::mcast_cycles},
        {"dram_bpc", &ggml_metalium_matmul_cost_model::dram_bpc},
        {"bank_bpc", &ggml_metalium_matmul_cost_model::bank_bpc},
        {"op_us", &ggml_metalium_matmul_cost_model::op_us},
        {"copy_bpc", &ggml_metalium_matmul_cost_model::copy_bpc},
        {"copy_us", &ggml_metalium_matmul_cost_model::copy_us},
        {"fixed_margin", &ggml_metalium_matmul_cost_model::fixed_margin},
        {"interleaved_margin", &ggml_metalium_matmul_cost_model::interleaved_margin},
    };
    ggml_metalium_matmul_cost_model out = *model;
    std::string_view rest(text);
    while (!rest.empty()) {
        const size_t comma = rest.find(',');
        const std::string_view item = rest.substr(0, comma);
        rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
        if (item.empty()) {
            continue;
        }
        const size_t eq = item.find('=');
        if (eq == std::string_view::npos) {
            return false;
        }
        const std::string_view name = item.substr(0, eq);
        const std::string value(item.substr(eq + 1));
        char * end = nullptr;
        const double v = std::strtod(value.c_str(), &end);
        if (value.empty() || end != value.c_str() + value.size() || !(v > 0)) {
            return false;
        }
        bool found = false;
        for (const field & f : fields) {
            if (name == f.name) {
                out.*(f.member) = v;
                found = true;
            }
        }
        if (!found) {
            return false;
        }
    }
    *model = out;
    return true;
}

// The 2D factory's circular buffers at one output block (as ggml_metalium_matmul_2d_cb_bytes in compute-policy.hpp).
inline uint64_t ggml_metalium_matmul_plan_cb_bytes(const ggml_metalium_matmul_problem & p, uint32_t h, uint32_t w, uint32_t kw)
{
    const uint64_t interm_tile_bytes = p.fp32_dest_acc && !p.fp32_output ? 4096 : 0;
    return 2ull * h * kw * p.act_tile_bytes + 2ull * kw * w * p.weight_tile_bytes + (uint64_t) h * w * (p.out_tile_bytes + interm_tile_bytes);
}

// The model's time of one candidate (fills its cost fields). Per core: each output block streams K / kw blocks; a K block
// takes the longest of its math (unpack-bound or product-bound per subblock, plus packing the partials out and, without
// packer L1 accumulation, back in), its two operand reads and multicasts, and the chip's DRAM share, plus a fixed
// handshake; each output block adds the writer's turn.
inline void ggml_metalium_matmul_plan_cost(const ggml_metalium_matmul_problem & p, const ggml_metalium_matmul_cost_model & m,
                                           ggml_metalium_matmul_candidate & c)
{
    const double kb = 1.0 / 1024.0;
    const uint32_t h = c.out_block_h, w = c.out_block_w, kw = c.in0_block_w, sh = c.out_subblock_h, sw = c.out_subblock_w;
    const uint32_t k_blocks = p.k_tiles / kw;
    const uint32_t blocks = (c.per_core_M / h) * (c.per_core_N / w);
    const double unpack_act = m.unpack_cycles + m.unpack_cycles_per_kb * p.act_tile_bytes * kb;
    const double unpack_wt = m.unpack_cycles + m.unpack_cycles_per_kb * p.weight_tile_bytes * kb;
    const double product = m.tile_cycles * std::max<uint32_t>(p.fidelity_phases, 1);
    const double per_subblock_k = std::max(sh * sw * product, sh * unpack_act + sw * unpack_wt);
    const double subblocks = (double) (h / sh) * (w / sw);
    const uint32_t partial_bytes = p.fp32_dest_acc ? 4096 : p.out_tile_bytes;
    const double pack = m.pack_cycles + m.pack_cycles_per_kb * partial_bytes * kb;
    const double spill = k_blocks > 1 ? h * w * pack * (p.packer_l1_acc ? 1.0 : 1.0 + m.reload_factor) : 0.0;
    const double math = subblocks * (kw * per_subblock_k + m.subblock_cycles) + spill;
    const double in0_bytes = (double) h * kw * p.act_tile_bytes, in1_bytes = (double) kw * w * p.weight_tile_bytes;
    const bool sharded = c.read == ggml_metalium_matmul_read::sharded;
    const double in1_read = in1_bytes / (sharded ? m.bank_bpc : m.core_read_bpc);
    const double read = std::max(in0_bytes / m.core_read_bpc, in1_read);
    const double mcast = std::max(in0_bytes / m.mcast_bpc, in1_bytes / m.mcast_bpc) + m.mcast_cycles;
    const double dram = (c.rows * in0_bytes + c.columns * in1_bytes) / m.dram_bpc;
    const double k_step = std::max({math, read, mcast, dram}) + m.k_block_cycles;
    const double out_block = (double) h * w * p.out_tile_bytes / m.core_read_bpc + m.out_block_cycles;
    const double cycles = blocks * (k_blocks * k_step + out_block);
    const double per_us = 1.0 / m.clock_mhz;
    const double weight_bytes = (double) p.k_tiles * p.n_tiles * p.weight_tile_bytes;
    c.math_us = blocks * k_blocks * math * per_us;
    c.read_us = blocks * k_blocks * read * per_us;
    c.mcast_us = blocks * k_blocks * mcast * per_us;
    c.dram_us = blocks * k_blocks * dram * per_us;
    c.copy_us = c.read == ggml_metalium_matmul_read::sharded_copy ? 2.0 * weight_bytes / m.copy_bpc * per_us + m.copy_us : 0.0;
    c.cost_us = cycles * per_us + m.op_us + c.copy_us;
}

// The subblock of an h x w output block: the shape of at most `dest` tiles dividing it that the model times fastest
// (ties: the larger area, then the taller).
inline std::pair<uint32_t, uint32_t> ggml_metalium_matmul_plan_subblock(const ggml_metalium_matmul_problem & p,
                                                                        const ggml_metalium_matmul_cost_model & m,
                                                                        uint32_t h, uint32_t w, uint32_t dest)
{
    const double kb = 1.0 / 1024.0;
    const double unpack_act = m.unpack_cycles + m.unpack_cycles_per_kb * p.act_tile_bytes * kb;
    const double unpack_wt = m.unpack_cycles + m.unpack_cycles_per_kb * p.weight_tile_bytes * kb;
    const double product = m.tile_cycles * std::max<uint32_t>(p.fidelity_phases, 1);
    std::pair<uint32_t, uint32_t> best{1, 1};
    double best_cost = 0;
    for (uint32_t sh = 1; sh <= std::min(h, dest); ++sh) {
        for (uint32_t sw = 1; sh * sw <= dest && sw <= w; ++sw) {
            if (h % sh != 0 || w % sw != 0) {
                continue;
            }
            const double cost = (double) (h / sh) * (w / sw) * (std::max(sh * sw * product, sh * unpack_act + sw * unpack_wt) + m.subblock_cycles);
            const uint32_t area = sh * sw, best_area = best.first * best.second;
            if (best_cost == 0 || cost < best_cost || (cost == best_cost && (area > best_area || (area == best_area && sh > best.first)))) {
                best = {sh, sw};
                best_cost = cost;
            }
        }
    }
    return best;
}

// Every candidate of `p` in the families `reads` allows, cheapest first (ties: the wider K block, the larger output block,
// more cores, then the field order). Empty when M is under two tile rows or nothing fits.
inline std::vector<ggml_metalium_matmul_candidate> ggml_metalium_matmul_plan_candidates(
    const ggml_metalium_matmul_problem & p, const ggml_metalium_matmul_cost_model & m,
    std::initializer_list<ggml_metalium_matmul_read> reads)
{
    std::vector<ggml_metalium_matmul_candidate> out;
    if (p.m_tiles < 2 || p.k_tiles == 0 || p.n_tiles == 0 || p.grid_x == 0 || p.grid_y == 0) {
        return out;
    }
    const uint32_t dest = p.fp32_dest_acc ? 4 : 8;
    std::vector<uint32_t> k_blocks;
    for (uint32_t kw = std::min(p.k_tiles, 16u); kw >= 1; --kw) {
        if (p.k_tiles % kw == 0 && (p.required_k_block == 0 || kw == p.required_k_block) && (kw >= 2 || p.k_tiles < 2)) {
            k_blocks.push_back(kw);
        }
    }
    // the distinct per-core extents of 1..grid lines: ceil(tiles / lines), each with the fewest lines that cover it
    const auto extents = [](uint32_t tiles, uint32_t lines) {
        std::vector<std::pair<uint32_t, uint32_t>> e;   // (per-core, lines used)
        for (uint32_t n = std::min(tiles, lines); n >= 1; --n) {
            const uint32_t per = (tiles + n - 1) / n;
            const uint32_t used = (tiles + per - 1) / per;
            if (e.empty() || e.back().first != per) {
                e.push_back({per, used});
            }
        }
        return e;
    };
    for (ggml_metalium_matmul_read read : reads) {
        const bool sharded = read == ggml_metalium_matmul_read::sharded;
        if ((read != ggml_metalium_matmul_read::interleaved) != (p.shard_tiles != 0)) {
            continue;
        }
        const uint32_t budget = sharded ? p.l1_budget
            : p.l1_budget > GGML_METALIUM_MATMUL_INTERLEAVED_MARGIN ? p.l1_budget - GGML_METALIUM_MATMUL_INTERLEAVED_MARGIN : 0u;
        std::vector<std::pair<uint32_t, uint32_t>> n_extents;
        if (sharded) {
            const uint32_t columns = (p.n_tiles + p.shard_tiles - 1) / p.shard_tiles;
            if (columns > p.grid_x) {
                continue;
            }
            n_extents.push_back({p.shard_tiles, columns});
        } else {
            n_extents = extents(p.n_tiles, p.grid_x);
        }
        for (const auto & [per_core_M, rows] : extents(p.m_tiles, p.grid_y)) {
            for (const auto & [per_core_N, columns] : n_extents) {
                for (uint32_t h = 1; h <= per_core_M; ++h) {
                    if (per_core_M % h != 0) {
                        continue;
                    }
                    for (uint32_t w = sharded ? per_core_N : 1; w <= per_core_N; ++w) {
                        if (per_core_N % w != 0) {
                            continue;
                        }
                        const auto [sh, sw] = ggml_metalium_matmul_plan_subblock(p, m, h, w, dest);
                        for (uint32_t kw : k_blocks) {
                            if (ggml_metalium_matmul_plan_cb_bytes(p, h, w, kw) > budget) {
                                continue;
                            }
                            ggml_metalium_matmul_candidate c;
                            c.read = read;
                            c.columns = columns;
                            c.rows = rows;
                            c.per_core_M = per_core_M;
                            c.per_core_N = per_core_N;
                            c.out_block_h = h;
                            c.out_block_w = w;
                            c.in0_block_w = kw;
                            c.out_subblock_h = sh;
                            c.out_subblock_w = sw;
                            ggml_metalium_matmul_plan_cost(p, m, c);
                            out.push_back(c);
                        }
                    }
                }
            }
        }
    }
    std::stable_sort(out.begin(), out.end(), [](const ggml_metalium_matmul_candidate & a, const ggml_metalium_matmul_candidate & b) {
        if (a.cost_us != b.cost_us) return a.cost_us < b.cost_us;
        if (a.in0_block_w != b.in0_block_w) return a.in0_block_w > b.in0_block_w;
        if (a.out_block_h * a.out_block_w != b.out_block_h * b.out_block_w) return a.out_block_h * a.out_block_w > b.out_block_h * b.out_block_w;
        if (a.columns * a.rows != b.columns * b.rows) return a.columns * a.rows > b.columns * b.rows;
        return std::make_tuple(a.read, a.per_core_M, a.per_core_N, a.out_block_h) < std::make_tuple(b.read, b.per_core_M, b.per_core_N, b.out_block_h);
    });
    return out;
}

// Whether the fixed rules read a DRAM-sharded store through its page view (the interleaved rule's plan) rather than in place:
// where no in-place plan fits, or where the in-place plan's output block is shorter than its rows a core, so each block
// re-reads the shards.
inline bool ggml_metalium_store_view_takes_fixed(bool in_place_fits, uint32_t in_place_out_block_h, uint32_t in_place_per_core_M)
{
    return !in_place_fits || in_place_out_block_h < in_place_per_core_M;
}

// Whether `pick` replaces the fixed rules' plan `fixed` (priced here by the same model): its estimate x (1 + fixed_margin)
// is below the fixed plan's. A pick the model cannot tell apart from the fixed plan keeps the fixed plan.
inline bool ggml_metalium_matmul_plan_beats_fixed(const ggml_metalium_matmul_problem & p, const ggml_metalium_matmul_cost_model & m,
                                                  const ggml_metalium_matmul_candidate & pick, ggml_metalium_matmul_candidate & fixed)
{
    ggml_metalium_matmul_plan_cost(p, m, fixed);
    return pick.cost_us * (1.0 + m.fixed_margin) < fixed.cost_us;
}

// The plan a site runs, from its candidates (cheapest first), its fixed rules' plan and, over a store, the fixed plan of the
// interleaved site that runs on the store's transient copy:
//   - a copy candidate counts only where `copy_fits`, priced as the copy plus the plan the interleaved site then runs (its
//     cheapest against `copy_fixed`, as below);
//   - the cheaper of the best in-place and the best copy candidate runs where it beats `fixed`.
// Without a fixed plan the cheapest candidate runs. nullopt: the fixed plan runs (or, without one, nothing fits).
inline std::optional<ggml_metalium_matmul_candidate> ggml_metalium_matmul_plan_choose(
    const ggml_metalium_matmul_problem & p, const ggml_metalium_matmul_cost_model & m,
    const std::vector<ggml_metalium_matmul_candidate> & candidates, std::optional<ggml_metalium_matmul_candidate> fixed,
    std::optional<ggml_metalium_matmul_candidate> copy_fixed, bool copy_fits)
{
    using read = ggml_metalium_matmul_read;
    std::optional<ggml_metalium_matmul_candidate> best, copy;
    for (const ggml_metalium_matmul_candidate & c : candidates) {
        if (c.read != read::sharded_copy && !best.has_value()) {
            best = c;
        } else if (c.read == read::sharded_copy && copy_fits && !copy.has_value()) {
            copy = c;
        }
    }
    if (copy.has_value() && copy_fixed.has_value()) {
        ggml_metalium_matmul_problem q = p;
        q.shard_tiles = 0;
        ggml_metalium_matmul_candidate top = *copy;
        top.read = read::interleaved;
        ggml_metalium_matmul_plan_cost(q, m, top);
        copy_fixed->read = read::interleaved;
        if (!ggml_metalium_matmul_plan_beats_fixed(q, m, top, *copy_fixed)) {
            copy = copy_fixed;
            copy->read = read::sharded_copy;
            ggml_metalium_matmul_plan_cost(p, m, *copy);
        }
    }
    if (copy.has_value() && (!best.has_value() || copy->cost_us < best->cost_us)) {
        best = copy;
    }
    if (fixed.has_value() && (!best.has_value() || !ggml_metalium_matmul_plan_beats_fixed(p, m, *best, *fixed))) {
        return std::nullopt;
    }
    return best;
}

// Whether the store's transient copy (the weight's tiles, interleaved) fits beside the matmul's output in a bank's largest
// free DRAM block: interleaved pages go round-robin over `banks`, each rounded up to `alignment`. The copy lives for one
// call, so it needs that room at the call only.
inline bool ggml_metalium_matmul_copy_fits(const ggml_metalium_matmul_problem & p, uint64_t banks, uint64_t alignment,
                                           uint64_t largest_free_block)
{
    const auto per_bank = [&](uint64_t pages, uint64_t page_bytes) {
        const uint64_t aligned = alignment == 0 ? page_bytes : (page_bytes + alignment - 1) / alignment * alignment;
        return (pages + banks - 1) / std::max<uint64_t>(banks, 1) * aligned;
    };
    return per_bank((uint64_t) p.k_tiles * p.n_tiles, p.weight_tile_bytes) + per_bank((uint64_t) p.m_tiles * p.n_tiles, p.out_tile_bytes) <=
        largest_free_block;
}

// Whether two plans give bitwise the same result: the same K block (every output tile's partial sums run in the same
// order whatever the grid, per-core extents, output block or subblock).
inline bool ggml_metalium_matmul_plan_same_numerics(uint32_t in0_block_w_a, uint32_t in0_block_w_b)
{
    return in0_block_w_a == in0_block_w_b;
}

// One line for logs and the sweep: family, grid, extents, blocks, subblock, K block and the model's parts.
inline std::string ggml_metalium_matmul_plan_describe(const ggml_metalium_matmul_candidate & c)
{
    char buf[320];
    std::snprintf(buf, sizeof(buf),
        "read=%s grid=%ux%u pcm=%u pcn=%u blk=%ux%u kw=%u sub=%ux%u est_us=%.1f math_us=%.1f read_us=%.1f mcast_us=%.1f "
        "dram_us=%.1f copy_us=%.1f",
        ggml_metalium_matmul_read_name(c.read), c.columns, c.rows, c.per_core_M, c.per_core_N, c.out_block_h, c.out_block_w,
        c.in0_block_w, c.out_subblock_h, c.out_subblock_w, c.cost_us, c.math_us, c.read_us, c.mcast_us, c.dram_us, c.copy_us);
    return buf;
}
