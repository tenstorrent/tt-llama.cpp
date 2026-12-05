// SPDX-License-Identifier: MIT

#pragma once

// The packed expert weights ttnn::experimental::moe_compute reads (its W0/W1 and W2 tensors), as a map from each packed
// tile to the expert-stack tile it holds. The packing only moves whole BFLOAT4_B tiles (and adds bias and zero tiles),
// so the packed weights are built from the stacks' tile bytes on the host, bit for bit. The layout is the one
// ttnn::experimental::prepare_w0_w1_tensor_for_moe_compute / prepare_w2_tensor_for_moe_compute and their bias variants
// produce at one layer (moe_compute_utils.cpp), from the ring geometry of moe_ring_common.h (mirrored below; the device
// side checks the mirror against the op's helpers before it packs). Pure C++: the no-device test builds it.

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace ggml_metalium_moe_ring {

constexpr uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

constexpr uint32_t default_tiles_per_txn = 14;
constexpr uint32_t alt_tiles_per_txn = 20;
constexpr uint32_t block_tiles_w = 4;
constexpr uint32_t half_block_tiles_w = 2;
constexpr uint32_t txns_per_block = 2;

constexpr bool is_big(uint32_t core, uint32_t n_big, uint32_t cores) { return n_big > 0 && (core * n_big) % cores < n_big; }

constexpr uint32_t shard_tiles(uint32_t tiles, uint32_t core, uint32_t cores) {
    return tiles / cores + (is_big(core, tiles % cores, cores) ? 1u : 0u);
}

constexpr uint32_t w2_shard_tiles(uint32_t ht, uint32_t core, uint32_t nt, uint32_t cores) {
    if (nt % cores + ht % cores == cores) {
        return is_big(core, nt % cores, cores) ? ht / cores : ht / cores + 1u;
    }
    return shard_tiles(ht, core, cores);
}

constexpr uint32_t even_stride(uint32_t tiles) {
    const uint32_t even = (tiles + 1) & ~1u;
    return even < block_tiles_w ? block_tiles_w : even;
}

constexpr bool compact(uint32_t nt, uint32_t cores) {
    const uint32_t max_cols = div_up(nt, cores);
    return max_cols < even_stride(max_cols);
}

constexpr uint32_t stored_cols(uint32_t nt, uint32_t core, uint32_t cores) {
    return compact(nt, cores) ? shard_tiles(nt, core, cores) : even_stride(div_up(nt, cores));
}

constexpr uint32_t block_tiles_h(uint32_t tiles_per_txn) { return txns_per_block * tiles_per_txn / block_tiles_w; }
constexpr uint32_t half_block_tiles_h(uint32_t tiles_per_txn) { return txns_per_block * tiles_per_txn / half_block_tiles_w; }

constexpr uint32_t tiles_per_txn_for_shape(uint32_t ht, uint32_t nt, bool bias, uint32_t cores) {
    return ht == 80 && nt == 20 && !bias && cores == 8 ? alt_tiles_per_txn : default_tiles_per_txn;
}

constexpr bool w2_last_iter_half(uint32_t ht, uint32_t cores, uint32_t tiles_per_txn) {
    const uint32_t last = div_up(ht, cores) % block_tiles_w;
    return tiles_per_txn != default_tiles_per_txn && last != 0 && last <= half_block_tiles_w;
}

} // namespace ggml_metalium_moe_ring

// One layer's moe_compute weights: H = 32 hidden_tiles, ff = 32 ff_tiles, E experts, the op's matmul ring (one core a
// DRAM bank) and the DRAM banks the packed tensors are sharded over.
struct ggml_metalium_moe_pack_shape {
    uint32_t hidden_tiles = 0;
    uint32_t ff_tiles     = 0;
    uint32_t experts      = 0;
    uint32_t ring         = 0;
    uint32_t banks        = 0;
    bool bias             = false;
};

// Where a packed tile comes from: a tile of an expert stack, an expert's bias tile (row 0 the bias of 32 output
// columns, the other rows zero), or zero.
enum class ggml_metalium_moe_pack_source : uint8_t {
    zero,
    gate,        // W0: the gate stack [E, H, ff] (or the gate half of a fused gate_up stack)
    up,          // W1
    gate_bias,
    up_bias,
    down,        // W2: the down stack [E, ff, H]
    down_bias,
};

struct ggml_metalium_moe_pack_tile {
    ggml_metalium_moe_pack_source source = ggml_metalium_moe_pack_source::zero;
    uint32_t expert = 0;
    uint32_t row    = 0;   // the stack's K tile (gate/up: H tiles, down: ff tiles); 0 for a bias tile
    uint32_t col    = 0;   // the stack's N tile (gate/up: ff tiles, down: H tiles)
};

// The geometry both packed tensors derive from (moe_ring_common.h MoeRingConfig at one layer).
struct ggml_metalium_moe_pack_plan {
    ggml_metalium_moe_pack_shape shape;
    uint32_t tiles_per_txn = 0;
    uint32_t block_h       = 0;
    uint32_t half_block_h  = 0;
    // W0/W1: K tiles stored (H tiles, plus the bias row), the per-core columns, the blocks of a full and a half
    // block-column, an expert's stream of blocks cut into `banks` equal pieces
    uint32_t w0w1_k        = 0;
    std::vector<uint32_t> own_cols;     // shard_tiles(ff, c): the gate/up columns core c computes
    std::vector<uint32_t> stored_cols;  // its own columns, or the uniform stride (zero columns after its own)
    uint32_t blocks_per_col      = 0;
    uint32_t blocks_per_half_col = 0;
    uint32_t expert_blocks       = 0;
    uint32_t bank_blocks         = 0;
    bool w0w1_uniform            = false;
    // W2: K tiles stored (ff tiles, plus the bias row), the per-core output columns, the a2a groups a core walks
    uint32_t w2_k         = 0;
    std::vector<uint32_t> w2_cols;      // w2_shard_tiles(H, c, ff)
    uint32_t w2_groups    = 0;
    bool w2_half          = false;
    uint32_t w2_full_rows = 0;          // tile rows of a full group
    uint32_t w2_half_rows = 0;          // tile rows of a half group (its two columns two K rows a stored row)
    uint32_t w2_core_rows = 0;          // tile rows a core holds per expert

    uint32_t bank_rows() const { return bank_blocks * block_h; }
    // packed tiles of each tensor (4 tiles a stored row)
    uint64_t w0w1_tiles() const { return 4ull * shape.banks * shape.experts * bank_rows(); }
    uint64_t w2_tiles() const { return 4ull * shape.ring * shape.experts * w2_core_rows; }
    // the 6-D shapes the op validates, as prepare_* leaves them
    std::array<uint32_t, 6> w0w1_dims() const {
        if (w0w1_uniform) {
            return {shape.ring, 1, shape.experts, stored_cols.front() / 2, blocks_per_col * block_h * 32, 128};
        }
        return {shape.banks, 1, shape.experts, bank_blocks, block_h * 32, 128};
    }
    std::array<uint32_t, 6> w2_dims() const {
        if (!w2_half) {
            return {shape.ring, 1, shape.experts, w2_groups, w2_full_rows * 32, 128};
        }
        return {shape.ring, 1, shape.experts, w2_core_rows / block_h, block_h * 32, 128};
    }
};

// The plan of a layer, or nullopt-like empty plan (ring 0) where the op's layout does not hold the shape: ff with fewer
// tiles than ring cores, a ring core with no W2 columns of a whole group.
inline ggml_metalium_moe_pack_plan ggml_metalium_moe_pack_plan_of(const ggml_metalium_moe_pack_shape & shape)
{
    namespace ring = ggml_metalium_moe_ring;
    ggml_metalium_moe_pack_plan plan;
    const uint32_t n = shape.ring, ht = shape.hidden_tiles, nt = shape.ff_tiles;
    if (n == 0 || shape.banks == 0 || ht == 0 || nt < n || shape.experts == 0) {
        return plan;
    }
    plan.shape = shape;
    plan.tiles_per_txn = ring::tiles_per_txn_for_shape(ht, nt, shape.bias, n);
    plan.block_h = ring::block_tiles_h(plan.tiles_per_txn);
    plan.half_block_h = ring::half_block_tiles_h(plan.tiles_per_txn);

    plan.w0w1_k = shape.bias ? ht + 1 : ht;
    plan.blocks_per_col = ring::div_up(plan.w0w1_k, plan.block_h);
    plan.blocks_per_half_col = ring::div_up(plan.w0w1_k, plan.half_block_h);
    bool same = true;
    for (uint32_t c = 0; c < n; ++c) {
        plan.own_cols.push_back(ring::shard_tiles(nt, c, n));
        plan.stored_cols.push_back(ring::stored_cols(nt, c, n));
        plan.expert_blocks += (plan.stored_cols.back() / 2) * plan.blocks_per_col + (plan.stored_cols.back() % 2) * plan.blocks_per_half_col;
        same = same && plan.stored_cols.back() == plan.stored_cols.front();
    }
    plan.bank_blocks = ring::div_up(plan.expert_blocks, shape.banks);
    plan.w0w1_uniform = plan.tiles_per_txn == ring::default_tiles_per_txn && shape.banks == n && plan.stored_cols.front() % 2 == 0 && same;

    plan.w2_k = shape.bias ? nt + 1 : nt;
    plan.w2_groups = ring::div_up(ring::div_up(ht, n), ring::block_tiles_w);
    for (uint32_t c = 0; c < n; ++c) {
        plan.w2_cols.push_back(ring::w2_shard_tiles(ht, c, nt, n));
        if (plan.w2_cols.back() + ring::block_tiles_w < plan.w2_groups * ring::block_tiles_w ||
            plan.w2_cols.back() > plan.w2_groups * ring::block_tiles_w) {
            return ggml_metalium_moe_pack_plan{};
        }
    }
    plan.w2_half = ring::w2_last_iter_half(ht, n, plan.tiles_per_txn);
    plan.w2_full_rows = ring::div_up(plan.w2_k, plan.block_h) * plan.block_h;
    plan.w2_half_rows = ring::div_up(plan.w2_k, plan.half_block_h) * plan.half_block_h;
    plan.w2_core_rows = (plan.w2_groups - (plan.w2_half ? 1 : 0)) * plan.w2_full_rows + (plan.w2_half ? plan.w2_half_rows / 2 : 0);
    return plan;
}

// Every W0/W1 tile, in packed page order (row-major over the 6-D tensor: 4 tiles a stored row), to f(page, tile).
// Per expert the ring cores' columns back to back: each pair of columns c, c + 1 as blocks of stored rows
// (W0 k c, W1 k c, W0 k c+1, W1 k c+1) over K padded to whole blocks, an odd last column as a half block-column whose
// stored row j holds K rows 2j and 2j + 1 (W0 2j c, W1 2j c, W0 2j+1 c, W1 2j+1 c); the stream zero-padded to `banks`
// equal pieces, piece b of every expert in bank b.
template <typename F>
void ggml_metalium_moe_pack_w0w1_each(const ggml_metalium_moe_pack_plan & plan, F && f)
{
    using src = ggml_metalium_moe_pack_source;
    const uint32_t ht = plan.shape.hidden_tiles, n = plan.shape.ring, experts = plan.shape.experts;
    const uint32_t stream_rows = plan.shape.banks * plan.bank_rows();
    // the tile of expert e at K tile k, gate/up column `col` of core c (local column `local`)
    const auto tile = [&](bool up, uint32_t e, uint32_t k, uint32_t col, uint32_t local, uint32_t c) {
        ggml_metalium_moe_pack_tile t;
        if (local >= plan.own_cols[c] || k >= plan.w0w1_k) {
            return t;
        }
        t.expert = e;
        t.col = col;
        if (k == ht) {
            t.source = up ? src::up_bias : src::gate_bias;
            return t;
        }
        t.source = up ? src::up : src::gate;
        t.row = k;
        return t;
    };
    // one expert's stream rows, each with its 4 tiles
    std::vector<std::array<ggml_metalium_moe_pack_tile, 4>> stream(stream_rows);
    for (uint32_t e = 0; e < experts; ++e) {
        uint32_t row = 0, start = 0;
        for (uint32_t c = 0; c < n; ++c) {
            const uint32_t pairs = plan.stored_cols[c] / 2;
            for (uint32_t p = 0; p < pairs; ++p) {
                for (uint32_t k = 0; k < plan.blocks_per_col * plan.block_h; ++k, ++row) {
                    for (uint32_t j = 0; j < 2; ++j) {
                        const uint32_t local = 2 * p + j;
                        stream[row][2 * j] = tile(false, e, k, start + local, local, c);
                        stream[row][2 * j + 1] = tile(true, e, k, start + local, local, c);
                    }
                }
            }
            if (plan.stored_cols[c] % 2 != 0) {
                const uint32_t local = 2 * pairs;
                for (uint32_t r = 0; r < plan.blocks_per_half_col * plan.half_block_h / 2; ++r, ++row) {
                    for (uint32_t j = 0; j < 2; ++j) {
                        stream[row][2 * j] = tile(false, e, 2 * r + j, start + local, local, c);
                        stream[row][2 * j + 1] = tile(true, e, 2 * r + j, start + local, local, c);
                    }
                }
            }
            start += plan.own_cols[c];
        }
        for (; row < stream_rows; ++row) {
            stream[row] = {};
        }
        // piece b of this expert's stream goes to bank b, after the earlier experts' pieces there
        for (uint32_t b = 0; b < plan.shape.banks; ++b) {
            for (uint32_t r = 0; r < plan.bank_rows(); ++r) {
                const uint64_t packed_row = (static_cast<uint64_t>(b) * experts + e) * plan.bank_rows() + r;
                for (uint32_t j = 0; j < 4; ++j) {
                    f(packed_row * 4 + j, stream[b * plan.bank_rows() + r][j]);
                }
            }
        }
    }
}

// The order of the ff tiles in ring core c's W2 rows: the cores' gate/up column chunks, chunk order rotated a step per
// core ([0, n-1, n-2, .., 1] for core 0, rotated right by c).
inline std::vector<uint32_t> ggml_metalium_moe_pack_w2_rows(const ggml_metalium_moe_pack_plan & plan, uint32_t c)
{
    const uint32_t n = plan.shape.ring;
    std::vector<uint32_t> first(n + 1, 0);
    for (uint32_t i = 0; i < n; ++i) {
        first[i + 1] = first[i] + plan.own_cols[i];
    }
    std::vector<uint32_t> base(n);
    for (uint32_t i = 0; i < n; ++i) {
        base[i] = i == 0 ? 0 : n - i;
    }
    std::vector<uint32_t> rows;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t chunk = base[(i + n - c % n) % n];
        for (uint32_t k = first[chunk]; k < first[chunk + 1]; ++k) {
            rows.push_back(k);
        }
    }
    return rows;
}

// Every W2 tile, in packed page order, to f(page, tile). Per ring core and expert, its output columns (H tiles from its
// offset, zero-padded to whole 4-wide groups) group by group, each over its rows in the core's rotated ff order and,
// with a bias, the bias row last, padded to whole blocks; a half last group (20-tile transactions) keeps its 2 columns,
// two K rows a stored row.
template <typename F>
void ggml_metalium_moe_pack_w2_each(const ggml_metalium_moe_pack_plan & plan, F && f)
{
    using src = ggml_metalium_moe_pack_source;
    const uint32_t nt = plan.shape.ff_tiles, n = plan.shape.ring, experts = plan.shape.experts;
    uint32_t start = 0;
    for (uint32_t c = 0; c < n; ++c) {
        const std::vector<uint32_t> order = ggml_metalium_moe_pack_w2_rows(plan, c);
        // core c's tile at stored K row k of its group g, column j of the group
        const auto tile = [&](uint32_t e, uint32_t k, uint32_t g, uint32_t j) {
            ggml_metalium_moe_pack_tile t;
            const uint32_t local = g * 4 + j;
            if (local >= plan.w2_cols[c] || k >= plan.w2_k) {
                return t;
            }
            t.expert = e;
            t.col = start + local;
            if (k == nt) {
                t.source = src::down_bias;
                return t;
            }
            t.source = src::down;
            t.row = order[k];
            return t;
        };
        for (uint32_t e = 0; e < experts; ++e) {
            uint64_t row = (static_cast<uint64_t>(c) * experts + e) * plan.w2_core_rows;
            const uint32_t full = plan.w2_groups - (plan.w2_half ? 1 : 0);
            for (uint32_t g = 0; g < full; ++g) {
                for (uint32_t k = 0; k < plan.w2_full_rows; ++k, ++row) {
                    for (uint32_t j = 0; j < 4; ++j) {
                        f(row * 4 + j, tile(e, k, g, j));
                    }
                }
            }
            if (plan.w2_half) {
                for (uint32_t r = 0; r < plan.w2_half_rows / 2; ++r, ++row) {
                    for (uint32_t j = 0; j < 4; ++j) {
                        f(row * 4 + j, tile(e, 2 * r + j / 2, plan.w2_groups - 1, j % 2));
                    }
                }
            }
        }
        start += plan.w2_cols[c];
    }
}
