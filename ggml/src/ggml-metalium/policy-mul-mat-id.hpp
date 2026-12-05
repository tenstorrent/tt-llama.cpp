// SPDX-License-Identifier: MIT

#pragma once

#include "policy-matmul.hpp"

// The tallest A batch a sparse matmul call takes, in tiles (an expert group of 128 rows).
constexpr uint32_t ggml_metalium_sparse_matmul_rows_most = 4;

// Sparse matmul core grid (MUL_MAT_ID lowering). tt-metal's sparse 1D-mcast factory lays blocks row-major from core (0,
// 0), multicasts in0 to the bounding box of the cores with work and TT_FATALs if that box holds an idle core, so the
// policy hands it a grid of exactly cx x cy = B cores inside the device grid. One block (N = 32) is refused: the sparse
// factory would multicast to a rectangle holding no core but the sender and hang. per_core_N is searched upward from
// ceil(Nt / cores) to the first block count some rectangle equals; the K block is the decode matmul's L1 fit under the
// budget less the factory's two sparsity pages. supports_op runs the same function, so a refused shape never reaches
// the factory.
struct ggml_metalium_sparse_matmul_grid {
    uint32_t grid_x;          // compute_with_storage_grid_size.x of the program config
    uint32_t grid_y;          // .y; grid_x * grid_y == blocks: the receiver box is exactly the cores with work
    uint32_t blocks;          // ceil(n_tiles / per_core_N): the cores with work, laid row-major from (0, 0)
    uint32_t per_core_N;      // N tiles per core (out_block_w == per_core_N)
    uint32_t in0_block_w;     // K tiles per block: divides k_tiles, at most 32
    uint32_t out_subblock_w;  // divides per_core_N: at most 4 under FP32 accumulation, 8 otherwise
};

enum class ggml_metalium_sparse_matmul_grid_refusal {
    none,
    no_tiles,      // K or N has no whole tile, or the device grid is empty
    rows,          // the call is no tile high or higher than ggml_metalium_sparse_matmul_rows_most tiles (one output block row)
    one_block,     // N is one tile: one core, whose in0 sender multicasts to a receiver set without a receiver
    no_rectangle,  // no block count up to Nt equals a rectangle inside the device grid
    l1,            // the smallest N block a rectangle can hold overflows the L1 budget with a one-tile K block
};

inline const char * ggml_metalium_sparse_matmul_grid_refusal_reason(ggml_metalium_sparse_matmul_grid_refusal refusal)
{
    switch (refusal) {
        case ggml_metalium_sparse_matmul_grid_refusal::none:
            return nullptr;
        case ggml_metalium_sparse_matmul_grid_refusal::no_tiles:
            return "the expert projection has no whole tile of K or N, or the device grid is empty";
        case ggml_metalium_sparse_matmul_grid_refusal::rows:
            return "a sparse matmul call is one to four tiles high (one activation row per selected expert, or a tall expert group)";
        case ggml_metalium_sparse_matmul_grid_refusal::one_block:
            return "the result is one tile wide (N = 32) and K does not fold into N (one K tile, or no factor of the K tiles "
                   "up to 32): one block of work on one core; the sparse 1D-mcast factory has no one-core form (no "
                   "SKIP_MCAST branch), its in0 sender multicasts to a receiver set that holds no core but itself and the "
                   "program never returns";
        case ggml_metalium_sparse_matmul_grid_refusal::no_rectangle:
            return "no N block count up to the N tiles equals a rectangle of cores inside the device grid (the sparse "
                   "1D-mcast factory multicasts in0 to the bounding box of the cores with work and refuses an idle core in it)";
        case ggml_metalium_sparse_matmul_grid_refusal::l1:
            return "the smallest N block a rectangle of cores can hold overflows the L1 budget even with a one-tile K block";
    }
    return "the sparse matmul core grid was refused";
}

// Bounding box, in cores, of the first `blocks` cores of a `grid_x`-wide grid filled row-major: what the factory
// multicasts in0 to. Equals `blocks` for one partial row or whole rows only.
inline uint32_t ggml_metalium_row_major_bounding_box(uint32_t blocks, uint32_t grid_x)
{
    if (blocks == 0 || grid_x == 0) {
        return 0;
    }
    return blocks <= grid_x ? blocks : grid_x * ((blocks + grid_x - 1) / grid_x);
}

// The widest rectangle of exactly `blocks` cores inside a device_x by device_y grid: cx the largest divisor of blocks
// at most device_x whose cofactor is at most device_y. false when none.
inline bool ggml_metalium_sparse_matmul_rectangle(
    uint32_t blocks,
    uint32_t device_x,
    uint32_t device_y,
    uint32_t * cx,
    uint32_t * cy)
{
    for (uint32_t x = std::min(blocks, device_x); x >= 1; --x) {
        if (blocks % x == 0 && blocks / x <= device_y) {
            *cx = x;
            *cy = blocks / x;
            return true;
        }
    }
    return false;
}

// The two sparsity pages the factory holds in L1 on every core: c_6 the E-entry mask, c_7 the k-entry id list, UINT16
// each, one page at the DRAM page alignment (64 B on Blackhole; Wormhole's 32 is under it).
inline uint64_t ggml_metalium_sparse_matmul_sparsity_cb_bytes(uint64_t experts, uint64_t selected)
{
    constexpr uint64_t page_alignment = 64;
    const auto align = [](uint64_t bytes) { return (bytes + page_alignment - 1) / page_alignment * page_alignment; };
    return align(2 * experts) + align(2 * selected);
}

inline std::optional<ggml_metalium_sparse_matmul_grid> ggml_metalium_sparse_matmul_grid_policy(
    uint32_t device_grid_x,
    uint32_t device_grid_y,
    uint32_t m_tiles,
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t experts,
    uint32_t selected,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    bool fp32_dest_acc,
    uint32_t l1_bank_bytes,
    uint32_t l1_reserve_bytes,
    ggml_metalium_sparse_matmul_grid_refusal * refusal,
    uint32_t bias_tile_bytes = 0)
{
    using refusal_t = ggml_metalium_sparse_matmul_grid_refusal;
    const auto refuse = [&](refusal_t why) {
        if (refusal != nullptr) {
            *refusal = why;
        }
        return std::optional<ggml_metalium_sparse_matmul_grid>{};
    };
    if (refusal != nullptr) {
        *refusal = refusal_t::none;
    }
    if (device_grid_x == 0 || device_grid_y == 0 || k_tiles == 0 || n_tiles == 0) {
        return refuse(refusal_t::no_tiles);
    }
    if (m_tiles == 0 || m_tiles > ggml_metalium_sparse_matmul_rows_most) {
        return refuse(refusal_t::rows);
    }
    if (n_tiles == 1) {
        return refuse(refusal_t::one_block);
    }
    const uint32_t cores = device_grid_x * device_grid_y;
    const uint64_t budget = ggml_metalium_l1_budget_above_tenants(l1_bank_bytes, l1_reserve_bytes);
    const uint64_t sparsity_bytes = ggml_metalium_sparse_matmul_sparsity_cb_bytes(experts, selected);
    const uint64_t block_budget = budget > sparsity_bytes ? budget - sparsity_bytes : 0;
    for (uint32_t per_core_N = (n_tiles + cores - 1) / cores; per_core_N <= n_tiles; ++per_core_N) {
        const uint32_t blocks = (n_tiles + per_core_N - 1) / per_core_N;
        if (blocks < 2) {
            break;
        }
        uint32_t cx = 0, cy = 0;
        if (!ggml_metalium_sparse_matmul_rectangle(blocks, device_grid_x, device_grid_y, &cx, &cy)) {
            continue;
        }
        const uint32_t in0_block_w = ggml_metalium_decode_matmul_k_block_fit(
            k_tiles, per_core_N, act_tile_bytes, weight_tile_bytes, out_tile_bytes, bias_tile_bytes, fp32_dest_acc, block_budget,
            m_tiles);
        if (in0_block_w == 0) {
            return refuse(refusal_t::l1);
        }
        return ggml_metalium_sparse_matmul_grid{
            cx, cy, blocks, per_core_N, in0_block_w, ggml_metalium_decode_matmul_out_subblock_w(per_core_N, fp32_dest_acc)};
    }
    return refuse(refusal_t::no_rectangle);
}

// A one-tile-wide expert (N = 32) folds K into N so the factory gets more than one block: [K, 32] is stored as [K / s,
// 32 s], column block j the K rows [j K / s, (j + 1) K / s); the activation row is read as the s rows [s, K / s] of the
// same ranges, so block j of row j is the partial product over range j, and the result is the sum of the s diagonal
// blocks. s divides the K tiles and s rows stay one tile row: the largest s with s * s <= 32, else the smallest. 1 (no
// fold) for a result wider than one tile, one K tile, or K tiles without a factor up to 32. `k`, `n`: one expert's
// element extents.
inline uint32_t ggml_metalium_sparse_matmul_k_fold(int64_t k, int64_t n)
{
    if (n != ggml_metalium_tile_side || k % ggml_metalium_tile_side != 0) {
        return 1;
    }
    const int64_t k_tiles = k / ggml_metalium_tile_side;
    int64_t fold = 1;
    for (int64_t s = 2; s * s <= ggml_metalium_tile_side; ++s) {
        if (k_tiles % s == 0) {
            fold = s;
        }
    }
    for (int64_t s = 2; fold == 1 && s <= std::min(k_tiles, ggml_metalium_tile_side); ++s) {
        if (k_tiles % s == 0) {
            fold = s;
        }
    }
    return static_cast<uint32_t>(fold);
}

// ggml's [K, N] zero-padded to whole tiles. A one-tile-wide expert folds K into N where the fold runs, otherwise it is
// held two tiles wide, the narrowest result the grid policy takes.
inline ggml_metalium_expert_stack_geometry ggml_metalium_expert_stack_geometry_for(int64_t k, int64_t n, bool fold_on_device)
{
    const int64_t side = ggml_metalium_tile_side;
    const int64_t k_held = (k + side - 1) / side * side, n_held = (n + side - 1) / side * side;
    const uint32_t fold = fold_on_device ? ggml_metalium_sparse_matmul_k_fold(k_held, n_held) : 1;
    return {k_held, n_held == side && fold == 1 ? 2 * side : n_held, fold};
}

// Multi-token MUL_MAT_ID: the factory's indexed mode reads one id list for every A batch and loops its length per
// batch, so an indexed call takes one A batch and one token's ids. Instead every activation row goes through every
// expert in sparsity mode (all-ones [B, E]), in A batches of whole rows filling one tile row each, and each slot's
// result is picked by a 0/1 matmul. `rows`: b's T rows when broadcast, its T k rows otherwise; a row folded into s rows
// stays whole in its batch, floor(32 / s) rows per batch.
struct ggml_metalium_mul_mat_id_tokens_geometry {
    uint32_t rows;          // activation rows: T (broadcast) or T k (one per slot)
    uint32_t slots;         // results per activation row: k (broadcast) or 1
    uint32_t fold;          // A rows per activation row: the K fold s
    uint32_t block_rows;    // activation rows per A batch: floor(32 / s)
    uint32_t blocks;        // A batches: ceil(rows / block_rows)
    uint32_t select_rows;   // results per A batch, the selection's M: block_rows * slots
    uint64_t select_depth;  // the selection's K per A batch: experts * block_rows * s * s (every expert's block of the
                            // A batch, each folded row split into its s column blocks)
};

inline ggml_metalium_mul_mat_id_tokens_geometry ggml_metalium_mul_mat_id_tokens_geometry_for(
    int64_t tokens,
    int64_t k,
    bool broadcast,
    uint32_t fold,
    int64_t experts)
{
    ggml_metalium_mul_mat_id_tokens_geometry g{};
    g.rows = static_cast<uint32_t>(broadcast ? tokens : tokens * k);
    g.slots = broadcast ? static_cast<uint32_t>(k) : 1u;
    g.fold = fold;
    g.block_rows = static_cast<uint32_t>(ggml_metalium_tile_side) / fold;
    g.blocks = (g.rows + g.block_rows - 1) / g.block_rows;
    g.select_rows = g.block_rows * g.slots;
    g.select_depth = static_cast<uint64_t>(experts) * g.block_rows * fold * fold;
    return g;
}

// DRAM one A batch holds while its call runs, every tile padded: activation tile row, result through every expert
// (`result_bytes`), the folded result's copy, the BFLOAT16 selection matrix and the FLOAT32 picks (two for a split
// result).
inline uint64_t ggml_metalium_mul_mat_id_tokens_block_bytes(
    const ggml_metalium_mul_mat_id_tokens_geometry & g,
    uint64_t experts,
    uint64_t width,
    uint64_t out_width,
    uint64_t activation_bytes,
    uint64_t result_bytes,
    bool split)
{
    const auto tiled = [](uint64_t n) {
        return (n + ggml_metalium_tile_side - 1) / ggml_metalium_tile_side * ggml_metalium_tile_side;
    };
    const uint64_t side = ggml_metalium_tile_side;
    const uint64_t activation = side * tiled(width / g.fold) * activation_bytes;
    const uint64_t expanded_elements = experts * side * tiled(out_width * g.fold);
    const uint64_t copies = g.fold > 1 ? tiled(g.select_depth) * side * 4 : split ? expanded_elements * (2 + 4 + 4) : 0;
    const uint64_t selection = tiled(g.select_rows) * tiled(g.select_depth) * 2;
    const uint64_t picks = tiled(g.select_rows) * tiled(out_width) * 4 * (split ? 3 : 1);
    return activation + expanded_elements * result_bytes + copies + selection + picks;
}

inline uint32_t ggml_metalium_mul_mat_id_tokens_call_blocks(uint32_t blocks, uint64_t block_bytes, uint64_t budget)
{
    const uint64_t fit = block_bytes == 0 ? blocks : budget / block_bytes;
    return static_cast<uint32_t>(std::clamp<uint64_t>(fit, 1, std::max<uint32_t>(blocks, 1)));
}

// Which multi-token form a node takes. The factory streams one expert's weight slice per (A batch, expert) pair:
// batched B E pairs in one call; rows T k pairs in ceil(T k / E) calls. Where E > block_rows * slots, rows streams (B E
// - T k) fewer slices of `expert_bytes` and pays extra calls: taken where those bytes exceed the calls' fixed cost.
// Groups is a third candidate where on and within its device limits: taken where it costs less than both.
enum class ggml_metalium_mul_mat_id_tokens_form { batched, rows, groups };

inline uint32_t ggml_metalium_mul_mat_id_tokens_row_calls(int64_t tokens, int64_t k, int64_t experts)
{
    return static_cast<uint32_t>((tokens * k + experts - 1) / experts);
}

constexpr uint64_t ggml_metalium_mul_mat_id_rows_call_bytes = 64ull << 20;

// DRAM one slot row holds while its rows-form call runs, every tile padded: two copies of its A batch at K, its
// product, a folded product's s s column blocks as FLOAT32 rows with its share of the BFLOAT16 selector, and its picked
// row.
inline uint64_t ggml_metalium_mul_mat_id_rows_row_bytes(
    uint64_t width,
    uint64_t out_width,
    uint32_t fold,
    uint64_t experts,
    uint64_t activation_bytes,
    uint64_t slab_bytes,
    uint64_t result_bytes)
{
    const auto tiled = [](uint64_t n) {
        return (n + ggml_metalium_tile_side - 1) / ggml_metalium_tile_side * ggml_metalium_tile_side;
    };
    const uint64_t side = ggml_metalium_tile_side, s = fold;
    const uint64_t folded = s > 1 ? s * s * (tiled(out_width) * 4 + experts * 2) : 0;
    return 2 * side * tiled(width) * activation_bytes + side * tiled(out_width * s) * slab_bytes + folded +
           tiled(out_width) * result_bytes;
}

// Slot rows per rows-form call: as many as `budget` bytes hold, at least one, at most E (the op validates the id list
// against E) and the node's T k.
inline uint32_t ggml_metalium_mul_mat_id_rows_per_call(uint64_t slot_rows, uint64_t experts, uint64_t row_bytes, uint64_t budget)
{
    const uint64_t most = std::max<uint64_t>(std::min(experts, slot_rows), 1);
    const uint64_t fit = row_bytes == 0 ? most : budget / row_bytes;
    return static_cast<uint32_t>(std::clamp<uint64_t>(fit, 1, most));
}

// `groups_bytes`: the expert-groups form's cost (ggml_metalium_mul_mat_id_groups_bytes), or none where it is off or
// refused. Ties keep the batched form, then the rows form.
inline ggml_metalium_mul_mat_id_tokens_form ggml_metalium_mul_mat_id_tokens_form_for(
    const ggml_metalium_mul_mat_id_tokens_geometry & g,
    int64_t tokens,
    int64_t k,
    int64_t experts,
    uint64_t expert_bytes,
    std::optional<uint64_t> groups_bytes = std::nullopt)
{
    const uint64_t batched = static_cast<uint64_t>(g.blocks) * static_cast<uint64_t>(experts) * expert_bytes;
    const uint64_t rows = static_cast<uint64_t>(tokens) * static_cast<uint64_t>(k) * expert_bytes +
        (ggml_metalium_mul_mat_id_tokens_row_calls(tokens, k, experts) - 1) * ggml_metalium_mul_mat_id_rows_call_bytes;
    const uint64_t best = std::min(batched, rows);
    if (groups_bytes.has_value() && *groups_bytes < best) {
        return ggml_metalium_mul_mat_id_tokens_form::groups;
    }
    return batched > rows ? ggml_metalium_mul_mat_id_tokens_form::rows : ggml_metalium_mul_mat_id_tokens_form::batched;
}

inline ggml_metalium_mul_mat_id_tokens_form ggml_metalium_mul_mat_id_tokens_form_take(
    const ggml_metalium_mul_mat_id_tokens_geometry & g,
    int64_t tokens,
    int64_t k,
    int64_t experts,
    uint64_t expert_bytes,
    std::optional<uint64_t> groups_bytes,
    const ggml_metalium_admission & admission)
{
    const ggml_metalium_mul_mat_id_tokens_form form = ggml_metalium_mul_mat_id_tokens_form_for(g, tokens, k, experts, expert_bytes, groups_bytes);
    if (form == ggml_metalium_mul_mat_id_tokens_form::groups) {
        admission.mark_taken(ggml_metalium_arch_path::mul_mat_id_expert_groups);
    }
    return form;
}

// Expert-groups form of a multi-token MUL_MAT_ID: a device program sorts the (token, slot) pairs by expert into groups
// of 32 rows of one expert, activation rows are copied into that order, one indexed call takes at most E groups (each
// one A batch), and product rows are copied back to [1, T, k, N]. Each product row uses the rows form's K blocking,
// fidelity and destination, so the result is bitwise the rows form's. Shapes are static per (T, k, E): `bound` is the
// most groups any ids make; the plan lays out `groups` = calls x per_call. Tall groups (`height` h > 1): h consecutive
// groups of one expert are one A batch of 32 h rows, so an expert's weight slice is read once for up to 32 h rows;
// per_call is a multiple of h and at most h E. Only the sparse matmul reads h groups as one batch.
struct ggml_metalium_mul_mat_id_groups_geometry {
    uint32_t pairs;     // T k
    uint32_t bound;     // the most groups any ids make
    uint32_t calls;     // indexed calls
    uint32_t per_call;  // groups a call, at most h E, a multiple of h
    uint32_t groups;    // calls x per_call >= bound
    uint32_t height = 1;   // groups an A batch (tile rows)
};

inline uint32_t ggml_metalium_mul_mat_id_groups_bound(int64_t tokens, int64_t k, int64_t experts, uint32_t height = 1)
{
    const uint64_t pairs = static_cast<uint64_t>(tokens) * static_cast<uint64_t>(k);
    const uint64_t h = std::max<uint32_t>(height, 1), side = ggml_metalium_tile_side * h;
    return static_cast<uint32_t>(h * ((pairs + (side - 1) * std::min<uint64_t>(static_cast<uint64_t>(experts), pairs)) / side));
}

// `most_per_call`: the groups one call's DRAM budget holds (ggml_metalium_mul_mat_id_groups_group_bytes). The calls are
// the fewest of at most min(E, most_per_call / h) A batches of h groups, made equal.
inline ggml_metalium_mul_mat_id_groups_geometry ggml_metalium_mul_mat_id_groups_geometry_for(
    int64_t tokens, int64_t k, int64_t experts, uint32_t most_per_call, uint32_t height = 1)
{
    ggml_metalium_mul_mat_id_groups_geometry g{};
    g.height = std::max<uint32_t>(height, 1);
    g.pairs = static_cast<uint32_t>(tokens * k);
    g.bound = ggml_metalium_mul_mat_id_groups_bound(tokens, k, experts, g.height);
    const uint32_t batches = g.bound / g.height;
    const uint32_t widest = std::max<uint32_t>(std::min<uint32_t>(static_cast<uint32_t>(experts), most_per_call / g.height), 1);
    g.calls = std::max<uint32_t>((batches + widest - 1) / widest, 1);
    g.per_call = (batches + g.calls - 1) / g.calls * g.height;
    g.groups = g.calls * g.per_call;
    return g;
}

// The DRAM one group holds while its call runs, every tile padded: its 32 activation rows row-major and tiled
// (`activation_bytes` an element), its 32 product rows tiled and row-major (`result_bytes` an element).
inline uint64_t ggml_metalium_mul_mat_id_groups_group_bytes(uint64_t width, uint64_t out_width, uint64_t activation_bytes,
                                                            uint64_t result_bytes)
{
    const auto tiled = [](uint64_t n) {
        return (n + ggml_metalium_tile_side - 1) / ggml_metalium_tile_side * ggml_metalium_tile_side;
    };
    return 2 * ggml_metalium_tile_side * (tiled(width) * activation_bytes + tiled(out_width) * result_bytes);
}

inline uint32_t ggml_metalium_mul_mat_id_groups_per_call_fit(uint64_t group_bytes, uint64_t budget)
{
    const uint64_t fit = group_bytes == 0 ? std::numeric_limits<uint32_t>::max() : budget / group_bytes;
    return static_cast<uint32_t>(std::clamp<uint64_t>(fit, 1, std::numeric_limits<uint32_t>::max()));
}

// The expert-groups form's cost in the units of ggml_metalium_mul_mat_id_tokens_form_for: the slices of its groups, its
// calls past the first, and the bytes its copies read and write.
inline uint64_t ggml_metalium_mul_mat_id_groups_bytes(
    const ggml_metalium_mul_mat_id_groups_geometry & g,
    int64_t tokens,
    int64_t k,
    bool broadcast,
    uint64_t width,
    uint64_t out_width,
    uint64_t activation_bytes,
    uint64_t result_bytes,
    uint64_t expert_bytes)
{
    const auto tiled = [](uint64_t n) {
        return (n + ggml_metalium_tile_side - 1) / ggml_metalium_tile_side * ggml_metalium_tile_side;
    };
    const uint64_t t = static_cast<uint64_t>(tokens), n_b = broadcast ? 1 : static_cast<uint64_t>(k);
    const uint64_t rows = static_cast<uint64_t>(g.groups) * ggml_metalium_tile_side;
    const uint64_t a = tiled(width) * activation_bytes, o = tiled(out_width) * result_bytes;
    const uint64_t activations = t * tiled(n_b) * a + t * n_b * a + g.pairs * a + rows * a;
    const uint64_t results = 2 * rows * o + 2 * g.pairs * o + g.pairs * o + t * tiled(static_cast<uint64_t>(k)) * o;
    return static_cast<uint64_t>(g.groups / std::max<uint32_t>(g.height, 1)) * expert_bytes +
           (g.calls - 1) * ggml_metalium_mul_mat_id_rows_call_bytes + activations + results;
}

// The two device programs (expert_groups.hpp) over `cores` cores, core i the pairs [i pairs_per_core, (i + 1)
// pairs_per_core), a multiple of 16 (64 B of UINT32). The plan: each core counts every pair's expert so each knows
// every group's first row, then writes its pairs' rows; every L1 buffer carries 64 B of alignment slack. The row copy:
// its pairs' rows and a relay of `relay` row pages in each of two halves, at most
// ggml_metalium_mul_mat_id_groups_relay_rows_most. `map_rows_per_core`: nonzero where the plan also writes the map of
// each group row's pair.
struct ggml_metalium_mul_mat_id_groups_split {
    uint32_t cores;
    uint32_t pairs_per_core;
    uint32_t relay;
    uint32_t map_rows_per_core = 0;
};

constexpr uint32_t ggml_metalium_mul_mat_id_groups_relay_rows_most = 8;
constexpr uint64_t ggml_metalium_mul_mat_id_groups_l1_slack = 64;

inline uint64_t ggml_metalium_mul_mat_id_groups_plan_l1_bytes(uint64_t experts, uint64_t k, uint64_t pairs_per_core,
                                                              const ggml_metalium_mul_mat_id_groups_geometry & g)
{
    constexpr uint64_t slack = ggml_metalium_mul_mat_id_groups_l1_slack;
    const uint64_t side = ggml_metalium_tile_side, ids_tiles = (k + side - 1) / side;
    const uint64_t stick = (2 * static_cast<uint64_t>(g.per_call) + slack - 1) / slack * slack;
    const uint64_t counters = (8 * experts + slack - 1) / slack * slack;
    return ids_tiles * 2 * side * side + slack + counters + slack + 4 * pairs_per_core + slack + g.calls * stick + slack;
}

inline uint64_t ggml_metalium_mul_mat_id_groups_copy_l1_bytes(uint64_t row_bytes, uint64_t relay, uint64_t pairs_per_core)
{
    constexpr uint64_t slack = ggml_metalium_mul_mat_id_groups_l1_slack;
    return 2 * relay * row_bytes + slack + 4 * pairs_per_core + slack;
}

inline std::optional<ggml_metalium_mul_mat_id_groups_split> ggml_metalium_mul_mat_id_groups_split_for(
    const ggml_metalium_mul_mat_id_groups_geometry & g, int64_t experts, int64_t k, uint64_t row_bytes, uint32_t device_cores,
    uint64_t l1_budget)
{
    constexpr uint32_t quantum = 16;
    const uint32_t chunks = (g.pairs + quantum - 1) / quantum;
    const uint32_t spread = std::max<uint32_t>(std::min(device_cores, chunks), 1);
    const uint32_t pairs_per_core = (chunks + spread - 1) / spread * quantum;
    const uint64_t plan = ggml_metalium_mul_mat_id_groups_plan_l1_bytes(static_cast<uint64_t>(experts), static_cast<uint64_t>(k),
                                                                        pairs_per_core, g);
    const uint64_t one = ggml_metalium_mul_mat_id_groups_copy_l1_bytes(row_bytes, 1, pairs_per_core);
    if (plan > l1_budget || one > l1_budget) {
        return std::nullopt;
    }
    const uint64_t relay = std::min<uint64_t>(ggml_metalium_mul_mat_id_groups_relay_rows_most,
                                              1 + (l1_budget - one) / (2 * std::max<uint64_t>(row_bytes, 1)));
    return ggml_metalium_mul_mat_id_groups_split{(g.pairs + pairs_per_core - 1) / pairs_per_core, pairs_per_core,
                                                 static_cast<uint32_t>(relay)};
}

// Map of pairs (mul_mat_id_groups_inverse): the plan's cores also write, per group row, its pair (or none), each core a
// slice of ceil(rows / cores) rows rounded up to 16. A core's count pass keeps each pair's expert and rank (16 bits
// each in one UINT32, so at most 65536 pairs). 0 past 65536 pairs or where the buffers do not fit `l1_budget` (each
// gather then scans the pair rows).
inline uint32_t ggml_metalium_mul_mat_id_groups_map_rows_for(const ggml_metalium_mul_mat_id_groups_geometry & g,
                                                             const ggml_metalium_mul_mat_id_groups_split & split, int64_t experts,
                                                             int64_t k, uint64_t l1_budget)
{
    constexpr uint64_t slack = ggml_metalium_mul_mat_id_groups_l1_slack;
    constexpr uint64_t quantum = 16;
    const uint64_t rows = static_cast<uint64_t>(g.groups) * ggml_metalium_tile_side;
    if (split.cores == 0 || rows == 0 || g.pairs > 65536) {
        return 0;
    }
    const uint64_t per_core = ((rows + split.cores - 1) / split.cores + quantum - 1) / quantum * quantum;
    const uint64_t plan = ggml_metalium_mul_mat_id_groups_plan_l1_bytes(static_cast<uint64_t>(experts), static_cast<uint64_t>(k),
                                                                        split.pairs_per_core, g);
    const uint64_t map = 4 * static_cast<uint64_t>(g.pairs) + slack + 4 * per_core + slack;
    return plan + map <= l1_budget ? static_cast<uint32_t>(per_core) : 0;
}

// Gather-tilize program (expert_groups.hpp tilize_expert_rows): an item is one tile row's block of `block_tiles` tiles,
// core i the items [i items_per_core, (i + 1) items_per_core). A core holds `buffers` blocks of the 32 gathered rows
// and of their tiles, the inverse of the rows its items touch and a chunk of pair rows, each with 64 B of alignment
// slack. The block is the whole row where two (else one) of each fit, else the widest divisor of the row that fits.
struct ggml_metalium_rows_tilize_split {
    uint32_t cores = 0;
    uint32_t items_per_core = 0;
    uint32_t block_tiles = 0;
    uint32_t buffers = 0;
};

constexpr uint64_t ggml_metalium_rows_tilize_chunk_bytes = 1024;

inline uint64_t ggml_metalium_rows_tilize_l1_bytes(uint64_t block_tiles, uint64_t buffers, uint64_t in_tile_bytes,
                                                   uint64_t out_tile_bytes, uint64_t items_per_core)
{
    constexpr uint64_t slack = ggml_metalium_mul_mat_id_groups_l1_slack;
    const uint64_t side = ggml_metalium_tile_side;
    return buffers * block_tiles * in_tile_bytes + slack + buffers * block_tiles * out_tile_bytes + slack +
           (items_per_core + 1) * side * 4 + slack + ggml_metalium_rows_tilize_chunk_bytes + slack;
}

inline std::optional<ggml_metalium_rows_tilize_split> ggml_metalium_rows_tilize_split_for(
    uint32_t row_blocks, uint32_t width_tiles, uint64_t in_tile_bytes, uint64_t out_tile_bytes, uint32_t device_cores,
    uint64_t l1_budget)
{
    if (row_blocks == 0 || width_tiles == 0 || device_cores == 0) {
        return std::nullopt;
    }
    for (uint32_t block = width_tiles; block >= 1; --block) {
        if (width_tiles % block != 0) {
            continue;
        }
        const uint64_t items = static_cast<uint64_t>(row_blocks) * (width_tiles / block);
        const uint64_t spread = std::min<uint64_t>(device_cores, items);
        const uint64_t per_core = (items + spread - 1) / spread;
        for (uint32_t buffers : { 2u, 1u }) {
            if (ggml_metalium_rows_tilize_l1_bytes(block, buffers, in_tile_bytes, out_tile_bytes, per_core) <= l1_budget) {
                return ggml_metalium_rows_tilize_split{static_cast<uint32_t>((items + per_core - 1) / per_core),
                                                       static_cast<uint32_t>(per_core), block, buffers};
            }
        }
    }
    return std::nullopt;
}

// The plan the program writes, from the ids [T, k] (an id at or past E is read as E - 1): expert e's pairs in pair
// order (p = t k + q) take the rows of its groups from row 32 first_e, its groups following those of the experts below
// it; pair_row[p] is pair p's row and group_expert[g] group g's expert, a group past `used` the last expert that has a
// pair.
struct ggml_metalium_mul_mat_id_groups_plan {
    std::vector<uint32_t> pair_row;
    std::vector<uint16_t> group_expert;
    uint32_t used = 0;
};

inline ggml_metalium_mul_mat_id_groups_plan ggml_metalium_mul_mat_id_groups_plan_of(
    const int32_t * ids, int64_t tokens, int64_t k, int64_t experts, uint32_t groups, uint32_t height = 1)
{
    const uint64_t h = std::max<uint32_t>(height, 1);
    const uint64_t pairs = static_cast<uint64_t>(tokens * k), side = ggml_metalium_tile_side;
    const auto expert_of = [&](uint64_t p) {
        const int64_t id = ids[p];
        return static_cast<uint32_t>(std::clamp<int64_t>(id, 0, experts - 1));
    };
    std::vector<uint32_t> next(static_cast<size_t>(experts), 0);
    for (uint64_t p = 0; p < pairs; ++p) {
        next[expert_of(p)]++;
    }
    ggml_metalium_mul_mat_id_groups_plan plan;
    plan.group_expert.assign(groups, 0);
    uint32_t last = 0;
    for (uint32_t e = 0; e < static_cast<uint32_t>(experts); ++e) {
        const uint32_t count = next[e];
        next[e] = static_cast<uint32_t>(plan.used * side);
        for (uint64_t g = 0; g < h * ((count + side * h - 1) / (side * h)); ++g) {
            if (plan.used < groups) {
                plan.group_expert[plan.used] = static_cast<uint16_t>(e);
            }
            plan.used++;
        }
        last = count > 0 ? e : last;
    }
    for (uint32_t g = std::min(plan.used, groups); g < groups; ++g) {
        plan.group_expert[g] = static_cast<uint16_t>(last);
    }
    plan.pair_row.resize(pairs);
    for (uint64_t p = 0; p < pairs; ++p) {
        plan.pair_row[p] = next[expert_of(p)]++;
    }
    return plan;
}

inline const char * ggml_metalium_mul_mat_id_groups_shape_refusal(uint32_t fold, bool activation_row_major, bool result_row_major)
{
    if (fold > 1) {
        return "a one-tile-wide expert keeps its folded forms (its K folded into N)";
    }
    if (!activation_row_major) {
        return "the activation rows are neither BFLOAT16 nor FLOAT32, which ttnn's untilize and tilize copy exactly";
    }
    if (!result_row_major) {
        return "the product rows are neither BFLOAT16 nor FLOAT32, which ttnn's untilize and tilize copy exactly";
    }
    return nullptr;
}

// Selection pattern, the same for every A batch: row t slots + q, column (e block_rows s + r) s + j holds e where r = t
// s + j, -1 elsewhere. The selection matrix is (id == pattern), so the matmul sums the s diagonal blocks of a folded
// row.
inline float ggml_metalium_mul_mat_id_tokens_pattern(const ggml_metalium_mul_mat_id_tokens_geometry & g, uint32_t row,
                                                     uint64_t column)
{
    const uint64_t s = g.fold, folded_rows = static_cast<uint64_t>(g.block_rows) * s;
    const uint64_t t = row / g.slots, j = column % s, r = column / s % folded_rows, e = column / s / folded_rows;
    return r == t * s + j ? static_cast<float>(e) : -1.0f;
}

// A constant the multi-token forms read, by key: written from the host by `build` on an eager pass (tt-metal refuses a
// host write under trace capture) and reused by later passes. Held by the expert stack's leaf (`held`), by a graph's
// trace state (`owned`) for the life of the capture, or shared through the runtime's weak map (`shared`). Under capture
// nothing is built: a constant no eager pass wrote comes back null.
template <typename Key, typename Value, typename Build>
std::shared_ptr<Value> ggml_metalium_mul_mat_id_token_constant(
    std::map<Key, std::shared_ptr<Value>> & held,
    std::map<Key, std::shared_ptr<Value>> * owned,
    std::map<Key, std::weak_ptr<Value>> & shared,
    const Key & key,
    bool capturing,
    Build build)
{
    const auto find = [&](const std::map<Key, std::shared_ptr<Value>> & holder) {
        const auto it = holder.find(key);
        return it == holder.end() ? std::shared_ptr<Value>() : it->second;
    };
    std::shared_ptr<Value> constant = find(held);
    if (constant == nullptr && owned != nullptr) {
        constant = find(*owned);
    }
    if (const auto it = shared.find(key); constant == nullptr && it != shared.end()) {
        constant = it->second.lock();
    }
    if (constant == nullptr) {
        if (capturing) {
            return nullptr;
        }
        constant = std::make_shared<Value>(build());
        for (auto it = shared.begin(); it != shared.end(); ) {
            it = it->second.expired() ? shared.erase(it) : std::next(it);
        }
        shared[key] = constant;
    }
    held.emplace(key, constant);
    if (owned != nullptr) {
        owned->emplace(key, constant);
    }
    return constant;
}

constexpr uint64_t ggml_metalium_mul_mat_id_traced_call_share = 8;

// The DRAM one call may take: half the largest free DRAM block, at most `cap` (GGML_METALIUM_MUL_MAT_ID_CALL_MAX_BYTES;
// 0 none). A pass with a trace state may be captured, and the capture keeps its calls' DRAM reserved, counting against
// the trace byte bound (`trace_bound`), so there a call takes at most 1 / ggml_metalium_mul_mat_id_traced_call_share of
// it.
inline uint64_t ggml_metalium_mul_mat_id_call_budget(uint64_t largest_free, uint64_t cap, std::optional<uint64_t> trace_bound)
{
    uint64_t budget = largest_free / 2;
    if (trace_bound.has_value()) {
        budget = std::min(budget, *trace_bound / ggml_metalium_mul_mat_id_traced_call_share);
    }
    return cap > 0 ? std::min(budget, cap) : budget;
}

struct ggml_metalium_mul_mat_id_call_plan {
    ggml_metalium_mul_mat_id_tokens_form form;
    uint32_t per_call;
    uint32_t calls = 0;
    ggml_metalium_mul_mat_id_groups_split split{};
    ggml_metalium_rows_tilize_split tilize{};   // a call's gathered A
    uint32_t height = 1;                        // groups an A batch (ggml_metalium_mul_mat_id_groups_geometry::height)
};

inline ggml_metalium_mul_mat_id_groups_split ggml_metalium_mul_mat_id_groups_map_plan(
    ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission, const ggml_metalium_mul_mat_id_groups_geometry & g,
    const ggml_metalium_mul_mat_id_groups_split & split, int64_t experts, int64_t k, uint64_t l1_budget, const char ** refusal)
{
    ggml_metalium_mul_mat_id_groups_split mapped = split;
    mapped.map_rows_per_core = 0;
    *refusal = ggml_metalium_mul_mat_id_groups_inverse_refusal(switch_setting, admission);
    if (*refusal == nullptr) {
        mapped.map_rows_per_core = ggml_metalium_mul_mat_id_groups_map_rows_for(g, split, experts, k, l1_budget);
        if (mapped.map_rows_per_core == 0) {
            *refusal = "past 65536 pairs, or the plan's ranks of the pairs and its slice of the map overflow the L1 a program may take now";
        }
    }
    return mapped;
}

inline bool ggml_metalium_mul_mat_id_groups_map_take(const ggml_metalium_mul_mat_id_call_plan & plan, const ggml_metalium_admission & admission)
{
    const bool mapped = plan.form == ggml_metalium_mul_mat_id_tokens_form::groups && plan.split.map_rows_per_core != 0;
    if (mapped) {
        admission.mark_taken(ggml_metalium_arch_path::mul_mat_id_groups_inverse);
    }
    return mapped;
}

// A pass under trace capture runs the plan its graph's latest eager pass kept in `kept`, or none: a capture only loads
// programs and reads constants an eager pass made. A node without a kept plan waits for an eager pass.
template <typename Key, typename Choose>
std::optional<ggml_metalium_mul_mat_id_call_plan> ggml_metalium_mul_mat_id_call_plan_for(
    const std::map<Key, ggml_metalium_mul_mat_id_call_plan> * kept,
    const Key & key,
    bool capturing,
    Choose choose)
{
    if (!capturing) {
        return choose();
    }
    if (kept == nullptr) {
        return std::nullopt;
    }
    const auto it = kept->find(key);
    return it == kept->end() ? std::nullopt : std::optional<ggml_metalium_mul_mat_id_call_plan>(it->second);
}

// Index operands made of a MUL_MAT_ID's ids: `picks` the ids as UINT16 TILE (the others derive from it); `stick` the
// one-token id stick; `rows` the rows form's sticks (calls, slot rows); `column` the batched form's column (A batches,
// selection rows); `group_rows`, `group_experts` the expert-groups pair rows and per-call expert sticks (calls,
// groups); `mapped_*` and `row_pairs` the same from the plan that writes the map.
enum class ggml_metalium_mul_mat_id_ids_form : uint32_t {
    picks, stick, rows, column, group_rows, group_experts, mapped_rows, mapped_experts, row_pairs
};


// How one reader of a pass takes the operands it shares with other readers of one source node: `reuse` those an earlier
// reader made, `release` them at its end, the last reader of the group.
struct ggml_metalium_operand_reader {
    bool reuse = false;
    bool release = true;
};
using ggml_metalium_mul_mat_id_ids_reader = ggml_metalium_operand_reader;

// The readers of a pass: the nodes `reads` admits, grouped in graph order by `source_of(node)`. A write to the source's
// storage (an in-place op, a SET_ROWS or CPY into it) closes the group.
template <typename Reads, typename Source>
inline std::unordered_map<const ggml_tensor *, ggml_metalium_operand_reader> ggml_metalium_operand_readers(
    ggml_cgraph * graph, Reads && reads, Source && source_of)
{
    std::unordered_map<const ggml_tensor *, ggml_metalium_operand_reader> readers;
    // by storage: the sources over it with an open group, and the group's latest reader
    std::unordered_map<const ggml_tensor *, std::unordered_map<const ggml_tensor *, const ggml_tensor *>> open;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (reads(node)) {
            const ggml_tensor * source = source_of(node);
            const auto [group, opened] = open[ggml_metalium_read_storage(source)].emplace(source, node);
            ggml_metalium_operand_reader & reader = readers[node];
            if (!opened) {
                readers[group->second].release = false;
                reader.reuse = true;
                group->second = node;
            }
        } else if (node->op != GGML_OP_VIEW && node->op != GGML_OP_RESHAPE && node->op != GGML_OP_PERMUTE &&
                   node->op != GGML_OP_TRANSPOSE) {
            open.erase(ggml_metalium_read_storage(node));
        }
    }
    return readers;
}

template <typename Runs>
inline std::unordered_map<const ggml_tensor *, ggml_metalium_operand_reader> ggml_metalium_mul_mat_id_ids_readers(
    ggml_cgraph * graph, Runs && runs)
{
    return ggml_metalium_operand_readers(graph,
        [&](const ggml_tensor * node) { return node->op == GGML_OP_MUL_MAT_ID && runs(node); },
        [](const ggml_tensor * node) { return node->src[2]; });
}

// FLASH_ATTN_EXT readers by mask (src[3]). llama.cpp builds one mask per attention kind, so every windowed layer of a
// decode graph reads the one sliding-window mask node.
template <typename Runs>
inline std::unordered_map<const ggml_tensor *, ggml_metalium_operand_reader> ggml_metalium_decode_mask_readers(
    ggml_cgraph * graph, Runs && runs)
{
    return ggml_metalium_operand_readers(graph,
        [&](const ggml_tensor * node) { return node->op == GGML_OP_FLASH_ATTN_EXT && node->src[3] != nullptr && runs(node); },
        [](const ggml_tensor * node) { return node->src[3]; });
}

// Index operands one pass made of MUL_MAT_ID ids, shared by the readers of a group. The node loop starts and ends with
// none held, also on a fault, so an operand is a temporary of its pass: under capture its DRAM stays reserved with the
// pass's other temporaries and a replay remakes it in place.
template <typename Value>
struct ggml_metalium_mul_mat_id_ids_pass {
    std::unordered_map<const ggml_tensor *, ggml_metalium_mul_mat_id_ids_reader> readers;

    ggml_metalium_mul_mat_id_ids_reader begin(const ggml_tensor * node)
    {
        const auto it = readers.find(node);
        const ggml_metalium_mul_mat_id_ids_reader reader = it != readers.end() ? it->second : ggml_metalium_mul_mat_id_ids_reader{};
        if (!reader.reuse) {
            drop(node->src[2]);
        }
        return reader;
    }

    template <typename Build>
    Value operand(const ggml_tensor * ids, ggml_metalium_mul_mat_id_ids_form form, uint32_t a, uint32_t b, Build && build,
                  uint32_t c = 0)
    {
        const key key_of{ids, form, a, b, c};
        if (const auto it = operands.find(key_of); it != operands.end()) {
            return it->second;
        }
        Value value = build();
        operands.emplace(key_of, value);
        return value;
    }

    void end(const ggml_tensor * node, const ggml_metalium_mul_mat_id_ids_reader & reader)
    {
        if (reader.release) {
            drop(node->src[2]);
        }
    }

    template <typename Build>
    Value call_rows(const ggml_tensor * ids, const ggml_tensor * b, uint32_t call, uint32_t per_call, uint32_t fold,
                    uint32_t width, Build && build)
    {
        const rows_key key_of{ids, b, call, per_call, fold, width};
        if (const auto it = rows.find(key_of); it != rows.end()) {
            return it->second;
        }
        Value value = build();
        rows.emplace(key_of, value);
        return value;
    }

    void clear()
    {
        operands.clear();
        rows.clear();
    }

private:
    using key = std::tuple<const ggml_tensor *, ggml_metalium_mul_mat_id_ids_form, uint32_t, uint32_t, uint32_t>;
    using rows_key = std::tuple<const ggml_tensor *, const ggml_tensor *, uint32_t, uint32_t, uint32_t, uint32_t>;

    void drop(const ggml_tensor * ids)
    {
        for (auto it = operands.begin(); it != operands.end(); ) {
            it = std::get<0>(it->first) == ids ? operands.erase(it) : std::next(it);
        }
        for (auto it = rows.begin(); it != rows.end(); ) {
            it = std::get<0>(it->first) == ids ? rows.erase(it) : std::next(it);
        }
    }

    std::map<key, Value> operands;
    std::map<rows_key, Value> rows;
};

// Static window masks one pass prepared for the static explicit-mask call (floored, padded to the cache capacity,
// repeated over the query heads), shared by the readers of one mask node. Lifetime as
// ggml_metalium_mul_mat_id_ids_pass: a temporary of its pass.
template <typename Value>
struct ggml_metalium_decode_mask_pass {
    std::unordered_map<const ggml_tensor *, ggml_metalium_operand_reader> readers;

    ggml_metalium_operand_reader begin(const ggml_tensor * node)
    {
        const auto it = readers.find(node);
        const ggml_metalium_operand_reader reader = it != readers.end() ? it->second : ggml_metalium_operand_reader{};
        if (!reader.reuse) {
            drop(node->src[3]);
        }
        return reader;
    }

    template <typename Build>
    Value prepared(const ggml_tensor * mask, uint32_t query_heads, uint32_t capacity, Build && build)
    {
        const key key_of{mask, query_heads, capacity};
        if (const auto it = masks.find(key_of); it != masks.end()) {
            return it->second;
        }
        Value value = build();
        masks.emplace(key_of, value);
        return value;
    }

    void end(const ggml_tensor * node, const ggml_metalium_operand_reader & reader)
    {
        if (reader.release) {
            drop(node->src[3]);
        }
    }

    void clear() { masks.clear(); }

private:
    using key = std::tuple<const ggml_tensor *, uint32_t, uint32_t>;

    void drop(const ggml_tensor * mask)
    {
        for (auto it = masks.begin(); it != masks.end(); ) {
            it = std::get<0>(it->first) == mask ? masks.erase(it) : std::next(it);
        }
    }

    std::map<key, Value> masks;
};

// The one-time transpose of an expert stack runs one expert at a time into a whole destination (widen block-float to
// BFLOAT16, transpose, narrow), each step releasing its input before the next allocates. The DRAM beyond source and
// destination is two copies of ONE expert at the wider of the stack's tile and a BFLOAT16 tile, whatever the expert
// count.
inline uint64_t ggml_metalium_expert_stack_transpose_transient_bytes(uint64_t tiles_per_expert, uint64_t stack_tile_bytes)
{
    return 2 * tiles_per_expert * std::max<uint64_t>(stack_tile_bytes, GGML_METALIUM_TILE_BYTES_BFLOAT16);
}

inline uint64_t ggml_metalium_expert_stack_transpose_peak_bytes(
    uint64_t tiles_per_expert,
    uint64_t experts,
    uint64_t stack_tile_bytes,
    uint64_t destination_tile_bytes)
{
    return experts * tiles_per_expert * destination_tile_bytes +
        ggml_metalium_expert_stack_transpose_transient_bytes(tiles_per_expert, stack_tile_bytes);
}
