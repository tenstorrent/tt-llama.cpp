// SPDX-License-Identifier: MIT

#include <cstdint>

// The reader of the fused SSM_SCAN program (ssm_scan_fused.cpp). Once, the reduce's selectors and its ones column, the
// state row of every sequence and the A value of every head of this core. Then per sequence b, per token t and per
// 32-channel unit of this core: at a head's first unit the head's dt and A columns, at a group's first unit the group's
// B and C rows, the unit's x columns and, at the first token, its state tiles. A token's x, dt, B and C are gathered
// once into the values buffer; the next token's reads are issued before this token's tiles are pushed. Every operand is
// read in 64 B DRAM blocks (the read alignment) and widened to FLOAT32 bits; the compute reads every tile here as FLOAT32.
// In the rows form (one token of one sequence, x, B and C in runs of 32 that start a tile row) x and the groups' B and C
// are read as two face rows a run into their own staging, not through the element gather (per element address math).
//
// Channel c = h * head_dim + v of unit u = c / 32. A unit's d_state / 32 state tiles hold its 32 channels whole: in the
// store's fold, tile i row r is channel (32 i + r) / (d_state / 32) of the unit at k block r % (d_state / 32); in a plain
// state's [rows, n_head, head_dim, d_state] tiles, tile i row r is channel r at k block i.
//
// Compile args: named (below), then the TensorAccessorArgs of x, dt, A, B, C, the ids and the state source.
// Runtime args: the addresses of x, dt, A, B, C, the ids and the state source, the first unit, one past the last.

namespace {

constexpr uint32_t cb_state = 0, cb_x = 1, cb_dt = 2, cb_a = 3, cb_b = 6, cb_c = 7, cb_sel = 8, cb_ones = 9;
constexpr uint32_t cb_gate = 14, cb_dcol = 15;   // the gate form: x and z columns, the D column
constexpr uint32_t cb_staging = 24, cb_values = 25, cb_index = 27, cb_rows = 28;   // plain L1 scratch, never pushed
constexpr uint32_t tile_bytes = 4096;                                // a FLOAT32 tile
constexpr uint32_t block_bytes = 64;                                 // the DRAM read alignment
constexpr uint32_t staging_blocks = tile_bytes / block_bytes;
constexpr uint32_t one = 0x3f800000;                                 // 1.0f
constexpr uint32_t none = 0xffffffff;

// Element (r, c) of a 32 x 32 tile: face (r / 16) * 2 + c / 16, at (r % 16) * 16 + c % 16 in the face.
constexpr uint32_t tile_element(uint32_t r, uint32_t c) { return ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16; }

// An operand as its device tensor holds it: the element size, TILE or ROW_MAJOR pages, the tensor's last two logical
// dims (every higher dim is a run of whole pages), the operand's first element in the tensor's flat order and its
// token and sequence strides there.
struct operand_layout {
    uint32_t elem;
    uint32_t tiled;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t first;
    uint32_t token;
    uint32_t seq;
};

// The page of the tensor's flat element and the element's byte offset in it.
inline void locate(const operand_layout & op, uint32_t flat, uint32_t & page, uint32_t & offset) {
    const uint32_t i0 = flat % op.ne0, rows = flat / op.ne0;
    if (!op.tiled) {
        page = rows;
        offset = i0 * op.elem;
        return;
    }
    const uint32_t i1 = rows % op.ne1, slab = rows / op.ne1;
    page = (slab * ((op.ne1 + 31) / 32) + i1 / 32) * ((op.ne0 + 31) / 32) + i0 / 32;
    offset = tile_element(i1 % 32, i0 % 32) * op.elem;
}

// A run of an operand's elements, flat elements [flat, flat + n) of its tensor, gathered into words [word, word + n).
struct run {
    uint32_t operand;
    uint32_t flat;
    uint32_t n;
    uint32_t word;
};

// Runs read through the staging buffer: each 64 B block that holds some of a run's elements is read once per round
// (the block of the element before it in the run, or the start of the run or of the round, is another block),
// staging_blocks per round, one barrier per round. issue() reads the next round; complete() waits for it, widens its
// elements into the words (a 16-bit element is BFLOAT16, its upper half) and reads the rounds left.
template <uint32_t max_runs>
struct gather_batch {
    run runs[max_runs];
    uint32_t count = 0;
    uint32_t next_run = 0, next_element = 0;     // where the next round starts
    uint32_t round_run = 0, round_element = 0;   // where the round in staging starts

    void reset() { count = next_run = next_element = round_run = round_element = 0; }

    void add(uint32_t operand, uint32_t flat, uint32_t n, uint32_t word) { runs[count++] = {operand, flat, n, word}; }

    template <typename Layouts, typename Read>
    void issue(const Layouts & layouts, uint32_t staging, const Read & read) {
        round_run = next_run;
        round_element = next_element;
        uint32_t blocks = 0;
        for (; next_run < count; ++next_run, next_element = 0) {
            const run & r = runs[next_run];
            uint32_t last_page = none, last_block = none;
            for (; next_element < r.n; ++next_element) {
                uint32_t page = 0, offset = 0;
                locate(layouts[r.operand], r.flat + next_element, page, offset);
                const uint32_t block = offset & ~(block_bytes - 1);
                if (page != last_page || block != last_block) {
                    if (blocks == staging_blocks) {
                        return;
                    }
                    read(r.operand, page, block, staging + blocks * block_bytes);
                    ++blocks;
                    last_page = page;
                    last_block = block;
                }
            }
        }
    }

    template <typename Layouts, typename Read>
    void complete(const Layouts & layouts, uint32_t staging, volatile tt_l1_ptr uint32_t * words, const Read & read) {
        while (true) {
            noc_async_read_barrier();
            uint32_t blocks = 0;
            for (uint32_t i = round_run, e = round_element; i < count && (i < next_run || (i == next_run && e < next_element)); ++i, e = 0) {
                const run & r = runs[i];
                const operand_layout & op = layouts[r.operand];
                const uint32_t end = i == next_run ? next_element : r.n;
                uint32_t last_page = none, last_block = none;
                for (; e < end; ++e) {
                    uint32_t page = 0, offset = 0;
                    locate(op, r.flat + e, page, offset);
                    const uint32_t block = offset & ~(block_bytes - 1);
                    if (page != last_page || block != last_block) {
                        ++blocks;
                        last_page = page;
                        last_block = block;
                    }
                    const uint32_t addr = staging + (blocks - 1) * block_bytes + (offset - block);
                    words[r.word + e] = op.elem == 4 ? *reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr)
                                                     : uint32_t(*reinterpret_cast<volatile tt_l1_ptr uint16_t *>(addr)) << 16;
                }
            }
            if (next_run == count) {
                return;
            }
            issue(layouts, staging, read);
        }
    }
};

// Zero `bytes` of L1 from addr by reads of the core's zeros region; the caller waits on the read barrier.
inline void zero_l1(uint32_t addr, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, addr + done, MEM_ZEROS_SIZE);
    }
}

inline volatile tt_l1_ptr uint32_t * words_at(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t d_state = get_named_compile_time_arg_val("d_state");
    constexpr uint32_t head_dim = get_named_compile_time_arg_val("head_dim");
    constexpr uint32_t heads_per_group = get_named_compile_time_arg_val("heads_per_group");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t seqs = get_named_compile_time_arg_val("seqs");
    constexpr uint32_t tiles_per_unit = d_state / 32;
    constexpr bool plain = get_named_compile_time_arg_val("state_plain") == 1;
    constexpr uint32_t group_tiles = plain ? tiles_per_unit : 1;
    constexpr uint32_t state_elem = get_named_compile_time_arg_val("state_elem");
    constexpr uint32_t state_rows = get_named_compile_time_arg_val("state_rows");
    constexpr uint32_t units_per_row = get_named_compile_time_arg_val("units_per_row");
    constexpr bool rows = get_named_compile_time_arg_val("rows") == 1;
    // The rows form in a store with FLOAT32 B and C whose d_state blocks repeat within a face (16 % (d_state / 32) == 0):
    // a core of one group reads B's and C's runs straight into its B / C tiles' first rows and replicates them there.
    constexpr bool direct_bc = rows && !plain && 16 % tiles_per_unit == 0 && get_named_compile_time_arg_val("b_elem") == 4 &&
                               get_named_compile_time_arg_val("c_elem") == 4;
    constexpr uint32_t operand_x = 0, operand_dt = 1, operand_a = 2, operand_b = 3, operand_c = 4, operand_ids = 5;
    constexpr uint32_t operand_z = 6, operand_d = 7;
    constexpr bool gate = get_named_compile_time_arg_val("gate") == 1;
    constexpr operand_layout layouts[] = {
        {get_named_compile_time_arg_val("x_elem"), get_named_compile_time_arg_val("x_tiled"), get_named_compile_time_arg_val("x_ne0"),
         get_named_compile_time_arg_val("x_ne1"), get_named_compile_time_arg_val("x_first"), get_named_compile_time_arg_val("x_token"),
         get_named_compile_time_arg_val("x_seq")},
        {get_named_compile_time_arg_val("dt_elem"), get_named_compile_time_arg_val("dt_tiled"), get_named_compile_time_arg_val("dt_ne0"),
         get_named_compile_time_arg_val("dt_ne1"), get_named_compile_time_arg_val("dt_first"), get_named_compile_time_arg_val("dt_token"),
         get_named_compile_time_arg_val("dt_seq")},
        {get_named_compile_time_arg_val("a_elem"), get_named_compile_time_arg_val("a_tiled"), get_named_compile_time_arg_val("a_ne0"),
         get_named_compile_time_arg_val("a_ne1"), get_named_compile_time_arg_val("a_first"), get_named_compile_time_arg_val("a_token"),
         get_named_compile_time_arg_val("a_seq")},
        {get_named_compile_time_arg_val("b_elem"), get_named_compile_time_arg_val("b_tiled"), get_named_compile_time_arg_val("b_ne0"),
         get_named_compile_time_arg_val("b_ne1"), get_named_compile_time_arg_val("b_first"), get_named_compile_time_arg_val("b_token"),
         get_named_compile_time_arg_val("b_seq")},
        {get_named_compile_time_arg_val("c_elem"), get_named_compile_time_arg_val("c_tiled"), get_named_compile_time_arg_val("c_ne0"),
         get_named_compile_time_arg_val("c_ne1"), get_named_compile_time_arg_val("c_first"), get_named_compile_time_arg_val("c_token"),
         get_named_compile_time_arg_val("c_seq")},
        {get_named_compile_time_arg_val("ids_elem"), get_named_compile_time_arg_val("ids_tiled"), get_named_compile_time_arg_val("ids_ne0"),
         get_named_compile_time_arg_val("ids_ne1"), get_named_compile_time_arg_val("ids_first"), get_named_compile_time_arg_val("ids_token"),
         get_named_compile_time_arg_val("ids_seq")},
        {get_named_compile_time_arg_val("z_elem"), get_named_compile_time_arg_val("z_tiled"), get_named_compile_time_arg_val("z_ne0"),
         get_named_compile_time_arg_val("z_ne1"), get_named_compile_time_arg_val("z_first"), 0, 0},
        {get_named_compile_time_arg_val("d_elem"), get_named_compile_time_arg_val("d_tiled"), get_named_compile_time_arg_val("d_ne0"),
         get_named_compile_time_arg_val("d_ne1"), get_named_compile_time_arg_val("d_first"), 0, 0},
    };

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto dt_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto a_args = TensorAccessorArgs<dt_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    const auto x_acc = TensorAccessor(x_args, get_arg_val<uint32_t>(0), get_named_compile_time_arg_val("x_page"));
    const auto dt_acc = TensorAccessor(dt_args, get_arg_val<uint32_t>(1), get_named_compile_time_arg_val("dt_page"));
    const auto a_acc = TensorAccessor(a_args, get_arg_val<uint32_t>(2), get_named_compile_time_arg_val("a_page"));
    const auto b_acc = TensorAccessor(b_args, get_arg_val<uint32_t>(3), get_named_compile_time_arg_val("b_page"));
    const auto c_acc = TensorAccessor(c_args, get_arg_val<uint32_t>(4), get_named_compile_time_arg_val("c_page"));
    const auto ids_acc = TensorAccessor(ids_args, get_arg_val<uint32_t>(5), get_named_compile_time_arg_val("ids_page"));
    const auto state_acc = TensorAccessor(state_args, get_arg_val<uint32_t>(6), get_named_compile_time_arg_val("state_page"));
    constexpr auto z_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto d_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    const auto z_acc = TensorAccessor(z_args, get_arg_val<uint32_t>(9), get_named_compile_time_arg_val("z_page"));
    const auto d_acc = TensorAccessor(d_args, get_arg_val<uint32_t>(10), get_named_compile_time_arg_val("d_page"));
    const uint32_t unit_first = get_arg_val<uint32_t>(7);
    const uint32_t unit_last = get_arg_val<uint32_t>(8);
    auto read = [&](uint32_t operand, uint32_t page, uint32_t block, uint32_t dst) {
        switch (operand) {
            case operand_x: noc_async_read(x_acc.get_noc_addr(page, block), dst, block_bytes); break;
            case operand_dt: noc_async_read(dt_acc.get_noc_addr(page, block), dst, block_bytes); break;
            case operand_a: noc_async_read(a_acc.get_noc_addr(page, block), dst, block_bytes); break;
            case operand_b: noc_async_read(b_acc.get_noc_addr(page, block), dst, block_bytes); break;
            case operand_c: noc_async_read(c_acc.get_noc_addr(page, block), dst, block_bytes); break;
            case operand_z: noc_async_read(z_acc.get_noc_addr(page, block), dst, block_bytes); break;
            case operand_d: noc_async_read(d_acc.get_noc_addr(page, block), dst, block_bytes); break;
            default: noc_async_read(ids_acc.get_noc_addr(page, block), dst, block_bytes); break;
        }
    };

    const uint32_t staging = get_write_ptr(cb_staging);
    const uint32_t row_staging = (get_write_ptr(cb_rows) + block_bytes - 1) & ~(block_bytes - 1);   // 64 B aligned
    volatile tt_l1_ptr uint32_t * values = words_at(get_write_ptr(cb_values));
    volatile tt_l1_ptr uint32_t * index = words_at(get_write_ptr(cb_index));

    // The dt and A column tiles carry their values in column 0 and start from zero, as do the constants. The x columns and
    // the gate form's columns are not cleared: the compute reads x * dt' through a column-0 broadcast and takes y from
    // column 0, so whatever their other columns hold never reaches a result.
    zero_l1(get_write_ptr(cb_dt), tile_bytes);
    zero_l1(get_write_ptr(cb_a), tile_bytes);
    zero_l1(get_write_ptr(cb_sel), tiles_per_unit * tile_bytes);
    zero_l1(get_write_ptr(cb_ones), tile_bytes);
    noc_async_read_barrier();

    // The unit's channel of row r of state tile i (0 .. 31).
    auto channel = [](uint32_t i, uint32_t r) { return plain ? r : (32 * i + r) / tiles_per_unit; };
    // The d_state block of row r of state tile i.
    auto k_block = [](uint32_t i, uint32_t r) { return plain ? i : r % tiles_per_unit; };

    // Selector i takes row r of a unit's tile i to its channel: element (channel, r) is 1. The ones column sums a row.
    cb_reserve_back(cb_sel, tiles_per_unit);
    for (uint32_t i = 0; i < tiles_per_unit; ++i) {
        volatile tt_l1_ptr uint32_t * selector = words_at(get_write_ptr(cb_sel) + i * tile_bytes);
        for (uint32_t r = 0; r < 32; ++r) {
            selector[tile_element(channel(i, r), r)] = one;
        }
    }
    cb_push_back(cb_sel, tiles_per_unit);
    cb_reserve_back(cb_ones, 1);
    for (uint32_t r = 0; r < 32; ++r) {
        words_at(get_write_ptr(cb_ones))[tile_element(r, 0)] = one;
    }
    cb_push_back(cb_ones, 1);

    // The heads and groups of this core's units; a token's values are its x (32 per unit), dt (per head), B and C (per
    // group) in that order, the index words the ids and A (per head).
    const uint32_t head_first = unit_first * 32 / head_dim, heads = (unit_last - 1) * 32 / head_dim + 1 - head_first;
    const uint32_t group_first = head_first / heads_per_group;
    const uint32_t groups = (head_first + heads - 1) / heads_per_group + 1 - group_first;
    const uint32_t x_words = 0, dt_words = 32 * (unit_last - unit_first), b_words = dt_words + heads;
    const uint32_t c_words = b_words + groups * d_state;
    const uint32_t z_words = c_words + groups * d_state;   // the gate form's z, 32 a unit
    constexpr bool direct = direct_bc;
    // A group's runs of B and C straight into its tiles' first rows (two face-row blocks a run), issued; the caller waits.
    auto read_bc_rows = [&](uint32_t g, uint32_t b_base, uint32_t c_base) {
        for (uint32_t j = 0; j < tiles_per_unit; ++j) {
            for (const uint32_t operand : {operand_b, operand_c}) {
                uint32_t page = 0, offset = 0;
                locate(layouts[operand], layouts[operand].first + g * d_state + 32 * j, page, offset);
                const uint32_t base = (operand == operand_b ? b_base : c_base) + j * block_bytes;
                read(operand, page, offset, base);
                read(operand, page, offset + 1024, base + 1024);
            }
        }
    };

    gather_batch<5> batch;   // x, dt, B, C and the gate form's z
    batch.add(operand_ids, layouts[operand_ids].first, seqs, 0);
    batch.add(operand_a, layouts[operand_a].first + head_first, heads, seqs);
    if constexpr (gate) {
        batch.add(operand_d, layouts[operand_d].first + head_first, heads, seqs + heads);   // D after A
    }
    batch.issue(layouts, staging, read);
    batch.complete(layouts, staging, index, read);

    // A token's runs: elements p of (b, t) at first + b seq + t token + p in the operand's flat order.
    auto token_runs = [&](uint32_t b, uint32_t t) {
        auto flat = [&](uint32_t operand, uint32_t p) { return layouts[operand].first + b * layouts[operand].seq + t * layouts[operand].token + p; };
        batch.reset();
        if constexpr (rows) {
            // x, B and C: runs of 32 starting a tile row, two face-row blocks each, into the rows staging in run order
            uint32_t slot = row_staging;
            auto read_run = [&](uint32_t operand, uint32_t first) {
                uint32_t page = 0, offset = 0;
                locate(layouts[operand], first, page, offset);
                read(operand, page, offset & ~(block_bytes - 1), slot);
                read(operand, page, (offset + 256 * layouts[operand].elem) & ~(block_bytes - 1), slot + block_bytes);
                slot += 2 * block_bytes;
            };
            for (uint32_t u = unit_first; u < unit_last; ++u) {
                read_run(operand_x, flat(operand_x, u * 32));
            }
            if constexpr (gate) {
                for (uint32_t u = unit_first; u < unit_last; ++u) {
                    read_run(operand_z, layouts[operand_z].first + u * 32);
                }
            }
            if constexpr (direct) {
                // the first group's B and C runs to rows 0 .. d_state / 32 - 1 of its B / C tiles
                cb_reserve_back(cb_b, 1);
                cb_reserve_back(cb_c, 1);
                read_bc_rows(group_first, get_write_ptr(cb_b), get_write_ptr(cb_c));
            } else {
                for (uint32_t g = 0; g < groups; ++g) {
                    for (uint32_t j = 0; j < d_state / 32; ++j) {
                        read_run(operand_b, flat(operand_b, (group_first + g) * d_state + 32 * j));
                        read_run(operand_c, flat(operand_c, (group_first + g) * d_state + 32 * j));
                    }
                }
            }
            batch.add(operand_dt, flat(operand_dt, head_first), heads, dt_words);
        } else {
            batch.add(operand_x, flat(operand_x, unit_first * 32), 32 * (unit_last - unit_first), x_words);
            batch.add(operand_dt, flat(operand_dt, head_first), heads, dt_words);
            batch.add(operand_b, flat(operand_b, group_first * d_state), groups * d_state, b_words);
            batch.add(operand_c, flat(operand_c, group_first * d_state), groups * d_state, c_words);
            if constexpr (gate) {
                batch.add(operand_z, layouts[operand_z].first + unit_first * 32, 32 * (unit_last - unit_first), z_words);
            }
        }
        batch.issue(layouts, staging, read);
    };

    // A column tile: value[r] in column 0 of row r.
    auto push_column = [](uint32_t cb, uint32_t tile, auto value) {
        tt_l1_ptr uint32_t * column = reinterpret_cast<tt_l1_ptr uint32_t *>(get_write_ptr(cb) + tile * tile_bytes);
        for (uint32_t r = 0; r < 32; ++r) {
            column[tile_element(r, 0)] = value(r);
        }
    };
    // A group's B or C rows from its values: row r of tile t is d_state block k_block(t, r).
    // Row r of a B / C tile is d_state block k_block(t, r), so the rows repeat with period p (tiles_per_unit in the store
    // fold, 1 in a plain state's tiles). Where p divides 16 the first p rows are copied from the values and the rest are
    // L1-to-L1 copies on the NoC: rows [0, n) to [n, 2n) of faces 0 and 1 while n < 16, then faces 0 and 1 to 2 and 3.
    // Rows [0, period) of a tile to every row: rows [0, n) to [n, 2n) of faces 0 and 1 while n < 16, then faces 0 and 1
    // to 2 and 3, L1-to-L1 on the NoC (period divides 16).
    auto replicate_rows = [](uint32_t base, uint32_t period) {
        constexpr uint32_t face_bytes = 1024, row_bytes = 64;
        for (uint32_t n = period; n < 16; n *= 2) {
            noc_async_read(get_noc_addr(base), base + n * row_bytes, n * row_bytes);
            noc_async_read(get_noc_addr(base + face_bytes), base + face_bytes + n * row_bytes, n * row_bytes);
            noc_async_read_barrier();
        }
        noc_async_read(get_noc_addr(base), base + 2 * face_bytes, 2 * face_bytes);
        noc_async_read_barrier();
    };
    auto push_rows = [&](uint32_t cb, uint32_t first_word) {
        constexpr uint32_t period = plain ? 1 : tiles_per_unit;
        cb_reserve_back(cb, group_tiles);
        for (uint32_t t = 0; t < group_tiles; ++t) {
            const uint32_t base = get_write_ptr(cb) + t * tile_bytes;
            tt_l1_ptr uint32_t * tile = reinterpret_cast<tt_l1_ptr uint32_t *>(base);
            const tt_l1_ptr uint32_t * from = const_cast<const tt_l1_ptr uint32_t *>(values) + first_word;
            const uint32_t built = 16 % period == 0 ? period : 32;
            for (uint32_t r = 0; r < built; ++r) {
                const tt_l1_ptr uint32_t * src = from + k_block(t, r) * 32;
                tt_l1_ptr uint32_t * lo = tile + tile_element(r, 0);
                tt_l1_ptr uint32_t * hi = tile + tile_element(r, 16);
                for (uint32_t col = 0; col < 16; ++col) {
                    lo[col] = src[col];
                    hi[col] = src[16 + col];
                }
            }
            if (built < 32) {
                replicate_rows(base, period);
            }
        }
        cb_push_back(cb, group_tiles);
    };

    token_runs(0, 0);
    for (uint32_t b = 0; b < seqs; ++b) {
        // The state row this sequence reads: ids[b], bounded to the state's rows.
        const uint32_t row = index[b] < state_rows ? index[b] : state_rows - 1;
        for (uint32_t t = 0; t < tokens; ++t) {
            // This token's values, then the next token's first round of reads while this token's tiles are pushed.
            batch.complete(layouts, staging, values, read);
            if constexpr (rows) {
                // the runs' values, widened, in the gather's word layout (the barrier above covered their reads)
                uint32_t slot = row_staging;
                auto take_run = [&](uint32_t operand, uint32_t first, uint32_t word) {
                    uint32_t page = 0, offset = 0;
                    locate(layouts[operand], first, page, offset);
                    const uint32_t lead = offset & (block_bytes - 1);
                    tt_l1_ptr uint32_t * out = const_cast<tt_l1_ptr uint32_t *>(values) + word;
                    if (layouts[operand].elem == 4) {
                        const tt_l1_ptr uint32_t * lo = reinterpret_cast<const tt_l1_ptr uint32_t *>(slot + lead);
                        const tt_l1_ptr uint32_t * hi = reinterpret_cast<const tt_l1_ptr uint32_t *>(slot + block_bytes + lead);
                        for (uint32_t c = 0; c < 16; ++c) {
                            out[c] = lo[c];
                            out[16 + c] = hi[c];
                        }
                    } else {
                        const tt_l1_ptr uint16_t * lo = reinterpret_cast<const tt_l1_ptr uint16_t *>(slot + lead);
                        const tt_l1_ptr uint16_t * hi = reinterpret_cast<const tt_l1_ptr uint16_t *>(slot + block_bytes + lead);
                        for (uint32_t c = 0; c < 16; ++c) {
                            out[c] = uint32_t(lo[c]) << 16;
                            out[16 + c] = uint32_t(hi[c]) << 16;
                        }
                    }
                    slot += 2 * block_bytes;
                };
                for (uint32_t u = unit_first; u < unit_last; ++u) {
                    take_run(operand_x, layouts[operand_x].first + u * 32, x_words + (u - unit_first) * 32);
                }
                if constexpr (gate) {
                    for (uint32_t u = unit_first; u < unit_last; ++u) {
                        take_run(operand_z, layouts[operand_z].first + u * 32, z_words + (u - unit_first) * 32);
                    }
                }
                if (direct) {
                    replicate_rows(get_write_ptr(cb_b), tiles_per_unit);
                    replicate_rows(get_write_ptr(cb_c), tiles_per_unit);
                    cb_push_back(cb_b, 1);
                    cb_push_back(cb_c, 1);
                }
                for (uint32_t g = 0; g < (direct ? 0 : groups); ++g) {
                    for (uint32_t j = 0; j < d_state / 32; ++j) {
                        take_run(operand_b, layouts[operand_b].first + (group_first + g) * d_state + 32 * j, b_words + g * d_state + 32 * j);
                        take_run(operand_c, layouts[operand_c].first + (group_first + g) * d_state + 32 * j, c_words + g * d_state + 32 * j);
                    }
                }
            }
            if (b != seqs - 1 || t != tokens - 1) {
                token_runs(t + 1 == tokens ? b + 1 : b, t + 1 == tokens ? 0 : t + 1);
            }
            uint32_t head = none, group = none;
            for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
                const uint32_t unit_head = unit * 32 / head_dim;
                if (unit_head != head) {
                    head = unit_head;
                    cb_reserve_back(cb_dt, 1);
                    push_column(cb_dt, 0, [&](uint32_t) { return values[dt_words + head - head_first]; });
                    cb_push_back(cb_dt, 1);
                    cb_reserve_back(cb_a, 1);
                    push_column(cb_a, 0, [&](uint32_t) { return index[seqs + head - head_first]; });
                    cb_push_back(cb_a, 1);
                }
                if (head / heads_per_group != group) {
                    group = head / heads_per_group;
                    if constexpr (direct) {
                        // the first group's tiles were pushed with the values; a later group's read here
                        if (group != group_first) {
                            cb_reserve_back(cb_b, 1);
                            cb_reserve_back(cb_c, 1);
                            read_bc_rows(group, get_write_ptr(cb_b), get_write_ptr(cb_c));
                            noc_async_read_barrier();
                            replicate_rows(get_write_ptr(cb_b), tiles_per_unit);
                            replicate_rows(get_write_ptr(cb_c), tiles_per_unit);
                            cb_push_back(cb_b, 1);
                            cb_push_back(cb_c, 1);
                        }
                    } else {
                        push_rows(cb_b, b_words + (group - group_first) * d_state);
                        push_rows(cb_c, c_words + (group - group_first) * d_state);
                    }
                }

                // The unit's state tiles at the first token, issued before its column tiles are built. A 16-bit
                // (BFLOAT16) source lands in the upper half of the page and widens in place after the reads.
                uint32_t state_base = 0;
                if (t == 0) {
                    cb_reserve_back(cb_state, tiles_per_unit);
                    state_base = get_write_ptr(cb_state);
                    for (uint32_t i = 0; i < tiles_per_unit; ++i) {
                        const uint32_t page = (row * units_per_row + unit) * tiles_per_unit + i;
                        const uint32_t landing = state_elem == 4 ? state_base + i * tile_bytes : state_base + i * tile_bytes + tile_bytes / 2;
                        noc_async_read(state_acc.get_noc_addr(page, 0), landing, 32 * 32 * state_elem);
                    }
                }

                cb_reserve_back(cb_x, tiles_per_unit);
                for (uint32_t i = 0; i < tiles_per_unit; ++i) {
                    push_column(cb_x, i, [&](uint32_t r) { return values[x_words + (unit - unit_first) * 32 + channel(i, r)]; });
                }
                cb_push_back(cb_x, tiles_per_unit);
                if constexpr (gate) {
                    // the unit's x and z columns (channel c in row c) and its head's D column
                    cb_reserve_back(cb_gate, 2);
                    push_column(cb_gate, 0, [&](uint32_t r) { return values[x_words + (unit - unit_first) * 32 + r]; });
                    push_column(cb_gate, 1, [&](uint32_t r) { return values[z_words + (unit - unit_first) * 32 + r]; });
                    cb_push_back(cb_gate, 2);
                    cb_reserve_back(cb_dcol, 1);
                    push_column(cb_dcol, 0, [&](uint32_t) { return index[seqs + heads + head - head_first]; });
                    cb_push_back(cb_dcol, 1);
                }

                if (t == 0) {
                    const uint32_t base = state_base;
                    noc_async_read_barrier();   // word e of a widened tile overwrites halfwords below e, already read
                    if constexpr (state_elem == 2) {
                        for (uint32_t i = 0; i < tiles_per_unit; ++i) {
                            volatile tt_l1_ptr uint32_t * tile = words_at(base + i * tile_bytes);
                            volatile tt_l1_ptr uint16_t * source =
                                reinterpret_cast<volatile tt_l1_ptr uint16_t *>(base + i * tile_bytes + tile_bytes / 2);
                            for (uint32_t e = 0; e < 1024; ++e) {
                                tile[e] = uint32_t(source[e]) << 16;
                            }
                        }
                    }
                    cb_push_back(cb_state, tiles_per_unit);
                }
            }
        }
    }
}
