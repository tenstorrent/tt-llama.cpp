// SPDX-License-Identifier: MIT

#include <cstdint>

// The reader of the fused GDN step (gdn_step_fused.cpp). Once: this core's values widened to FLOAT32 bits (a 16-bit
// element is BFLOAT16): per value head of its units the q and k rows of the head's key head (value head h reads key head
// h mod H_k) and the head's g and beta, per unit its 32 v values. Then per value head its raw q and k rows (row 0 of
// S / 32 tiles, k block b in tile b) and its g and beta columns; per unit its v column and its S / 32 state tiles.
// A unit is 32 values of one value head, rows v0 .. v0 + 31 of the head's state M[v][k] (k fastest, ggml's order). The
// store's row fold holds them in S / 32 consecutive pages (whole tiles), row r of tile i being value
// v0 + (32 i + r) / (S / 32) at k block r % (S / 32); the compute takes them value-major, tile b holding k block b with
// value v0 + r in row r (the writer puts them back the same way).
//
// The reads are bulk: each unit's store pages are read whole into a staging area at a 64 B aligned address (Blackhole
// reads DRAM correctly only from a 64 B aligned source into a destination at the same offset mod 64), and the
// value-major tiles are regathered from that copy in L1 face row by face row. A q, k or v operand whose rows are a
// multiple of 32 long and start a tile row is read as 64 B face-row blocks; any other operand, and g and beta, are
// gathered element by element (gather_batch).
//
// Compile args: named (below), then the TensorAccessorArgs of q, k, v, g, beta and the store.
// Runtime args: the addresses of q, k, v, g, beta and the store, the store row, the first unit, one past the last.
//
// The layer form (GDN_LAYER, gdn_step_fused.cpp's layer program) reads the layer's own operands instead: the token's
// channels x, the conv kernel, the conv store's window, alpha, b, dt_bias, A, z and the norm weight, each 32-channel block
// in whole 64 B blocks into its scratch. It tells the core that writes back each key head's q / k window (the core of
// unit 0 of value head kh) that it has read it, so the old window is gone only after every reader has it, builds the new
// windows of the blocks its units write back, and pushes per value head the gate inputs and the q / k taps with their
// kernel taps (tap t in row t, channel in column), per unit the v taps with theirs (channel in row, tap t in column) and
// the state tiles. Last, per value head, it waits until every core of the head has put its sum of squares of the output
// into this core's mailbox, pushes those sums (row 0, one column per core, in core order), then the head's z and norm
// weights.
// Compile args: named (below), then the TensorAccessorArgs of x, the kernel, alpha, b, dt_bias, A, z, w, the conv store
// and the state store. Runtime args: those addresses, the conv row, the state row, the first unit, one past the last,
// then per value head slot of the core the window owner's NoC x and y, whether to tell it, and the head's cores.

namespace {

constexpr uint32_t cb_state = 0, cb_q_raw = 1, cb_k_raw = 2, cb_g = 3, cb_beta = 4, cb_v = 5;
#ifndef GDN_LAYER
constexpr uint32_t cb_staging = 24, cb_values = 25;    // plain L1 scratch, never pushed
constexpr uint32_t cb_pages = 27, cb_rows = 28;        // plain L1 scratch: the units' store pages, the rows' blocks
#else
constexpr uint32_t cb_pages = 24;                      // plain L1 scratch: the units' store pages
#endif
constexpr uint32_t tile_bytes = 4096;                  // a FLOAT32 tile
constexpr uint32_t face_bytes = 1024;
constexpr uint32_t block_bytes = 64;                   // the DRAM read alignment, and a face row of 16 FLOAT32 values
constexpr uint32_t staging_blocks = tile_bytes / block_bytes - 1;   // one block of room to start them 64 B aligned
constexpr uint32_t none = 0xffffffff;

// Element (r, c) of a 32 x 32 tile: face (r / 16) * 2 + c / 16, at (r % 16) * 16 + c % 16 in the face.
constexpr uint32_t tile_element(uint32_t r, uint32_t c) { return ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16; }

// The byte offset of row r's face row of columns 0 .. 15 in a FLOAT32 tile; columns 16 .. 31 are one face later.
constexpr uint32_t face_row(uint32_t r) { return (r / 16) * 2 * face_bytes + (r % 16) * block_bytes; }

constexpr uint32_t align_up(uint32_t addr, uint32_t alignment) { return (addr + alignment - 1) & ~(alignment - 1); }

// An operand as its device tensor holds it: the element size, TILE or ROW_MAJOR pages, the tensor's last two logical
// dims (every higher dim is a run of whole pages) and the operand's first element in the tensor's flat order.
struct operand_layout {
    uint32_t elem;
    uint32_t tiled;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t first;
};

// Whether every 32-element run of the operand that starts at its first element plus a multiple of 32 is one tile row.
constexpr bool reads_rows(const operand_layout & op) { return op.tiled && op.ne0 % 32 == 0 && op.first % 32 == 0; }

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

// Runs read through the staging buffer, as the fused SSM_SCAN reader gathers its operands: each 64 B block that holds
// some of a run's elements is read once per round (the block of the element before it in the run, or the start of the
// run or of the round, is another block), staging_blocks per round, one barrier per round. issue() reads the next
// round; complete() waits for it, widens its elements into the words (a 16-bit element is BFLOAT16, its upper half)
// and reads the rounds left.
template <uint32_t max_runs>
struct gather_batch {
    run runs[max_runs];
    uint32_t count = 0;
    uint32_t next_run = 0, next_element = 0;     // where the next round starts
    uint32_t round_run = 0, round_element = 0;   // where the round in staging starts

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

// Zero `bytes` of L1 from addr (any multiple of 16) by reads of the core's zeros region; the caller waits on the barrier.
inline void zero_l1_bytes(uint32_t addr, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, addr + done, bytes - done < MEM_ZEROS_SIZE ? bytes - done : MEM_ZEROS_SIZE);
    }
}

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

// A column tile: value(r) in column 0 of row r.
template <typename Value>
inline void push_column(uint32_t cb, const Value & value) {
    cb_reserve_back(cb, 1);
    volatile tt_l1_ptr uint32_t * column = words_at(get_write_ptr(cb));
    for (uint32_t r = 0; r < 32; ++r) {
        column[tile_element(r, 0)] = value(r);
    }
    cb_push_back(cb, 1);
}

// The store pages of `units` units from unit_first, whole: unit u's S / 32 pages at `pages` + u S / 32 tiles, one read
// each. The caller waits on the read barrier before the first push_state.
template <uint32_t k_blocks, uint32_t store_pages, typename Accessor>
inline void read_pages(const Accessor & state_acc, uint32_t store_row, uint32_t unit_first, uint32_t units, uint32_t pages) {
    for (uint32_t u = 0; u < units; ++u) {
        for (uint32_t i = 0; i < k_blocks; ++i) {
            const uint32_t page = store_row * store_pages + (unit_first + u) * k_blocks + i;
            noc_async_read(state_acc.get_noc_addr(page), pages + (u * k_blocks + i) * tile_bytes, tile_bytes);
        }
    }
}

// A unit's S / 32 state tiles, value-major, from its pages in L1: row r of tile b is fold row
// (r % values_per_tile) k_blocks + b of the unit's page r / values_per_tile, both face rows of each.
template <uint32_t k_blocks>
inline void push_state(uint32_t unit_pages) {
    constexpr uint32_t values_per_tile = 32 / k_blocks;   // of the store's row fold
    cb_reserve_back(cb_state, k_blocks);
    const uint32_t base = get_write_ptr(cb_state);
    noc_async_read_one_packet_set_state(get_noc_addr(unit_pages), block_bytes);
    for (uint32_t b = 0; b < k_blocks; ++b) {
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t source = unit_pages + (r / values_per_tile) * tile_bytes + face_row((r % values_per_tile) * k_blocks + b);
            const uint32_t target = base + b * tile_bytes + face_row(r);
            noc_async_read_one_packet_with_state(source, target);
            noc_async_read_one_packet_with_state(source + face_bytes, target + face_bytes);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_state, k_blocks);
}

#ifdef GDN_LAYER
constexpr uint32_t cb_gates = 3, cb_qk_taps = 6, cb_qk_kernel = 15, cb_v_taps = 18, cb_v_kernel = 19, cb_total = 22;
constexpr uint32_t cb_z = 27, cb_w = 28, cb_mailbox = 29, cb_scratch = 30, cb_window = 31;   // the last three never pushed
constexpr uint32_t taps = 4;
// A 32-channel block in the scratch: x (two 64 B blocks), the kernel tile's faces 0 and 2 (rows 0 .. 15 and 16 .. 31,
// taps in columns 0 .. 3; a FLOAT32 face's room), the window's 3 fold rows (two 64 B face rows each).
constexpr uint32_t block_x = 0, block_kernel = 2 * block_bytes, block_window = block_kernel + 2 * face_bytes;
constexpr uint32_t channel_block_bytes = block_window + 6 * block_bytes;
constexpr uint32_t window_bytes = 3 * 32 * 4;   // a block's new window: 3 fold rows
constexpr uint32_t taps_page_bytes = 2 * 4 * 16 * 4;   // a q / k block's conv taps page: 2 faces x 4 rows x 16 FLOAT32

// The page of element `flat` of a tiled operand, its 64 B block in the page and its byte offset in that block.
struct element_place {
    uint32_t page;
    uint32_t block;
    uint32_t offset;
};

inline element_place place(const operand_layout & op, uint32_t flat) {
    uint32_t page = 0, offset = 0;
    locate(op, flat, page, offset);
    return {page, offset & ~(block_bytes - 1), offset & (block_bytes - 1)};
}

// The FLOAT32 bits of the element of size `elem` at addr (a 16-bit element is BFLOAT16, its upper half).
inline uint32_t widen(uint32_t elem, uint32_t addr) {
    return elem == 4 ? *reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr)
                     : uint32_t(*reinterpret_cast<volatile tt_l1_ptr uint16_t *>(addr)) << 16;
}

// Channel c (0 .. 31) of a block read from `block`: of a 32-element run read as two 64 B blocks, its element whose
// first sits `offset` bytes into each; of the window, fold word i (3 c + tap); of the kernel, tap t.
inline uint32_t run_value(uint32_t block, uint32_t offset, uint32_t elem, uint32_t c) {
    return widen(elem, block + (c / 16) * block_bytes + offset + (c % 16) * elem);
}

// Word i of a block's window (fold word i = 3 c + tap) in the scratch. Fast feed: by face half, half h's 3 fold rows
// (64 B each) at h * 192 B, so contiguous fold rows land in two reads; else fold f's two face rows at 2 f, 2 f + 1 (flat).
constexpr uint32_t window_word_index(uint32_t i) {
#ifdef GDN_FAST_FEED
    const uint32_t fold = i / 32, column = i % 32;
    return (column / 16) * 48 + fold * 16 + column % 16;
#else
    return i;
#endif
}

inline uint32_t window_value(uint32_t block, uint32_t i) {
    return words_at(block + block_window)[window_word_index(i)];
}

inline uint32_t kernel_value(uint32_t block, uint32_t elem, uint32_t c, uint32_t tap) {
    return widen(elem, block + block_kernel + (c / 16) * face_bytes + ((c % 16) * 16 + tap) * elem);
}

#ifdef GDN_READER_ROWS
// The tile building by face rows through plain pointers, so the loads of a row issue back to back. The data in the
// scratch landed before the read barrier and the tiles are pushed after compiler_fence().
inline void compiler_fence() { asm volatile("" ::: "memory"); }

template <uint32_t elem>
inline uint32_t bits_at(uint32_t addr) {
    if constexpr (elem == 4) {
        return *reinterpret_cast<const tt_l1_ptr uint32_t *>(addr);
    } else {
        return uint32_t(*reinterpret_cast<const tt_l1_ptr uint16_t *>(addr)) << 16;
    }
}

// The window of a block: channel c's taps at words 3 c .. 3 c + 2 of its 3 fold rows (consecutive in the scratch).
inline const tt_l1_ptr uint32_t * window_words(uint32_t block) {
    return reinterpret_cast<const tt_l1_ptr uint32_t *>(block + block_window);
}

// A q / k block's tap and kernel tiles (tap t in row t, channel c in column c): per face of channels, rows 0 .. 3.
template <uint32_t x_elem, uint32_t kernel_elem>
inline void qk_tiles(uint32_t block, uint32_t x_offset, uint32_t tap_addr, uint32_t kernel_addr) {
    const tt_l1_ptr uint32_t * window = window_words(block);
    for (uint32_t h = 0; h < 2; ++h) {
        tt_l1_ptr uint32_t * tap = reinterpret_cast<tt_l1_ptr uint32_t *>(tap_addr) + 256 * h;
        tt_l1_ptr uint32_t * kernel = reinterpret_cast<tt_l1_ptr uint32_t *>(kernel_addr) + 256 * h;
        for (uint32_t t = 0; t + 1 < taps; ++t) {
            for (uint32_t c = 0; c < 16; ++c) {
                tap[16 * t + c] = window[window_word_index(48 * h + 3 * c + t)];
            }
        }
        const uint32_t x = block + block_x + h * block_bytes + x_offset;
        for (uint32_t c = 0; c < 16; ++c) {
            tap[16 * (taps - 1) + c] = bits_at<x_elem>(x + c * x_elem);
        }
        const uint32_t k = block + block_kernel + h * face_bytes;
        for (uint32_t t = 0; t < taps; ++t) {
            for (uint32_t c = 0; c < 16; ++c) {
                kernel[16 * t + c] = bits_at<kernel_elem>(k + (16 * c + t) * kernel_elem);
            }
        }
    }
}

// A unit's v tap and kernel tiles (channel r in row r, tap t in column t): per face of channels, columns 0 .. 3.
template <uint32_t x_elem, uint32_t kernel_elem>
inline void v_tiles(uint32_t block, uint32_t x_offset, uint32_t tap_addr, uint32_t kernel_addr) {
    const tt_l1_ptr uint32_t * window = window_words(block);
    for (uint32_t h = 0; h < 2; ++h) {
        tt_l1_ptr uint32_t * tap = reinterpret_cast<tt_l1_ptr uint32_t *>(tap_addr) + 512 * h;
        tt_l1_ptr uint32_t * kernel = reinterpret_cast<tt_l1_ptr uint32_t *>(kernel_addr) + 512 * h;
        const uint32_t x = block + block_x + h * block_bytes + x_offset;
        const uint32_t k = block + block_kernel + h * face_bytes;
        for (uint32_t r = 0; r < 16; ++r) {
            for (uint32_t t = 0; t + 1 < taps; ++t) {
                tap[16 * r + t] = window[window_word_index(48 * h + 3 * r + t)];
            }
            tap[16 * r + taps - 1] = bits_at<x_elem>(x + r * x_elem);
            for (uint32_t t = 0; t < taps; ++t) {
                kernel[16 * r + t] = bits_at<kernel_elem>(k + (16 * r + t) * kernel_elem);
            }
        }
    }
}

#ifdef GDN_CONV_TAPS
// A q / k block's tap and kernel tiles from the conv taps copy (tap-major, by face: the block's page holds face 0's rows
// 0 .. 3, then face 1's): the window's taps 0 .. 2 into rows 0 .. 2; x into row 3 and the kernel's rows unless they were
// read there whole (x_direct, kernel_direct).
template <uint32_t x_elem>
inline void qk_tiles_taps(uint32_t block, uint32_t x_offset, bool x_direct, bool kernel_direct, uint32_t tap_addr,
                          uint32_t kernel_addr) {
    const tt_l1_ptr uint32_t * window = window_words(block);
#pragma GCC unroll 2
    for (uint32_t h = 0; h < 2; ++h) {
        tt_l1_ptr uint32_t * tap = reinterpret_cast<tt_l1_ptr uint32_t *>(tap_addr) + 256 * h;
        // unrolled: every index a constant, a load and a store a word
#pragma GCC unroll 3
        for (uint32_t t = 0; t + 1 < taps; ++t) {
#pragma GCC unroll 16
            for (uint32_t c = 0; c < 16; ++c) {
                tap[16 * t + c] = window[window_word_index(48 * h + 3 * c + t)];
            }
        }
        if (!x_direct) {
            const uint32_t x = block + block_x + h * block_bytes + x_offset;
            for (uint32_t c = 0; c < 16; ++c) {
                tap[16 * (taps - 1) + c] = bits_at<x_elem>(x + c * x_elem);
            }
        }
        if (!kernel_direct) {
            tt_l1_ptr uint32_t * kernel = reinterpret_cast<tt_l1_ptr uint32_t *>(kernel_addr) + 256 * h;
            const tt_l1_ptr uint32_t * rows = reinterpret_cast<const tt_l1_ptr uint32_t *>(block + block_kernel) + 64 * h;
            for (uint32_t w = 0; w < 16 * taps; ++w) {
                kernel[w] = rows[w];
            }
        }
    }
}
#endif

template <uint32_t x_elem>
inline void new_window_rows(uint32_t block, uint32_t x_offset, uint32_t out) {
    const tt_l1_ptr uint32_t * window = window_words(block);
    tt_l1_ptr uint32_t * next = reinterpret_cast<tt_l1_ptr uint32_t *>(out);
    for (uint32_t c = 0; c < 32; ++c) {
        next[3 * c] = window[window_word_index(3 * c + 1)];
        next[3 * c + 1] = window[window_word_index(3 * c + 2)];
        next[3 * c + 2] = bits_at<x_elem>(block + block_x + (c / 16) * block_bytes + x_offset + (c % 16) * x_elem);
    }
}
#endif

// The new window of a block (build_conv_state's write-back: the window's last two taps, then x) into `out`, in the
// conv store's flat order (channel c's taps at 3 c .. 3 c + 2).
inline void new_window(uint32_t block, uint32_t x_offset, uint32_t x_elem, uint32_t out) {
    volatile tt_l1_ptr uint32_t * window = words_at(out);
    for (uint32_t c = 0; c < 32; ++c) {
        window[3 * c] = window_value(block, 3 * c + 1);
        window[3 * c + 1] = window_value(block, 3 * c + 2);
        window[3 * c + 2] = run_value(block + block_x, x_offset, x_elem, c);
    }
}

#endif

}  // namespace

void kernel_main() {
    constexpr uint32_t head_width = get_named_compile_time_arg_val("head_width");
    constexpr uint32_t k_blocks = head_width / 32;
    constexpr uint32_t key_heads = get_named_compile_time_arg_val("key_heads");
    constexpr uint32_t heads_max = get_named_compile_time_arg_val("heads_max");
    constexpr uint32_t store_pages = get_named_compile_time_arg_val("store_pages");   // the pages of one store row
#ifndef GDN_LAYER
    constexpr uint32_t operand_q = 0, operand_k = 1, operand_v = 2, operand_g = 3, operand_beta = 4;
    constexpr operand_layout layouts[] = {
        {get_named_compile_time_arg_val("q_elem"), get_named_compile_time_arg_val("q_tiled"), get_named_compile_time_arg_val("q_ne0"),
         get_named_compile_time_arg_val("q_ne1"), get_named_compile_time_arg_val("q_first")},
        {get_named_compile_time_arg_val("k_elem"), get_named_compile_time_arg_val("k_tiled"), get_named_compile_time_arg_val("k_ne0"),
         get_named_compile_time_arg_val("k_ne1"), get_named_compile_time_arg_val("k_first")},
        {get_named_compile_time_arg_val("v_elem"), get_named_compile_time_arg_val("v_tiled"), get_named_compile_time_arg_val("v_ne0"),
         get_named_compile_time_arg_val("v_ne1"), get_named_compile_time_arg_val("v_first")},
        {get_named_compile_time_arg_val("g_elem"), get_named_compile_time_arg_val("g_tiled"), get_named_compile_time_arg_val("g_ne0"),
         get_named_compile_time_arg_val("g_ne1"), get_named_compile_time_arg_val("g_first")},
        {get_named_compile_time_arg_val("beta_elem"), get_named_compile_time_arg_val("beta_tiled"),
         get_named_compile_time_arg_val("beta_ne0"), get_named_compile_time_arg_val("beta_ne1"),
         get_named_compile_time_arg_val("beta_first")},
    };
    constexpr bool rows_q = reads_rows(layouts[operand_q]), rows_k = reads_rows(layouts[operand_k]);
    constexpr bool rows_v = reads_rows(layouts[operand_v]);

    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto beta_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<beta_args.next_compile_time_args_offset()>();
    const auto q_acc = TensorAccessor(q_args, get_arg_val<uint32_t>(0), get_named_compile_time_arg_val("q_page"));
    const auto k_acc = TensorAccessor(k_args, get_arg_val<uint32_t>(1), get_named_compile_time_arg_val("k_page"));
    const auto v_acc = TensorAccessor(v_args, get_arg_val<uint32_t>(2), get_named_compile_time_arg_val("v_page"));
    const auto g_acc = TensorAccessor(g_args, get_arg_val<uint32_t>(3), get_named_compile_time_arg_val("g_page"));
    const auto beta_acc = TensorAccessor(beta_args, get_arg_val<uint32_t>(4), get_named_compile_time_arg_val("beta_page"));
    const auto state_acc = TensorAccessor(state_args, get_arg_val<uint32_t>(5), get_named_compile_time_arg_val("store_page"));
    const uint32_t store_row = get_arg_val<uint32_t>(6);
    const uint32_t unit_first = get_arg_val<uint32_t>(7);
    const uint32_t unit_last = get_arg_val<uint32_t>(8);
    auto read = [&](uint32_t operand, uint32_t page, uint32_t block, uint32_t dst) {
        switch (operand) {
            case operand_q: noc_async_read(q_acc.get_noc_addr(page, block), dst, block_bytes); break;
            case operand_k: noc_async_read(k_acc.get_noc_addr(page, block), dst, block_bytes); break;
            case operand_v: noc_async_read(v_acc.get_noc_addr(page, block), dst, block_bytes); break;
            case operand_g: noc_async_read(g_acc.get_noc_addr(page, block), dst, block_bytes); break;
            default: noc_async_read(beta_acc.get_noc_addr(page, block), dst, block_bytes); break;
        }
    };

    // The row and column tiles carry their values in row 0 / column 0 alone and are read only there; they start from
    // zero.
    zero_l1(get_write_ptr(cb_q_raw), k_blocks * tile_bytes);
    zero_l1(get_write_ptr(cb_k_raw), k_blocks * tile_bytes);
#ifdef GDN_KDA
    zero_l1(get_write_ptr(cb_g), k_blocks * tile_bytes);
#else
    zero_l1(get_write_ptr(cb_g), tile_bytes);
#endif
    zero_l1(get_write_ptr(cb_beta), tile_bytes);
    zero_l1(get_write_ptr(cb_v), 2 * tile_bytes);
    noc_async_read_barrier();

    // The values: per head j of the core's heads q at 2 S j and k at 2 S j + S, then the heads' g, their beta, and the
    // units' v. The row reads and the element gather share the read barrier of the gather's first round.
    const uint32_t head_first = unit_first / k_blocks, heads = (unit_last - 1) / k_blocks + 1 - head_first;
    const uint32_t units = unit_last - unit_first;
#ifdef GDN_KDA
    constexpr uint32_t g_per_head = head_width;   // the per-key-column gate: head j's g at g_words + head_width j
#else
    constexpr uint32_t g_per_head = 1;
#endif
    constexpr uint32_t g_words = 2 * head_width * heads_max, beta_words = g_words + g_per_head * heads_max;
    constexpr uint32_t v_words = beta_words + heads_max;
    const uint32_t staging = align_up(get_write_ptr(cb_staging), block_bytes);
    const uint32_t row_staging = align_up(get_write_ptr(cb_rows), block_bytes);
    volatile tt_l1_ptr uint32_t * values = words_at(get_write_ptr(cb_values));
    // The row runs, in one order for the reads and the widening: per head j its q rows then its k rows (k block b at
    // word 32 b of each), then per unit its v row; run i stages in blocks 2 i and 2 i + 1.
    auto each_row = [&](auto visit) {
        uint32_t i = 0;
        for (uint32_t j = 0; j < heads; ++j) {
            const uint32_t key_head = (head_first + j) % key_heads;
            for (uint32_t b = 0; b < k_blocks; ++b) {
                if constexpr (rows_q) {
                    visit(i++, operand_q, layouts[operand_q].first + key_head * head_width + 32 * b, 2 * head_width * j + 32 * b);
                }
                if constexpr (rows_k) {
                    visit(i++, operand_k, layouts[operand_k].first + key_head * head_width + 32 * b,
                          2 * head_width * j + head_width + 32 * b);
                }
            }
        }
        if constexpr (rows_v) {
            for (uint32_t u = 0; u < units; ++u) {
                visit(i++, operand_v, layouts[operand_v].first + (unit_first + u) * 32, v_words + 32 * u);
            }
        }
    };
    gather_batch<2 * heads_max + 3> batch;
    for (uint32_t j = 0; j < heads; ++j) {
        const uint32_t key_head = (head_first + j) % key_heads;
        if constexpr (!rows_q) {
            batch.add(operand_q, layouts[operand_q].first + key_head * head_width, head_width, 2 * head_width * j);
        }
        if constexpr (!rows_k) {
            batch.add(operand_k, layouts[operand_k].first + key_head * head_width, head_width, 2 * head_width * j + head_width);
        }
    }
    batch.add(operand_g, layouts[operand_g].first + g_per_head * head_first, g_per_head * heads, g_words);
    batch.add(operand_beta, layouts[operand_beta].first + head_first, heads, beta_words);
    if constexpr (!rows_v) {
        batch.add(operand_v, layouts[operand_v].first + unit_first * 32, 32 * units, v_words);
    }
    // A run's two face rows: the 64 B block holding the face row of columns 0 .. 15 and the one holding columns
    // 16 .. 31, one face later.
    each_row([&](uint32_t i, uint32_t operand, uint32_t flat, uint32_t) {
        uint32_t page = 0, offset = 0;
        locate(layouts[operand], flat, page, offset);
        const uint32_t face = 256 * layouts[operand].elem;
        read(operand, page, offset & ~(block_bytes - 1), row_staging + 2 * i * block_bytes);
        read(operand, page, (offset + face) & ~(block_bytes - 1), row_staging + (2 * i + 1) * block_bytes);
    });
    batch.issue(layouts, staging, read);
    batch.complete(layouts, staging, values, read);   // its first barrier covers the row reads
    each_row([&](uint32_t i, uint32_t operand, uint32_t flat, uint32_t word) {
        const operand_layout & op = layouts[operand];
        uint32_t page = 0, offset = 0;
        locate(op, flat, page, offset);
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t src = row_staging + (2 * i + h) * block_bytes + ((offset + h * 256 * op.elem) & (block_bytes - 1));
            for (uint32_t c = 0; c < 16; ++c) {
                values[word + 16 * h + c] = op.elem == 4 ? reinterpret_cast<volatile tt_l1_ptr uint32_t *>(src)[c]
                                                         : uint32_t(reinterpret_cast<volatile tt_l1_ptr uint16_t *>(src)[c]) << 16;
            }
        }
    });

    // The units' store pages, whole, while the compute normalizes the first head; waited on before the first unit's
    // regather.
    const uint32_t pages = align_up(get_write_ptr(cb_pages), block_bytes);
    read_pages<k_blocks, store_pages>(state_acc, store_row, unit_first, units, pages);

    // A head's q or k: k block b in row 0 of tile b.
    auto push_rows = [&](uint32_t cb, uint32_t first_word) {
        cb_reserve_back(cb, k_blocks);
        for (uint32_t b = 0; b < k_blocks; ++b) {
            volatile tt_l1_ptr uint32_t * tile = words_at(get_write_ptr(cb) + b * tile_bytes);
            for (uint32_t c = 0; c < 32; ++c) {
                tile[tile_element(0, c)] = values[first_word + 32 * b + c];
            }
        }
        cb_push_back(cb, k_blocks);
    };

    uint32_t head = none;
    for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
        if (unit / k_blocks != head) {
            head = unit / k_blocks;
            const uint32_t j = head - head_first;
            push_rows(cb_q_raw, 2 * head_width * j);
            push_rows(cb_k_raw, 2 * head_width * j + head_width);
#ifdef GDN_KDA
            push_rows(cb_g, g_words + head_width * j);   // g block b in row 0 of tile b, as q and k
#else
            push_column(cb_g, [&](uint32_t) { return values[g_words + j]; });
#endif
            push_column(cb_beta, [&](uint32_t) { return values[beta_words + j]; });
        }
        push_column(cb_v, [&](uint32_t r) { return values[v_words + 32 * (unit - unit_first) + r]; });
        if (unit == unit_first) {
            noc_async_read_barrier();   // the store pages
        }
        push_state<k_blocks>(pages + (unit - unit_first) * k_blocks * tile_bytes);
    }
#else
    constexpr uint32_t conv_pages = get_named_compile_time_arg_val("conv_pages");   // the pages of one conv store row
    constexpr uint32_t head_bytes = 4 * block_bytes + 2 * k_blocks * (channel_block_bytes + window_bytes);
    constexpr uint32_t unit_bytes = channel_block_bytes + 4 * block_bytes + window_bytes;
    constexpr uint32_t operand_x = 0, operand_kernel = 1, operand_alpha = 2, operand_dt = 4, operand_a = 5, operand_b = 3;
    constexpr uint32_t operand_z = 6, operand_w = 7;
    constexpr operand_layout layouts[] = {
        {get_named_compile_time_arg_val("x_elem"), 1, get_named_compile_time_arg_val("x_ne0"), get_named_compile_time_arg_val("x_ne1"),
         get_named_compile_time_arg_val("x_first")},
        {get_named_compile_time_arg_val("kernel_elem"), 1, get_named_compile_time_arg_val("kernel_ne0"),
         get_named_compile_time_arg_val("kernel_ne1"), get_named_compile_time_arg_val("kernel_first")},
        {get_named_compile_time_arg_val("alpha_elem"), 1, get_named_compile_time_arg_val("alpha_ne0"),
         get_named_compile_time_arg_val("alpha_ne1"), get_named_compile_time_arg_val("alpha_first")},
        {get_named_compile_time_arg_val("b_elem"), 1, get_named_compile_time_arg_val("b_ne0"), get_named_compile_time_arg_val("b_ne1"),
         get_named_compile_time_arg_val("b_first")},
        {get_named_compile_time_arg_val("dt_elem"), 1, get_named_compile_time_arg_val("dt_ne0"), get_named_compile_time_arg_val("dt_ne1"),
         get_named_compile_time_arg_val("dt_first")},
        {get_named_compile_time_arg_val("a_elem"), 1, get_named_compile_time_arg_val("a_ne0"), get_named_compile_time_arg_val("a_ne1"),
         get_named_compile_time_arg_val("a_first")},
        {get_named_compile_time_arg_val("z_elem"), 1, get_named_compile_time_arg_val("z_ne0"), get_named_compile_time_arg_val("z_ne1"),
         get_named_compile_time_arg_val("z_first")},
        {get_named_compile_time_arg_val("w_elem"), 1, get_named_compile_time_arg_val("w_ne0"), get_named_compile_time_arg_val("w_ne1"),
         get_named_compile_time_arg_val("w_first")},
    };
    constexpr uint32_t x_elem = layouts[operand_x].elem, kernel_elem = layouts[operand_kernel].elem;

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto kernel_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto alpha_args = TensorAccessorArgs<kernel_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<alpha_args.next_compile_time_args_offset()>();
    constexpr auto dt_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto a_args = TensorAccessorArgs<dt_args.next_compile_time_args_offset()>();
    constexpr auto z_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto conv_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<conv_args.next_compile_time_args_offset()>();
    const auto x_acc = TensorAccessor(x_args, get_arg_val<uint32_t>(0), get_named_compile_time_arg_val("x_page"));
    const auto kernel_acc = TensorAccessor(kernel_args, get_arg_val<uint32_t>(1), get_named_compile_time_arg_val("kernel_page"));
    const auto alpha_acc = TensorAccessor(alpha_args, get_arg_val<uint32_t>(2), get_named_compile_time_arg_val("alpha_page"));
    const auto b_acc = TensorAccessor(b_args, get_arg_val<uint32_t>(3), get_named_compile_time_arg_val("b_page"));
    const auto dt_acc = TensorAccessor(dt_args, get_arg_val<uint32_t>(4), get_named_compile_time_arg_val("dt_page"));
    const auto a_acc = TensorAccessor(a_args, get_arg_val<uint32_t>(5), get_named_compile_time_arg_val("a_page"));
    const auto z_acc = TensorAccessor(z_args, get_arg_val<uint32_t>(6), get_named_compile_time_arg_val("z_page"));
    const auto w_acc = TensorAccessor(w_args, get_arg_val<uint32_t>(7), get_named_compile_time_arg_val("w_page"));
    const auto conv_acc = TensorAccessor(conv_args, get_arg_val<uint32_t>(8), tile_bytes);
    const auto state_acc = TensorAccessor(state_args, get_arg_val<uint32_t>(9), get_named_compile_time_arg_val("store_page"));
#ifdef GDN_CONV_TAPS
    // the conv taps copy [H_k 2 S / 32 pages of 512 B]: after the head slots
    constexpr auto taps_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    const auto taps_acc = TensorAccessor(taps_args, get_arg_val<uint32_t>(14 + 4 * heads_max), taps_page_bytes);
#endif
#ifdef GDN_QK_RELAY
    // The q / k relay (every core's units in one head, its slot 0; the host checks): the core of unit 0 of value head kh <
    // H_k (its key head's window owner) builds the head's tap and kernel tiles and tells the other cores of key head kh's
    // value heads (runtime args after the taps copy: their count, then each one's NoC x and y); each of those reads rows
    // 0 .. 3 of the owner's tiles (the rows the conv reads) into its own pages at the same addresses instead of reading
    // and building them.
    constexpr uint32_t relay_args = 14 + 4 * heads_max + 1;
    const uint32_t relay_sem = get_semaphore(get_named_compile_time_arg_val("relay_sem"));
    const uint32_t relay_to = get_arg_val<uint32_t>(relay_args);
#endif
    const uint32_t conv_row = get_arg_val<uint32_t>(10);
    const uint32_t state_row = get_arg_val<uint32_t>(11);
    const uint32_t unit_first = get_arg_val<uint32_t>(12);
    const uint32_t unit_last = get_arg_val<uint32_t>(13);
    // per head slot j: the NoC x and y of its key head's window owner, whether to tell it, the cores of the head
    auto head_arg = [](uint32_t j, uint32_t field) { return get_arg_val<uint32_t>(14 + 4 * j + field); };
    auto read = [&](uint32_t operand, uint32_t page, uint32_t offset, uint32_t dst, uint32_t bytes) {
        switch (operand) {
            case operand_x: noc_async_read(x_acc.get_noc_addr(page, offset), dst, bytes); break;
            case operand_kernel: noc_async_read(kernel_acc.get_noc_addr(page, offset), dst, bytes); break;
            case operand_alpha: noc_async_read(alpha_acc.get_noc_addr(page, offset), dst, bytes); break;
            case operand_b: noc_async_read(b_acc.get_noc_addr(page, offset), dst, bytes); break;
            case operand_dt: noc_async_read(dt_acc.get_noc_addr(page, offset), dst, bytes); break;
            case operand_a: noc_async_read(a_acc.get_noc_addr(page, offset), dst, bytes); break;
            case operand_z: noc_async_read(z_acc.get_noc_addr(page, offset), dst, bytes); break;
            default: noc_async_read(w_acc.get_noc_addr(page, offset), dst, bytes); break;
        }
    };
    // The 32 elements of a vector operand from `flat` (a multiple of 32 in one tile row) as two 64 B blocks.
    auto read_run = [&](uint32_t operand, uint32_t flat, uint32_t dst) {
        for (uint32_t half = 0; half < 2; ++half) {
            const element_place at = place(layouts[operand], flat + 16 * half);
            read(operand, at.page, at.block, dst + half * block_bytes, block_bytes);
        }
    };
    auto run_offset = [&](uint32_t operand, uint32_t flat) { return place(layouts[operand], flat).offset; };
    // A block's window (the conv store's 3 fold rows of its 32 channels).
    auto read_window = [&](uint32_t channel, uint32_t dst) {
#ifdef GDN_FAST_FEED
        // the 3 fold rows by face half (window_word_index); one read a half where they are consecutive face rows
        const uint32_t fold0 = 3 * (channel / 32), row0 = fold0 % 32;
        if (row0 % 16 <= 13) {
            const uint32_t page = conv_row * conv_pages + fold0 / 32, row = face_row(row0);
            noc_async_read(conv_acc.get_noc_addr(page, row), dst + block_window, 3 * block_bytes);
            noc_async_read(conv_acc.get_noc_addr(page, row + face_bytes), dst + block_window + 3 * block_bytes, 3 * block_bytes);
        } else {
            for (uint32_t f = 0; f < 3; ++f) {
                const uint32_t fold = fold0 + f;
                const uint32_t page = conv_row * conv_pages + fold / 32, row = face_row(fold % 32);
                noc_async_read(conv_acc.get_noc_addr(page, row), dst + block_window + f * block_bytes, block_bytes);
                noc_async_read(conv_acc.get_noc_addr(page, row + face_bytes), dst + block_window + (3 + f) * block_bytes, block_bytes);
            }
        }
#else
        for (uint32_t f = 0; f < 3; ++f) {
            const uint32_t fold = 3 * (channel / 32) + f;
            const uint32_t page = conv_row * conv_pages + fold / 32, row = face_row(fold % 32);
            noc_async_read(conv_acc.get_noc_addr(page, row), dst + block_window + 2 * f * block_bytes, block_bytes);
            noc_async_read(conv_acc.get_noc_addr(page, row + face_bytes), dst + block_window + (2 * f + 1) * block_bytes, block_bytes);
        }
#endif
    };
    // A block of 32 channels from `channel`: their x, their kernel tile's faces 0 and 2, their window.
    auto read_channel_block = [&](uint32_t channel, uint32_t dst) {
        read_run(operand_x, layouts[operand_x].first + channel, dst + block_x);
        const uint32_t kernel_page = place(layouts[operand_kernel], layouts[operand_kernel].first + taps * channel).page;
        constexpr uint32_t kernel_face = 256 * kernel_elem;
        read(operand_kernel, kernel_page, 0, dst + block_kernel, kernel_face);
        read(operand_kernel, kernel_page, 2 * kernel_face, dst + block_kernel + face_bytes, kernel_face);
        read_window(channel, dst);
    };
    // The channels: per value head the q blocks of its key head, then its k blocks; per unit its v block.
    auto qk_channel = [](uint32_t key_head, uint32_t i) {
        return (i < k_blocks ? 0 : key_heads * head_width) + key_head * head_width + (i % k_blocks) * 32;
    };
    auto v_channel = [](uint32_t unit) { return 2 * key_heads * head_width + unit * 32; };

    // The tiles the reader fills in part start from zero.
    auto zero_head_tiles = [&]() {
        zero_l1(get_write_ptr(cb_gates), 4 * tile_bytes);
#ifdef GDN_CONV_TAPS
        // none: rows 0 .. 3 are written whole, and the compute zeroes rows 4 .. 31 in DEST (GDN_QK_ROWS)
#else
        zero_l1(get_write_ptr(cb_qk_taps), 2 * k_blocks * tile_bytes);
        zero_l1(get_write_ptr(cb_qk_kernel), 2 * k_blocks * tile_bytes);
#endif
    };
    auto zero_unit_tiles = [&]() {
        zero_l1(get_write_ptr(cb_v_taps), 2 * tile_bytes);
        zero_l1(get_write_ptr(cb_v_kernel), 2 * tile_bytes);
        zero_l1(get_write_ptr(cb_total), tile_bytes);
        zero_l1(get_write_ptr(cb_z), 2 * tile_bytes);
        zero_l1(get_write_ptr(cb_w), 2 * tile_bytes);
    };
    zero_head_tiles();
#ifndef GDN_FAST_FEED
    zero_unit_tiles();
#endif

    // Every read of the layer at once: per head j its gate blocks (alpha, b, dt_bias, A) and its key head's q / k
    // blocks, per unit its v block, z and norm weights, then the units' store pages, whole.
    const uint32_t head_first = unit_first / k_blocks, heads = (unit_last - 1) / k_blocks + 1 - head_first;
    const uint32_t scratch = get_write_ptr(cb_scratch);
    auto head_section = [&](uint32_t j) { return scratch + j * head_bytes; };
    auto qk_block = [&](uint32_t j, uint32_t i) { return head_section(j) + 4 * block_bytes + i * channel_block_bytes; };
    auto qk_window = [&](uint32_t j, uint32_t i) {
        return head_section(j) + 4 * block_bytes + 2 * k_blocks * channel_block_bytes + i * window_bytes;
    };
    auto unit_section = [&](uint32_t unit) { return scratch + heads_max * head_bytes + (unit - unit_first) * unit_bytes; };
#ifdef GDN_CONV_TAPS
    // Head slot 0's tiles are empty CB pages until the feed pushes them: its x row 3 and kernel rows 0 .. 3 are read straight
    // into them (x where it is FLOAT32 and its run starts a 64 B block); a later head's go through the scratch.
    auto x_direct = [&](uint32_t j, uint32_t channel) {
        return j == 0 && x_elem == 4 && run_offset(operand_x, layouts[operand_x].first + channel) == 0;
    };
    auto read_qk_block = [&](uint32_t j, uint32_t key_head, uint32_t i) {
        const uint32_t channel = qk_channel(key_head, i), dst = qk_block(j, i);
        const uint32_t page = key_head * 2 * k_blocks + i;
        if (x_direct(j, channel)) {
            const uint32_t row = get_write_ptr(cb_qk_taps) + i * tile_bytes + (taps - 1) * block_bytes;
            for (uint32_t half = 0; half < 2; ++half) {
                const element_place at = place(layouts[operand_x], layouts[operand_x].first + channel + 16 * half);
                read(operand_x, at.page, at.block, row + half * face_bytes, block_bytes);
            }
        } else {
            read_run(operand_x, layouts[operand_x].first + channel, dst + block_x);
        }
        if (j == 0) {
            const uint32_t kernel = get_write_ptr(cb_qk_kernel) + i * tile_bytes;
            noc_async_read(taps_acc.get_noc_addr(page, 0), kernel, taps_page_bytes / 2);
            noc_async_read(taps_acc.get_noc_addr(page, taps_page_bytes / 2), kernel + face_bytes, taps_page_bytes / 2);
        } else {
            noc_async_read(taps_acc.get_noc_addr(page, 0), dst + block_kernel, taps_page_bytes);
        }
        read_window(channel, dst);
    };
#endif
    for (uint32_t j = 0; j < heads; ++j) {
        const uint32_t h = head_first + j;
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t operand = operand_alpha + g;
            const element_place at = place(layouts[operand], layouts[operand].first + h);
            read(operand, at.page, at.block, head_section(j) + g * block_bytes, block_bytes);
        }
        constexpr uint32_t begin = 0, end = 2 * k_blocks;
#ifdef GDN_QK_RELAY
        if (head_arg(j, 2) != 0) {
            continue;   // a relayed head: its owner reads and builds its tiles
        }
#endif
        for (uint32_t i = begin; i < end; ++i) {
#ifdef GDN_CONV_TAPS
            read_qk_block(j, h % key_heads, i);
#else
            read_channel_block(qk_channel(h % key_heads, i), qk_block(j, i));
#endif
        }
    }
#ifdef GDN_FAST_FEED
    // Fast feed: the heads' reads land first; the units' reads and the state below fly while the head tiles are built.
    noc_async_read_barrier();
    const uint32_t window_sem = get_semaphore(get_named_compile_time_arg_val("window_sem"));
#ifdef GDN_QK_RELAY
    // A relayed head: once its owner says its tiles are built, their rows 0 .. 3 into this core's pages (the units' reads
    // wait behind them, so this barrier is the relay's alone); then the owner may go on (its window token).
    if (head_arg(0, 2) != 0) {
        volatile tt_l1_ptr uint32_t * relayed = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(relay_sem);
        noc_semaphore_wait(relayed, 1);
        noc_semaphore_set(relayed, 0);
        const uint32_t taps_page = get_write_ptr(cb_qk_taps), kernel_page = get_write_ptr(cb_qk_kernel);
        const uint32_t ox = head_arg(0, 0), oy = head_arg(0, 1);
        for (uint32_t i = 0; i < 2 * k_blocks; ++i) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t offset = i * tile_bytes + f * face_bytes;
                noc_async_read(get_noc_addr(ox, oy, taps_page + offset), taps_page + offset, 4 * block_bytes);
                noc_async_read(get_noc_addr(ox, oy, kernel_page + offset), kernel_page + offset, 4 * block_bytes);
            }
        }
        noc_async_read_barrier();
    }
#endif
    for (uint32_t j = 0; j < heads; ++j) {
        if (head_arg(j, 2) != 0) {
            noc_semaphore_inc(get_noc_addr(head_arg(j, 0), head_arg(j, 1), window_sem), 1);
        }
    }
    zero_unit_tiles();
#endif
    // A head's feed: its gate inputs, then its q / k tap and kernel tiles (built, or relayed and already in the pages).
    auto feed_head = [&](uint32_t head) {
        const uint32_t j = head - head_first;
        // the gate inputs in the compute's order alpha, dt_bias, A, b
        constexpr uint32_t gate_order[] = {operand_alpha, operand_dt, operand_a, operand_b};
        for (uint32_t operand : gate_order) {
            const uint32_t value = widen(layouts[operand].elem, head_section(j) + (operand - operand_alpha) * block_bytes +
                                                                 place(layouts[operand], layouts[operand].first + head).offset);
            push_column(cb_gates, [value](uint32_t) { return value; });
        }
        // the q / k taps and kernel taps of block i: tap t of channel c at (t, c)
        cb_reserve_back(cb_qk_taps, 2 * k_blocks);
        cb_reserve_back(cb_qk_kernel, 2 * k_blocks);
        const uint32_t kernel_base = get_write_ptr(cb_qk_kernel);
        const uint32_t taps_base = get_write_ptr(cb_qk_taps);
        constexpr uint32_t qk_begin = 0, qk_end = 2 * k_blocks;
#ifdef GDN_QK_RELAY
        const bool relayed = head_arg(j, 2) != 0;   // its rows are in the pages already
#else
        constexpr bool relayed = false;
#endif
        for (uint32_t i = qk_begin; i < qk_end && !relayed; ++i) {
            const uint32_t block = qk_block(j, i);
            const uint32_t x_offset = run_offset(operand_x, layouts[operand_x].first + qk_channel(head % key_heads, i));
#if defined(GDN_CONV_TAPS)
            const uint32_t channel = qk_channel(head % key_heads, i);
            qk_tiles_taps<x_elem>(block, x_offset, x_direct(j, channel), j == 0, taps_base + i * tile_bytes,
                                  kernel_base + i * tile_bytes);
#elif defined(GDN_READER_ROWS)
            qk_tiles<x_elem, kernel_elem>(block, x_offset, taps_base + i * tile_bytes, kernel_base + i * tile_bytes);
#else
            volatile tt_l1_ptr uint32_t * tap_tile = words_at(taps_base + i * tile_bytes);
            volatile tt_l1_ptr uint32_t * kernel_tile = words_at(kernel_base + i * tile_bytes);
            for (uint32_t c = 0; c < 32; ++c) {
                for (uint32_t t = 0; t + 1 < taps; ++t) {
                    tap_tile[tile_element(t, c)] = window_value(block, 3 * c + t);
                }
                tap_tile[tile_element(taps - 1, c)] = run_value(block + block_x, x_offset, x_elem, c);
                for (uint32_t t = 0; t < taps; ++t) {
                    kernel_tile[tile_element(t, c)] = kernel_value(block, kernel_elem, c, t);
                }
            }
#endif
        }
#ifdef GDN_READER_ROWS
        compiler_fence();
#endif
        cb_push_back(cb_qk_taps, 2 * k_blocks);
        cb_push_back(cb_qk_kernel, 2 * k_blocks);
#ifdef GDN_QK_RELAY
        // the owner: its tiles are built (the stores above have left this RISC-V), tell the head's other readers
        asm volatile("fence" ::: "memory");
        for (uint32_t r = 0; r < relay_to; ++r) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(relay_args + 1 + 2 * r), get_arg_val<uint32_t>(relay_args + 2 + 2 * r),
                                           relay_sem), 1);
        }
#endif
    };
    // With the q / k relay every core feeds its one head before issuing the units' reads: the owner's tiles go out to the key
    // head's other cores (they wait on them) and every compute starts its head math before the units' reads queue up.
    bool head_fed = false;
#ifdef GDN_QK_RELAY
    feed_head(head_first);
    head_fed = true;
#endif
    for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
        read_channel_block(v_channel(unit), unit_section(unit));
        read_run(operand_z, layouts[operand_z].first + unit * 32, unit_section(unit) + channel_block_bytes);
        read_run(operand_w, layouts[operand_w].first + (unit % k_blocks) * 32, unit_section(unit) + channel_block_bytes + 2 * block_bytes);
    }
    const uint32_t pages = align_up(get_write_ptr(cb_pages), block_bytes);
    read_pages<k_blocks, store_pages>(state_acc, state_row, unit_first, unit_last - unit_first, pages);
#ifndef GDN_FAST_FEED
    noc_async_read_barrier();

    // This core has read its key heads' windows: tell each one's owner, once per key head.
    const uint32_t window_sem = get_semaphore(get_named_compile_time_arg_val("window_sem"));
    for (uint32_t j = 0; j < heads; ++j) {
        if (head_arg(j, 2) != 0) {
            noc_semaphore_inc(get_noc_addr(head_arg(j, 0), head_arg(j, 1), window_sem), 1);
        }
    }
#endif

    // The new windows of the blocks this core writes back, for the writer: each unit's v block, and the q / k blocks of
    // key head h where the core holds unit 0 of value head h < H_k. The writer needs them last.
    auto push_windows = [&]() {
#ifdef GDN_READER_ROWS
        compiler_fence();
        auto make_window = [](uint32_t block, uint32_t x_offset, uint32_t, uint32_t out) { new_window_rows<x_elem>(block, x_offset, out); };
#else
        auto make_window = [](uint32_t block, uint32_t x_offset, uint32_t elem, uint32_t out) { new_window(block, x_offset, elem, out); };
#endif
        for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
            make_window(unit_section(unit), run_offset(operand_x, layouts[operand_x].first + v_channel(unit)), x_elem,
                        unit_section(unit) + channel_block_bytes + 4 * block_bytes);
        }
        for (uint32_t j = 0; j < heads; ++j) {
            const uint32_t h = head_first + j;
            if (h < key_heads && h * k_blocks >= unit_first) {
                for (uint32_t i = 0; i < 2 * k_blocks; ++i) {
                    make_window(qk_block(j, i), run_offset(operand_x, layouts[operand_x].first + qk_channel(h, i)), x_elem, qk_window(j, i));
                }
            }
        }
#ifdef GDN_READER_ROWS
        compiler_fence();
#endif
        cb_reserve_back(cb_window, 1);
        cb_push_back(cb_window, 1);
    };
#ifndef GDN_FAST_FEED
    push_windows();
#else
    bool units_landed = false;   // the units' reads and the state, waited on before the first unit's tiles
#endif

    uint32_t head = none;
    for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
        if (unit / k_blocks != head) {
            head = unit / k_blocks;
            if (!head_fed || head != head_first) {
                feed_head(head);
            }
        }
#ifdef GDN_FAST_FEED
        if (!units_landed) {
            noc_async_read_barrier();
            units_landed = true;
        }
#endif
        // the v taps and kernel taps: channel r in row r, tap t in column t
        cb_reserve_back(cb_v_taps, 1);
        cb_reserve_back(cb_v_kernel, 1);
        const uint32_t block = unit_section(unit);
        const uint32_t x_offset = run_offset(operand_x, layouts[operand_x].first + v_channel(unit));
#ifdef GDN_READER_ROWS
        v_tiles<x_elem, kernel_elem>(block, x_offset, get_write_ptr(cb_v_taps), get_write_ptr(cb_v_kernel));
        compiler_fence();
#else
        volatile tt_l1_ptr uint32_t * tap_tile = words_at(get_write_ptr(cb_v_taps));
        volatile tt_l1_ptr uint32_t * kernel_tile = words_at(get_write_ptr(cb_v_kernel));
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t t = 0; t + 1 < taps; ++t) {
                tap_tile[tile_element(r, t)] = window_value(block, 3 * r + t);
            }
            tap_tile[tile_element(r, taps - 1)] = run_value(block + block_x, x_offset, x_elem, r);
            for (uint32_t t = 0; t < taps; ++t) {
                kernel_tile[tile_element(r, t)] = kernel_value(block, kernel_elem, r, t);
            }
        }
#endif
        cb_push_back(cb_v_taps, 1);
        cb_push_back(cb_v_kernel, 1);
        push_state<k_blocks>(pages + (unit - unit_first) * k_blocks * tile_bytes);
    }
#ifdef GDN_FAST_FEED
    push_windows();   // the writer writes them back last
#endif

    // The units' z and norm weight columns, pushed after the head's sums or (GDN_LEAN_TAIL) ahead of them all.
    auto push_gate_inputs = [&](uint32_t unit) {
        const uint32_t z_block = unit_section(unit) + channel_block_bytes, w_block = z_block + 2 * block_bytes;
        const uint32_t z_offset = run_offset(operand_z, layouts[operand_z].first + unit * 32);
        const uint32_t w_offset = run_offset(operand_w, layouts[operand_w].first + (unit % k_blocks) * 32);
        push_column(cb_z, [&](uint32_t r) { return run_value(z_block, z_offset, layouts[operand_z].elem, r); });
        push_column(cb_w, [&](uint32_t r) { return run_value(w_block, w_offset, layouts[operand_w].elem, r); });
    };
#ifdef GDN_LEAN_TAIL
    for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
        push_gate_inputs(unit);
    }
#endif

    // Per head: the sums of squares of its cores (slot s from the head's s-th core), then its units' z and norm weights.
    const uint32_t mailbox = get_write_ptr(cb_mailbox);
    const uint32_t gate_sem = get_named_compile_time_arg_val("gate_sem");
    for (uint32_t j = 0; j < heads; ++j) {
        const uint32_t cores = head_arg(j, 3);
        volatile tt_l1_ptr uint32_t * arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(gate_sem + j));
        noc_semaphore_wait(arrived, cores);
        noc_semaphore_set(arrived, 0);
        invalidate_l1_cache();
        cb_reserve_back(cb_total, 1);
        volatile tt_l1_ptr uint32_t * total = words_at(get_write_ptr(cb_total));
        for (uint32_t s = 0; s < 32; ++s) {
            total[tile_element(0, s)] = s < cores ? words_at(mailbox + (j * k_blocks + s) * block_bytes)[0] : 0;
        }
        cb_push_back(cb_total, 1);
#ifndef GDN_LEAN_TAIL
        const uint32_t h = head_first + j;
        for (uint32_t unit = h * k_blocks < unit_first ? unit_first : h * k_blocks; unit < unit_last && unit / k_blocks == h; ++unit) {
            push_gate_inputs(unit);
        }
#endif
    }
    noc_async_atomic_barrier();
#endif
}
