// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the fused GDN layer's token loop (the layer program at tokens > 1; kernels/gdn_step_fused_reader.cpp is the
// one-token reference). Once: every token's operands of this core's heads and units, the conv kernel, the conv store's
// old window, dt_bias, A, the norm weight and the units' state pages; then it tells each window owner it has read the
// window and builds the new windows the writer writes (the window after token window_tokens[i] of each block written
// back). Channel c's tap sequence is the old window's 3 taps, then x of tokens 0 .. T - 1: token t's conv reads taps
// t .. t + 3 and the window after it is taps t + 1 .. t + 3. Per token, in the compute's order: per value head the gate
// inputs and q / k taps with their kernel taps, per unit the v taps, at token 0 the state tiles; then per value head,
// once every core of the head has put its sum of squares of token t into this core's mailbox (arrivals count up over the
// tokens, so a count of (t + 1) holds all of token t's), those sums, the head's z and norm weights.
// Compile args: named, then the TensorAccessorArgs of x, kernel, alpha, b, dt_bias, A, z, w, conv store and state store.

namespace {

constexpr uint32_t cb_state = 0, cb_gates = 3, cb_qk_taps = 6, cb_qk_kernel = 15, cb_v_taps = 18, cb_v_kernel = 19;
constexpr uint32_t cb_total = 22, cb_z = 27, cb_w = 28, cb_mailbox = 29, cb_region = 30, cb_window = 31;
constexpr uint32_t tile_bytes = 4096;                  // a FLOAT32 tile
constexpr uint32_t face_bytes = 1024;
constexpr uint32_t block_bytes = 64;                   // the DRAM read alignment, and a face row of 16 FLOAT32 values
constexpr uint32_t taps = 4;
constexpr uint32_t window_bytes = 3 * 32 * 4;          // a block's window: 3 fold rows

constexpr uint32_t tile_element(uint32_t r, uint32_t c) { return ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16; }

constexpr uint32_t face_row(uint32_t r) { return (r / 16) * 2 * face_bytes + (r % 16) * block_bytes; }

constexpr uint32_t align_up(uint32_t addr, uint32_t alignment) { return (addr + alignment - 1) & ~(alignment - 1); }

struct operand_layout {
    uint32_t elem;
    uint32_t tiled;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t first;
};

inline void locate(const operand_layout & op, uint32_t flat, uint32_t & page, uint32_t & offset) {
    const uint32_t i0 = flat % op.ne0, rows = flat / op.ne0;
    const uint32_t i1 = rows % op.ne1, slab = rows / op.ne1;
    page = (slab * ((op.ne1 + 31) / 32) + i1 / 32) * ((op.ne0 + 31) / 32) + i0 / 32;
    offset = tile_element(i1 % 32, i0 % 32) * op.elem;
}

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

inline volatile tt_l1_ptr uint32_t * words_at(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr);
}

inline uint32_t widen(uint32_t elem, uint32_t addr) {
    return elem == 4 ? *reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr)
                     : uint32_t(*reinterpret_cast<volatile tt_l1_ptr uint16_t *>(addr)) << 16;
}

// Tiles are built through plain pointers so the loads of a row issue back to back; each tile is pushed after compiler_fence().
inline void compiler_fence() { asm volatile("" ::: "memory"); }

template <uint32_t elem>
inline uint32_t bits_at(uint32_t addr) {
    if constexpr (elem == 4) {
        return *reinterpret_cast<const tt_l1_ptr uint32_t *>(addr);
    } else {
        return uint32_t(*reinterpret_cast<const tt_l1_ptr uint16_t *>(addr)) << 16;
    }
}

inline void zero_l1(uint32_t addr, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, addr + done, MEM_ZEROS_SIZE);
    }
}

template <typename Value>
inline void push_column(uint32_t cb, const Value & value) {
    cb_reserve_back(cb, 1);
    volatile tt_l1_ptr uint32_t * column = words_at(get_write_ptr(cb));
    for (uint32_t r = 0; r < 32; ++r) {
        column[tile_element(r, 0)] = value(r);
    }
    cb_push_back(cb, 1);
}

// A unit's S / 32 state tiles, value-major, from its store pages in L1.
template <uint32_t k_blocks>
inline void push_state(uint32_t unit_pages) {
    constexpr uint32_t values_per_tile = 32 / k_blocks;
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

}  // namespace

void kernel_main() {
    constexpr uint32_t head_width = get_named_compile_time_arg_val("head_width");
    constexpr uint32_t k_blocks = head_width / 32;
    constexpr uint32_t key_heads = get_named_compile_time_arg_val("key_heads");
    constexpr uint32_t heads_max = get_named_compile_time_arg_val("heads_max");
    constexpr uint32_t store_pages = get_named_compile_time_arg_val("store_pages");
    constexpr uint32_t conv_pages = get_named_compile_time_arg_val("conv_pages");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t windows = get_named_compile_time_arg_val("windows");
    constexpr uint32_t x_stride = get_named_compile_time_arg_val("x_stride");
    constexpr uint32_t z_stride = get_named_compile_time_arg_val("z_stride");
    constexpr uint32_t gate_stride = get_named_compile_time_arg_val("gate_stride");
    // The scratch: a channel block is every token's x (two 64 B blocks each), the kernel tile's faces 0 and 2 and the old
    // window's 3 fold rows; a head section its alpha and b of every token, dt_bias and A, its key head's q / k blocks and
    // their new windows; a unit section its v block, z of every token, norm weights and its v block's new windows.
    constexpr uint32_t block_kernel = 2 * block_bytes * tokens, block_window = block_kernel + 2 * face_bytes;
    constexpr uint32_t channel_block_bytes = block_window + 6 * block_bytes;
    constexpr uint32_t gate_blocks = 2 * tokens + 2;
    constexpr uint32_t head_bytes = gate_blocks * block_bytes + 2 * k_blocks * (channel_block_bytes + windows * window_bytes);
    constexpr uint32_t unit_bytes = channel_block_bytes + gate_blocks * block_bytes + windows * window_bytes;
    constexpr uint32_t operand_x = 0, operand_kernel = 1, operand_alpha = 2, operand_b = 3, operand_dt = 4, operand_a = 5;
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
    constexpr uint32_t per_token_gates[] = {operand_alpha, operand_b}, constant_gates[] = {operand_dt, operand_a};
    constexpr uint32_t gate_order[] = {operand_alpha, operand_dt, operand_a, operand_b};   // the compute's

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
    const uint32_t conv_row = get_arg_val<uint32_t>(10);
    const uint32_t state_row = get_arg_val<uint32_t>(11);
    const uint32_t unit_first = get_arg_val<uint32_t>(12);
    const uint32_t unit_last = get_arg_val<uint32_t>(13);
    auto head_arg = [](uint32_t j, uint32_t field) { return get_arg_val<uint32_t>(14 + 4 * j + field); };
    auto window_token = [](uint32_t i) { return get_arg_val<uint32_t>(14 + 4 * heads_max + i); };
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
    auto read_run = [&](uint32_t operand, uint32_t flat, uint32_t dst) {
        for (uint32_t half = 0; half < 2; ++half) {
            const element_place at = place(layouts[operand], flat + 16 * half);
            read(operand, at.page, at.block, dst + half * block_bytes, block_bytes);
        }
    };
    auto x_flat = [&](uint32_t token, uint32_t channel) { return layouts[operand_x].first + token * x_stride + channel; };
    auto read_channel_block = [&](uint32_t channel, uint32_t dst) {
        for (uint32_t t = 0; t < tokens; ++t) {
            read_run(operand_x, x_flat(t, channel), dst + 2 * block_bytes * t);
        }
        const uint32_t kernel_page = place(layouts[operand_kernel], layouts[operand_kernel].first + taps * channel).page;
        constexpr uint32_t kernel_face = 256 * kernel_elem;
        read(operand_kernel, kernel_page, 0, dst + block_kernel, kernel_face);
        read(operand_kernel, kernel_page, 2 * kernel_face, dst + block_kernel + face_bytes, kernel_face);
        for (uint32_t f = 0; f < 3; ++f) {
            const uint32_t fold = 3 * (channel / 32) + f;
            const uint32_t page = conv_row * conv_pages + fold / 32, row = face_row(fold % 32);
            noc_async_read(conv_acc.get_noc_addr(page, row), dst + block_window + 2 * f * block_bytes, block_bytes);
            noc_async_read(conv_acc.get_noc_addr(page, row + face_bytes), dst + block_window + (2 * f + 1) * block_bytes, block_bytes);
        }
    };
    // A block's x run of token t starts at the same offset in its 64 B blocks for all 32 channels; the offsets are located
    // once (x_offsets) to index the tap sequence. Tap i of channel c: the old window's for i < 3 (words 3 c .. 3 c + 2 of
    // its 3 fold rows), else x of token i - 3.
    auto tap_word = [](uint32_t block, const uint8_t * offsets, uint32_t c, uint32_t i) {
        if (i < 3) {
            return reinterpret_cast<const tt_l1_ptr uint32_t *>(block + block_window)[3 * c + i];
        }
        const uint32_t t = i - 3;
        return bits_at<x_elem>(block + 2 * block_bytes * t + (c / 16) * block_bytes + offsets[t] + (c % 16) * x_elem);
    };
    // The window after token t of a block, in the conv store's flat order (channel c's taps at 3 c .. 3 c + 2).
    auto build_window = [&](uint32_t block, const uint8_t * offsets, uint32_t t, uint32_t out) {
        tt_l1_ptr uint32_t * window = reinterpret_cast<tt_l1_ptr uint32_t *>(out);
        for (uint32_t c = 0; c < 32; ++c) {
            for (uint32_t f = 0; f < 3; ++f) {
                window[3 * c + f] = tap_word(block, offsets, c, t + 1 + f);
            }
        }
    };
    // A q / k block's tap and kernel tiles of token t (tap r in row r, channel c in column c), per face of channels.
    auto qk_tiles = [&](uint32_t block, const uint8_t * offsets, uint32_t t, uint32_t tap_addr, uint32_t kernel_addr) {
        for (uint32_t h = 0; h < 2; ++h) {
            tt_l1_ptr uint32_t * tap = reinterpret_cast<tt_l1_ptr uint32_t *>(tap_addr) + 256 * h;
            tt_l1_ptr uint32_t * kernel = reinterpret_cast<tt_l1_ptr uint32_t *>(kernel_addr) + 256 * h;
            for (uint32_t r = 0; r < taps; ++r) {
                const uint32_t i = t + r;
                if (i < 3) {
                    const tt_l1_ptr uint32_t * w = reinterpret_cast<const tt_l1_ptr uint32_t *>(block + block_window) + 48 * h;
                    for (uint32_t c = 0; c < 16; ++c) {
                        tap[16 * r + c] = w[3 * c + i];
                    }
                } else {
                    const uint32_t x = block + 2 * block_bytes * (i - 3) + h * block_bytes + offsets[i - 3];
                    for (uint32_t c = 0; c < 16; ++c) {
                        tap[16 * r + c] = bits_at<x_elem>(x + c * x_elem);
                    }
                }
            }
            const uint32_t k = block + block_kernel + h * face_bytes;
            for (uint32_t r = 0; r < taps; ++r) {
                for (uint32_t c = 0; c < 16; ++c) {
                    kernel[16 * r + c] = bits_at<kernel_elem>(k + (16 * c + r) * kernel_elem);
                }
            }
        }
    };
    // A unit's v tap and kernel tiles of token t (channel r in row r, tap i in column i), per face of channels.
    auto v_tiles = [&](uint32_t block, const uint8_t * offsets, uint32_t t, uint32_t tap_addr, uint32_t kernel_addr) {
        for (uint32_t h = 0; h < 2; ++h) {
            tt_l1_ptr uint32_t * tap = reinterpret_cast<tt_l1_ptr uint32_t *>(tap_addr) + 512 * h;
            tt_l1_ptr uint32_t * kernel = reinterpret_cast<tt_l1_ptr uint32_t *>(kernel_addr) + 512 * h;
            const tt_l1_ptr uint32_t * w = reinterpret_cast<const tt_l1_ptr uint32_t *>(block + block_window) + 48 * h;
            const uint32_t k = block + block_kernel + h * face_bytes;
            for (uint32_t r = 0; r < 16; ++r) {
                for (uint32_t i = 0; i < taps; ++i) {
                    const uint32_t s = t + i;
                    tap[16 * r + i] = s < 3 ? w[3 * r + s]
                                            : bits_at<x_elem>(block + 2 * block_bytes * (s - 3) + h * block_bytes + offsets[s - 3] + r * x_elem);
                    kernel[16 * r + i] = bits_at<kernel_elem>(k + (16 * r + i) * kernel_elem);
                }
            }
        }
    };
    auto qk_channel = [](uint32_t key_head, uint32_t i) {
        return (i < k_blocks ? 0 : key_heads * head_width) + key_head * head_width + (i % k_blocks) * 32;
    };
    auto v_channel = [](uint32_t unit) { return 2 * key_heads * head_width + unit * 32; };

    zero_l1(get_write_ptr(cb_gates), 4 * tile_bytes);
    zero_l1(get_write_ptr(cb_qk_taps), 2 * k_blocks * tile_bytes);
    zero_l1(get_write_ptr(cb_qk_kernel), 2 * k_blocks * tile_bytes);
    zero_l1(get_write_ptr(cb_v_taps), 2 * tile_bytes);
    zero_l1(get_write_ptr(cb_v_kernel), 2 * tile_bytes);
    zero_l1(get_write_ptr(cb_total), tile_bytes);
    zero_l1(get_write_ptr(cb_z), 2 * tile_bytes);
    zero_l1(get_write_ptr(cb_w), 2 * tile_bytes);

    // The region: the units' store pages (64 B aligned), then the scratch.
    const uint32_t head_first = unit_first / k_blocks, heads = (unit_last - 1) / k_blocks + 1 - head_first;
    const uint32_t units = unit_last - unit_first;
    const uint32_t pages = align_up(get_write_ptr(cb_region), block_bytes);
    const uint32_t scratch = pages + units * k_blocks * tile_bytes;
    auto head_section = [&](uint32_t j) { return scratch + j * head_bytes; };
    auto qk_block = [&](uint32_t j, uint32_t i) { return head_section(j) + gate_blocks * block_bytes + i * channel_block_bytes; };
    auto qk_window = [&](uint32_t j, uint32_t i, uint32_t k) {
        return head_section(j) + gate_blocks * block_bytes + 2 * k_blocks * channel_block_bytes + (i * windows + k) * window_bytes;
    };
    auto unit_section = [&](uint32_t unit) { return scratch + heads_max * head_bytes + (unit - unit_first) * unit_bytes; };
    auto z_block = [&](uint32_t unit, uint32_t t) { return unit_section(unit) + channel_block_bytes + 2 * block_bytes * t; };
    auto w_block = [&](uint32_t unit) { return unit_section(unit) + channel_block_bytes + 2 * block_bytes * tokens; };
    auto v_window = [&](uint32_t unit, uint32_t k) { return w_block(unit) + 2 * block_bytes + k * window_bytes; };
    // the gate blocks of head slot j: alpha of token t, b of token t, dt_bias, A
    auto gate_flat = [&](uint32_t operand, uint32_t h, uint32_t t) {
        return layouts[operand].first + h + (operand == operand_alpha || operand == operand_b ? t * gate_stride : 0);
    };
    auto gate_block = [&](uint32_t j, uint32_t operand, uint32_t t) {
        const uint32_t slot = operand == operand_alpha ? t : operand == operand_b ? tokens + t : operand == operand_dt ? 2 * tokens
                                                                                                                        : 2 * tokens + 1;
        return head_section(j) + slot * block_bytes;
    };
    // x_offsets[block][t]: offset of token t's x run in the block's 64 B blocks, per q / k block (head slot j, block i at
    // j 2 k_blocks + i), then per unit's v block.
    constexpr uint32_t qk_blocks_max = heads_max * 2 * k_blocks;
    uint8_t x_offsets[qk_blocks_max + heads_max * k_blocks][tokens];
    for (uint32_t j = 0; j < heads; ++j) {
        for (uint32_t i = 0; i < 2 * k_blocks; ++i) {
            for (uint32_t t = 0; t < tokens; ++t) {
                x_offsets[j * 2 * k_blocks + i][t] = place(layouts[operand_x], x_flat(t, qk_channel((head_first + j) % key_heads, i))).offset;
            }
        }
    }
    for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
        for (uint32_t t = 0; t < tokens; ++t) {
            x_offsets[qk_blocks_max + unit - unit_first][t] = place(layouts[operand_x], x_flat(t, v_channel(unit))).offset;
        }
    }
    for (uint32_t j = 0; j < heads; ++j) {
        const uint32_t h = head_first + j;
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t operand : per_token_gates) {
                const element_place at = place(layouts[operand], gate_flat(operand, h, t));
                read(operand, at.page, at.block, gate_block(j, operand, t), block_bytes);
            }
        }
        for (uint32_t operand : constant_gates) {
            const element_place at = place(layouts[operand], gate_flat(operand, h, 0));
            read(operand, at.page, at.block, gate_block(j, operand, 0), block_bytes);
        }
        for (uint32_t i = 0; i < 2 * k_blocks; ++i) {
            read_channel_block(qk_channel(h % key_heads, i), qk_block(j, i));
        }
    }
    for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
        read_channel_block(v_channel(unit), unit_section(unit));
        for (uint32_t t = 0; t < tokens; ++t) {
            read_run(operand_z, layouts[operand_z].first + t * z_stride + unit * 32, z_block(unit, t));
        }
        read_run(operand_w, layouts[operand_w].first + (unit % k_blocks) * 32, w_block(unit));
    }
    for (uint32_t u = 0; u < units; ++u) {
        for (uint32_t i = 0; i < k_blocks; ++i) {
            const uint32_t page = state_row * store_pages + (unit_first + u) * k_blocks + i;
            noc_async_read(state_acc.get_noc_addr(page), pages + (u * k_blocks + i) * tile_bytes, tile_bytes);
        }
    }
    noc_async_read_barrier();

    // This core has read its key heads' windows: tell each one's owner, once per key head.
    const uint32_t window_sem = get_semaphore(get_named_compile_time_arg_val("window_sem"));
    for (uint32_t j = 0; j < heads; ++j) {
        if (head_arg(j, 2) != 0) {
            noc_semaphore_inc(get_noc_addr(head_arg(j, 0), head_arg(j, 1), window_sem), 1);
        }
    }

    // The new windows of the blocks this core writes back: each unit's v block, and the q / k blocks of key head h where the
    // core holds unit 0 of value head h < H_k.
    for (uint32_t k = 0; k < windows; ++k) {
        const uint32_t t = window_token(k);
        for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
            build_window(unit_section(unit), x_offsets[qk_blocks_max + unit - unit_first], t, v_window(unit, k));
        }
        for (uint32_t j = 0; j < heads; ++j) {
            const uint32_t h = head_first + j;
            if (h < key_heads && h * k_blocks >= unit_first) {
                for (uint32_t i = 0; i < 2 * k_blocks; ++i) {
                    build_window(qk_block(j, i), x_offsets[j * 2 * k_blocks + i], t, qk_window(j, i, k));
                }
            }
        }
    }
    compiler_fence();
    cb_reserve_back(cb_window, 1);
    cb_push_back(cb_window, 1);

    const uint32_t mailbox = get_write_ptr(cb_mailbox);
    const uint32_t gate_sem = get_named_compile_time_arg_val("gate_sem");
    // Token t's inputs: per value head the gate inputs and q / k taps with kernel taps, per unit the v taps, at token 0 the state tiles.
    auto push_token = [&](uint32_t t) {
        uint32_t head = 0xffffffff;
        for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
            if (unit / k_blocks != head) {
                head = unit / k_blocks;
                const uint32_t j = head - head_first;
                // the gate inputs in the compute's order alpha, dt_bias, A, b
                for (uint32_t operand : gate_order) {
                    const uint32_t value = widen(layouts[operand].elem, gate_block(j, operand, t) +
                                                                            place(layouts[operand], gate_flat(operand, head, t)).offset);
                    push_column(cb_gates, [value](uint32_t) { return value; });
                }
                // the q / k taps of token t and the kernel taps of block i: tap r of channel c at (r, c)
                cb_reserve_back(cb_qk_taps, 2 * k_blocks);
                cb_reserve_back(cb_qk_kernel, 2 * k_blocks);
                for (uint32_t i = 0; i < 2 * k_blocks; ++i) {
                    qk_tiles(qk_block(j, i), x_offsets[j * 2 * k_blocks + i], t, get_write_ptr(cb_qk_taps) + i * tile_bytes,
                             get_write_ptr(cb_qk_kernel) + i * tile_bytes);
                }
                compiler_fence();
                cb_push_back(cb_qk_taps, 2 * k_blocks);
                cb_push_back(cb_qk_kernel, 2 * k_blocks);
            }
            // the v taps of token t and the kernel taps: channel r in row r, tap in column
            cb_reserve_back(cb_v_taps, 1);
            cb_reserve_back(cb_v_kernel, 1);
            v_tiles(unit_section(unit), x_offsets[qk_blocks_max + unit - unit_first], t, get_write_ptr(cb_v_taps), get_write_ptr(cb_v_kernel));
            compiler_fence();
            cb_push_back(cb_v_taps, 1);
            cb_push_back(cb_v_kernel, 1);
            if (t == 0) {
                push_state<k_blocks>(pages + (unit - unit_first) * k_blocks * tile_bytes);
            }
        }
    };
    // Per head: token t's sums of squares of its cores (slot s from the head's s-th core), its units' z and norm weights.
    auto finish_token = [&](uint32_t t) {
        for (uint32_t j = 0; j < heads; ++j) {
            const uint32_t cores = head_arg(j, 3);
            volatile tt_l1_ptr uint32_t * arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(gate_sem + j));
            noc_semaphore_wait_min(arrived, cores * (t + 1));
            invalidate_l1_cache();
            cb_reserve_back(cb_total, 1);
            volatile tt_l1_ptr uint32_t * total = words_at(get_write_ptr(cb_total));
            for (uint32_t s = 0; s < 32; ++s) {
                total[tile_element(0, s)] =
                    s < cores ? words_at(mailbox + ((t * heads_max + j) * k_blocks + s) * block_bytes)[0] : 0;
            }
            cb_push_back(cb_total, 1);
            const uint32_t h = head_first + j;
            for (uint32_t unit = h * k_blocks < unit_first ? unit_first : h * k_blocks; unit < unit_last && unit / k_blocks == h; ++unit) {
                const uint32_t z_offset = place(layouts[operand_z], layouts[operand_z].first + t * z_stride + unit * 32).offset;
                const uint32_t w_offset = place(layouts[operand_w], layouts[operand_w].first + (unit % k_blocks) * 32).offset;
                const uint32_t zb = z_block(unit, t), wb = w_block(unit);
                push_column(cb_z, [&](uint32_t r) {
                    return widen(layouts[operand_z].elem, zb + (r / 16) * block_bytes + z_offset + (r % 16) * layouts[operand_z].elem);
                });
                push_column(cb_w, [&](uint32_t r) {
                    return widen(layouts[operand_w].elem, wb + (r / 16) * block_bytes + w_offset + (r % 16) * layouts[operand_w].elem);
                });
            }
        }
    };
    // A core of one value head builds token t + 1's inputs before waiting for token t's sums, so the tiles are ready when its
    // output gate of token t ends. A core of two heads would need the second head's room first, so it keeps the order.
    push_token(0);
    for (uint32_t t = 0; t < tokens; ++t) {
        if (heads == 1 && t + 1 < tokens) {
            push_token(t + 1);
        }
        finish_token(t);
        if (heads != 1 && t + 1 < tokens) {
            push_token(t + 1);
        }
    }
    for (uint32_t j = 0; j < heads; ++j) {
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(gate_sem + j)), 0);
    }
    noc_async_atomic_barrier();
}
