// SPDX-License-Identifier: MIT

#include <cstdint>

// Phase zones for the device profiler where SSM_CONV_ZONES is defined (kernel_profiler.hpp's DeviceZoneScopedN).
#if defined(SSM_CONV_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define CV_ZONE(name) DeviceZoneScopedN(name)
#else
#define CV_ZONE(name)
#endif

#include "conv/ssm_conv_step_params.h"

// The reader of the one-token conv step (ssm_conv_step.cpp). Unit u of [first, last) is channels 32 u .. 32 u + 31; the
// core's r-th unit takes row r of every tile it pushes. Per unit it reads the K = taps - 1 history values of each channel
// (K fold rows of the store from fold_first + 32 K u, k fastest), its 32 x, its 32 x taps kernel values (tap fastest) and
// its 32 bias values, widening 16-bit values (BFLOAT16) to FLOAT32 bits. The fold rows, and x and the bias where their
// runs of 32 start a tile row (rows mode), are two face-row reads each; the kernel held [C, taps] in tiles is read as
// its unit tile's faces 0 and 2 (kernel_mode 1), held a channel a page as one block per channel (kernel_mode 2); any
// other layout is gathered element by element (the gather batch: per element address arithmetic, slow on these cores). Then it pushes the
// window's taps (tap k < K the history value k, tap K the token's x), the kernel's taps and the bias as FLOAT32 tiles,
// each window value rounded to BFLOAT16 (nearest even), and writes the rolled window (h_1 .. h_{K-1}, x) back over the
// unit's K fold rows in place, as 64 B face rows, after every read of them.
// Blackhole reads DRAM correctly only from a 64 B aligned source into a destination at the same offset mod 64, so every
// block lands in a 64 B aligned staging slot.
// With dynamic taps (dyn_heads > 0) it also reads the taps x dyn_heads dynamic taps (lag fastest) and pushes, per tap k, the
// value of lag taps - 1 - k of each channel's head (head = channel / (channels / dyn_heads)).
// Named compile args: taps, units_max, bias, dyn_heads, channels, fold_rows (the store row's fold rows), x_rows, bias_rows, kernel_mode, and
// per operand x, kernel, bias, dyn its layout (_elem, _tiled, _ne0, _ne1, _first, _page). Compile args: the TensorAccessorArgs of x, the kernel, the bias,
// the store and the dynamic taps. Runtime args: the addresses of x, the kernel, the bias and the store, fold_first (the
// history's first element in the fold's flat order), the first unit, one past the last, the dynamic taps' address.

namespace {

constexpr uint32_t cb_window = 0, cb_kernel = 1, cb_bias = 2, cb_dyn = 3;
constexpr uint32_t cb_staging = 24, cb_values = 25, cb_rolled = 26, cb_token = 28;
constexpr uint32_t tile_bytes = 4096;   // a FLOAT32 tile
constexpr uint32_t face_bytes = 1024;
constexpr uint32_t block_bytes = 64;    // the DRAM read alignment, and a face row of 16 FLOAT32 values
constexpr uint32_t staging_blocks = 2 * tile_bytes / block_bytes - 1;
constexpr uint32_t none = 0xffffffff;
constexpr uint32_t operand_x = 0, operand_kernel = 1, operand_bias = 2, operand_fold = 3, operand_dyn = 4;

using conv_step::align_up;
using conv_step::tile_element;

// An operand as its device tensor holds it: the element size, TILE or ROW_MAJOR pages, the tensor's last two logical
// dims (every higher dim is a run of whole pages) and the operand's first element in the tensor's flat order.
struct operand_layout {
    uint32_t elem;
    uint32_t tiled;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t first;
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

// Runs read through the staging buffer, staging_blocks 64 B blocks per round, one barrier per round; each block that
// holds some of a run's elements is read once per round (consecutive elements in one block share it).
template <uint32_t max_runs>
struct gather_batch {
    run runs[max_runs];
    uint32_t count = 0;
    uint32_t next_run = 0, next_element = 0;
    uint32_t round_run = 0, round_element = 0;

    void add(uint32_t operand, uint32_t flat, uint32_t n, uint32_t word) { runs[count++] = {operand, flat, n, word}; }

    template <typename Read>
    void issue(const operand_layout * layouts, uint32_t staging, const Read & read) {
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

    template <typename Read>
    void complete(const operand_layout * layouts, uint32_t staging, volatile tt_l1_ptr uint32_t * words, const Read & read) {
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

// FLOAT32 bits rounded to BFLOAT16 (nearest even; a NaN stays a quiet NaN), as FLOAT32 bits.
inline uint32_t bf16_round(uint32_t u) {
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) {
        return (u | 0x00400000u) & 0xffff0000u;
    }
    return (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
}

// Zero `bytes` of L1 from addr by reads of the core's zeros region; the caller waits on the read barrier.
inline void zero_l1(uint32_t addr, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, addr + done, bytes - done < MEM_ZEROS_SIZE ? bytes - done : MEM_ZEROS_SIZE);
    }
}

inline volatile tt_l1_ptr uint32_t * words_at(uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr); }

}  // namespace

void kernel_main() {
    CV_ZONE("CV-R-all");
    constexpr uint32_t taps = get_named_compile_time_arg_val("taps");
    constexpr uint32_t K = taps - 1;
    constexpr uint32_t units_max = get_named_compile_time_arg_val("units_max");
    constexpr bool has_bias = get_named_compile_time_arg_val("bias") == 1;
    constexpr uint32_t fold_rows = get_named_compile_time_arg_val("fold_rows");
    constexpr uint32_t words_per_unit = 32 * (2 * taps + 1);
    constexpr uint32_t x_word = 32 * K, kernel_word = x_word + 32, bias_word = kernel_word + 32 * taps;

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto kernel_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto bias_args = TensorAccessorArgs<kernel_args.next_compile_time_args_offset()>();
    constexpr auto store_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();
    constexpr auto dyn_args = TensorAccessorArgs<store_args.next_compile_time_args_offset()>();
    constexpr uint32_t dyn_heads = get_named_compile_time_arg_val("dyn_heads");
    constexpr uint32_t channels = get_named_compile_time_arg_val("channels");
    // the dynamic taps, all taps x dyn_heads of them, behind the units' words
    constexpr uint32_t dyn_word = units_max * words_per_unit;
    const auto x_acc = TensorAccessor(x_args, get_arg_val<uint32_t>(0), get_named_compile_time_arg_val("x_page"));
    const auto kernel_acc = TensorAccessor(kernel_args, get_arg_val<uint32_t>(1), get_named_compile_time_arg_val("kernel_page"));
    const auto bias_acc = TensorAccessor(bias_args, get_arg_val<uint32_t>(2), get_named_compile_time_arg_val("bias_page"));
    const auto store_acc = TensorAccessor(store_args, get_arg_val<uint32_t>(3), tile_bytes);
    const uint32_t fold_first = get_arg_val<uint32_t>(4);
    const uint32_t unit_first = get_arg_val<uint32_t>(5);
    const uint32_t unit_last = get_arg_val<uint32_t>(6);
    const uint32_t units = unit_last - unit_first;
    const auto dyn_acc = TensorAccessor(dyn_args, get_arg_val<uint32_t>(7), get_named_compile_time_arg_val("dyn_page"));

    const operand_layout layouts[] = {
        {get_named_compile_time_arg_val("x_elem"), get_named_compile_time_arg_val("x_tiled"), get_named_compile_time_arg_val("x_ne0"),
         get_named_compile_time_arg_val("x_ne1"), get_named_compile_time_arg_val("x_first")},
        {get_named_compile_time_arg_val("kernel_elem"), get_named_compile_time_arg_val("kernel_tiled"),
         get_named_compile_time_arg_val("kernel_ne0"), get_named_compile_time_arg_val("kernel_ne1"),
         get_named_compile_time_arg_val("kernel_first")},
        {get_named_compile_time_arg_val("bias_elem"), get_named_compile_time_arg_val("bias_tiled"),
         get_named_compile_time_arg_val("bias_ne0"), get_named_compile_time_arg_val("bias_ne1"),
         get_named_compile_time_arg_val("bias_first")},
        {4, 1, 32, fold_rows, 0},   // the store's row fold [1, rows, fold_rows, 32] FLOAT32
        {get_named_compile_time_arg_val("dyn_elem"), get_named_compile_time_arg_val("dyn_tiled"),
         get_named_compile_time_arg_val("dyn_ne0"), get_named_compile_time_arg_val("dyn_ne1"),
         get_named_compile_time_arg_val("dyn_first")},
    };
    auto read = [&](uint32_t operand, uint32_t page, uint32_t block, uint32_t dst) {
        switch (operand) {
            case operand_x: noc_async_read(x_acc.get_noc_addr(page, block), dst, block_bytes); break;
            case operand_kernel: noc_async_read(kernel_acc.get_noc_addr(page, block), dst, block_bytes); break;
            case operand_bias: noc_async_read(bias_acc.get_noc_addr(page, block), dst, block_bytes); break;
            case operand_dyn: noc_async_read(dyn_acc.get_noc_addr(page, block), dst, block_bytes); break;
            default: noc_async_read(store_acc.get_noc_addr(page, block), dst, block_bytes); break;
        }
    };

    // The tiles carry the core's units in their first rows. The other rows are not cleared (GGML_METALIUM_SSM_CONV_ZERO=1
    // clears them, =2 poisons them): the compute works row by row (element-wise products and sums of whole tiles) and the writer stores only
    // the units' rows, so what they hold never reaches the result.
    // 0 leave them, 1 clear them, 2 poison them (NaN and Inf bit patterns: a diagnosis of the rows' independence)
    constexpr uint32_t zero_mode = get_named_compile_time_arg_val("zero_rows");
    constexpr bool zero_rows = zero_mode != 0;
    const auto clear = [&](uint32_t addr, uint32_t bytes) {
        if constexpr (zero_mode == 2) {
            volatile tt_l1_ptr uint32_t * w = words_at(addr);
            for (uint32_t i = 0; i < bytes / 4; ++i) {
                w[i] = (i & 1) ? 0x7F800000u : 0x7FC00000u;
            }
        } else {
            zero_l1(addr, bytes);
        }
    };
    // split: the writer builds the kernel, bias and dynamic-taps tiles once cb_token says the staged and gathered values
    // are in L1 (kernels/conv/ssm_conv_step_params.h)
    constexpr bool split = get_named_compile_time_arg_val("split") == 1;
    cb_reserve_back(cb_window, taps);
    const uint32_t window = get_write_ptr(cb_window);
    if constexpr (zero_rows) {
        clear(window, taps * tile_bytes);
    }
    uint32_t kernel = 0;
    if constexpr (!split) {
        cb_reserve_back(cb_kernel, taps);
        kernel = get_write_ptr(cb_kernel);
        if constexpr (zero_rows) {
            clear(kernel, taps * tile_bytes);
        }
    }
    uint32_t bias = 0;
    if constexpr (has_bias && !split) {
        cb_reserve_back(cb_bias, 1);
        bias = get_write_ptr(cb_bias);
        if constexpr (zero_rows) {
            clear(bias, tile_bytes);
        }
    }
    uint32_t dyn = 0;
    if constexpr (dyn_heads != 0 && !split) {
        cb_reserve_back(cb_dyn, taps);
        dyn = get_write_ptr(cb_dyn);
        if constexpr (zero_rows) {
            clear(dyn, taps * tile_bytes);
        }
    }
    {
        CV_ZONE("CV-R-zwait");
        noc_async_read_barrier();
    }

    constexpr bool x_rows = get_named_compile_time_arg_val("x_rows") == 1;
    constexpr bool bias_rows = get_named_compile_time_arg_val("bias_rows") == 1;
    constexpr uint32_t kernel_mode = get_named_compile_time_arg_val("kernel_mode");
    const uint32_t staging = align_up(get_write_ptr(cb_staging), block_bytes);
    volatile tt_l1_ptr uint32_t * values = words_at(get_write_ptr(cb_values));

    // The direct reads: per unit a slot of the staging area (fold rows, x, bias: two 64 B blocks each; the kernel's faces).
    constexpr uint32_t kernel_elem = get_named_compile_time_arg_val("kernel_elem");
    constexpr uint32_t face_elems_bytes = 256 * kernel_elem;
    constexpr uint32_t kernel_slot = kernel_mode == 1 ? 2 * face_elems_bytes : kernel_mode == 2 ? 32 * block_bytes : 0;
    constexpr uint32_t unit_slot = (2 * K + 4) * block_bytes + kernel_slot;
    using params = conv_step::layout<taps, units_max, kernel_mode, kernel_elem>;
    static_assert(params::unit_slot == unit_slot && params::words_per_unit == words_per_unit && params::bias_word == bias_word &&
                  params::kernel_word == kernel_word && params::dyn_word == dyn_word, "the parameter tiles' layout");
    // the two 64 B blocks holding a run of 32 that starts a tile row at (page, offset) of an operand of `elem` bytes
    auto read_row = [&](uint32_t operand, uint32_t flat, uint32_t dst) {
        uint32_t page = 0, offset = 0;
        locate(layouts[operand], flat, page, offset);
        const uint32_t half = 256 * layouts[operand].elem;   // columns 16 .. 31: one face later
        read(operand, page, offset & ~(block_bytes - 1), dst);
        read(operand, page, (offset + half) & ~(block_bytes - 1), dst + block_bytes);
        return offset & (block_bytes - 1);
    };
    // element c of a row read by read_row (its offset in the first block `lead`)
    auto row_value = [&](uint32_t operand, uint32_t src, uint32_t lead, uint32_t c) {
        const uint32_t elem = layouts[operand].elem;
        const uint32_t addr = src + (c < 16 ? lead + c * elem : block_bytes + lead + (c - 16) * elem);
        return elem == 4 ? *reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr)
                         : uint32_t(*reinterpret_cast<volatile tt_l1_ptr uint16_t *>(addr)) << 16;
    };
    uint32_t x_lead = 0, bias_lead = 0;
    gather_batch<4 * units_max + 1> batch;
    constexpr uint32_t dyn_runs = get_named_compile_time_arg_val("dyn_rows");   // tile-row runs of 32 dynamic taps, 0: gathered
    constexpr bool dyn_rows = dyn_runs != 0;
    const uint32_t dyn_slot = staging + units_max * unit_slot;   // the runs' blocks (dyn_rows), else the gather area
    uint32_t dyn_leads[dyn_runs > 0 ? dyn_runs : 1] = {};
    {
        if constexpr (dyn_heads != 0 && dyn_rows) {
            for (uint32_t j = 0; j < dyn_runs; ++j) {
                dyn_leads[j] = read_row(operand_dyn, layouts[operand_dyn].first + 32 * j, dyn_slot + j * 2 * block_bytes);
            }
        }
        for (uint32_t r = 0; r < units; ++r) {
            const uint32_t unit = unit_first + r, slot = staging + r * unit_slot, base = r * words_per_unit;
            for (uint32_t j = 0; j < K; ++j) {
                read_row(operand_fold, fold_first + 32 * K * unit + 32 * j, slot + 2 * j * block_bytes);
            }
            if constexpr (x_rows) {
                x_lead = read_row(operand_x, layouts[operand_x].first + 32 * unit, slot + 2 * K * block_bytes);
            } else {
                batch.add(operand_x, layouts[operand_x].first + 32 * unit, 32, base + x_word);
            }
            if constexpr (has_bias) {
                if constexpr (bias_rows) {
                    bias_lead = read_row(operand_bias, layouts[operand_bias].first + 32 * unit, slot + (2 * K + 2) * block_bytes);
                } else {
                    batch.add(operand_bias, layouts[operand_bias].first + 32 * unit, 32, base + bias_word);
                }
            }
            const uint32_t kslot = slot + (2 * K + 4) * block_bytes;
            if constexpr (kernel_mode == 1) {
                // channels 32 unit .. in rows 0 .. 31 of one tile, taps in columns 0 .. taps - 1: faces 0 and 2
                uint32_t page = 0, offset = 0;
                locate(layouts[operand_kernel], 32 * taps * unit, page, offset);
                noc_async_read(kernel_acc.get_noc_addr(page, 0), kslot, face_elems_bytes);
                noc_async_read(kernel_acc.get_noc_addr(page, 2 * face_elems_bytes), kslot + face_elems_bytes, face_elems_bytes);
            } else if constexpr (kernel_mode == 2) {
                // a channel a page, its taps in row 0
                for (uint32_t c = 0; c < 32; ++c) {
                    noc_async_read(kernel_acc.get_noc_addr(32 * unit + c, 0), kslot + c * block_bytes, block_bytes);
                }
            } else {
                batch.add(operand_kernel, layouts[operand_kernel].first + 32 * taps * unit, 32 * taps, base + kernel_word);
            }
        }
        {
            CV_ZONE("CV-R-rwait");
            noc_async_read_barrier();
        }
        // the direct reads' values into the unit's words
        for (uint32_t r = 0; r < units; ++r) {
            const uint32_t slot = staging + r * unit_slot, base = r * words_per_unit;
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t src = slot + 2 * j * block_bytes;
                for (uint32_t c = 0; c < 32; ++c) {
                    values[base + 32 * j + c] = row_value(operand_fold, src, 0, c);
                }
            }
            if constexpr (x_rows) {
                for (uint32_t c = 0; c < 32; ++c) {
                    values[base + x_word + c] = row_value(operand_x, slot + 2 * K * block_bytes, x_lead, c);
                }
            }
            if constexpr (has_bias && bias_rows) {
                for (uint32_t c = 0; c < 32; ++c) {
                    values[base + bias_word + c] = row_value(operand_bias, slot + (2 * K + 2) * block_bytes, bias_lead, c);
                }
            }
            // the staged kernel blocks stay where they are: the parameter tiles read them (kernel_mode != 0)
        }
        if constexpr (dyn_heads != 0 && dyn_rows) {
            for (uint32_t i = 0; i < taps * dyn_heads; ++i) {
                values[dyn_word + i] = row_value(operand_dyn, dyn_slot + (i / 32) * 2 * block_bytes, dyn_leads[i / 32], i % 32);
            }
        } else if constexpr (dyn_heads != 0) {
            batch.add(operand_dyn, layouts[operand_dyn].first, taps * dyn_heads, dyn_word);
        }
        // the rest element by element, through the area behind the units' slots
        if (batch.count != 0) {
            const uint32_t gather_staging = staging + units_max * unit_slot + dyn_runs * 2 * block_bytes;
            batch.issue(layouts, gather_staging, read);
            batch.complete(layouts, gather_staging, values, read);
        }
    }
    if constexpr (split) {
        cb_reserve_back(cb_token, 1);
        cb_push_back(cb_token, 1);
    }

    // The tiles and the rolled windows.
    const uint32_t rolled = align_up(get_write_ptr(cb_rolled), block_bytes);
    {
    CV_ZONE("CV-R-tiles");
    // tap by tap, each window tile pushed when built: the compute starts on a tap's product while the next is built
    for (uint32_t k = 0; k < taps; ++k) {
        tt_l1_ptr uint32_t * tile = reinterpret_cast<tt_l1_ptr uint32_t *>(window + k * tile_bytes);
        for (uint32_t r = 0; r < units; ++r) {
            const tt_l1_ptr uint32_t * v = const_cast<const tt_l1_ptr uint32_t *>(values) + r * words_per_unit;
            tt_l1_ptr uint32_t * out = reinterpret_cast<tt_l1_ptr uint32_t *>(rolled) + r * 32 * K;
            // row r of a tile: columns 0 .. 15 from tile_element(r, 0), columns 16 .. 31 one face (256 words) later
            const uint32_t row = tile_element(r, 0);
            for (uint32_t c = 0; c < 32; ++c) {
                // tap k < K the history value k, tap K the token's x; the rolled window is taps 1 .. K
                const uint32_t w = bf16_round(k < K ? v[c * K + k] : v[x_word + c]);
                tile[row + (c < 16 ? c : 240 + c)] = w;
                if (k != 0) {
                    out[c * K + k - 1] = w;
                }
            }
        }
        cb_push_back(cb_window, 1);
    }
    if constexpr (!split) {
        conv_step::param_tiles<taps, units_max, kernel_mode, kernel_elem, has_bias, dyn_heads, channels>(
            units, unit_first, staging, get_write_ptr(cb_values), kernel, bias, dyn, [](uint32_t) { cb_push_back(cb_kernel, 1); });
    }
    }
    if constexpr (!split) {
        if constexpr (has_bias) {
            cb_push_back(cb_bias, 1);
        }
        if constexpr (dyn_heads != 0) {
            cb_push_back(cb_dyn, taps);
        }
    }

    // The rolled windows over the units' fold rows: each row's 32 values are two 64 B face rows of its tile.
    {
    CV_ZONE("CV-R-wb");
    const operand_layout & fold = layouts[operand_fold];
    for (uint32_t r = 0; r < units; ++r) {
        for (uint32_t j = 0; j < K; ++j) {
            uint32_t page = 0, offset = 0;
            locate(fold, fold_first + 32 * K * (unit_first + r) + 32 * j, page, offset);
            const uint32_t src = rolled + (r * K + j) * 2 * block_bytes;
            noc_async_write(src, store_acc.get_noc_addr(page, offset), block_bytes);
            noc_async_write(src + block_bytes, store_acc.get_noc_addr(page, offset + face_bytes), block_bytes);
        }
    }
    noc_async_write_barrier();
    }
}
