// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

// The one-token conv step's parameter tiles (ssm_conv_step.cpp): per tap the kernel tile, the bias tile and per tap the
// dynamic-taps tile, unit r of the core in row r, channel c of the unit in column c. Built by the reader, or by the writer
// once the reader's token says the staged blocks and gathered words are in L1 (GGML_METALIUM_SSM_CONV_SPLIT).
namespace conv_step {

constexpr uint32_t tile_bytes = 4096;   // a FLOAT32 tile
constexpr uint32_t block_bytes = 64;    // the DRAM read alignment, and a face row of 16 FLOAT32 values

// Element (r, c) of a 32 x 32 tile: face (r / 16) * 2 + c / 16, at (r % 16) * 16 + c % 16 in the face.
constexpr uint32_t tile_element(uint32_t r, uint32_t c) { return ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16; }

constexpr uint32_t align_up(uint32_t addr, uint32_t alignment) { return (addr + alignment - 1) & ~(alignment - 1); }

// The unit words and staging slots the reader fills: per unit words_per_unit words (K history rows of 32, x, taps x 32
// kernel values, bias), the dynamic taps behind all units' words; per unit a staging slot whose kernel blocks start
// after the fold rows', x's and the bias's blocks.
template <uint32_t taps, uint32_t units_max, uint32_t kernel_mode, uint32_t kernel_elem>
struct layout {
    static constexpr uint32_t K = taps - 1;
    static constexpr uint32_t words_per_unit = 32 * (2 * taps + 1);
    static constexpr uint32_t x_word = 32 * K, kernel_word = x_word + 32, bias_word = kernel_word + 32 * taps;
    static constexpr uint32_t dyn_word = units_max * words_per_unit;
    static constexpr uint32_t face_elems_bytes = 256 * kernel_elem;
    static constexpr uint32_t kernel_slot = kernel_mode == 1 ? 2 * face_elems_bytes : kernel_mode == 2 ? 32 * block_bytes : 0;
    static constexpr uint32_t unit_slot = (2 * K + 4) * block_bytes + kernel_slot;
    static constexpr uint32_t kernel_offset = (2 * K + 4) * block_bytes;   // in a unit's slot
};

// The kernel taps come from the staged blocks (kernel_mode 1: the unit tile's faces 0 and 2, 2: a block per channel) or
// the gathered words (kernel_mode 0); the bias and the dynamic taps from the gathered words. The kernel's tiles are built
// tap by tap, kernel_tap(k) called after tile k (its push: the compute starts on a tap's product as soon as it can).
template <uint32_t taps, uint32_t units_max, uint32_t kernel_mode, uint32_t kernel_elem, bool has_bias, uint32_t dyn_heads,
          uint32_t channels, typename KernelTap>
inline void param_tiles(uint32_t units, uint32_t unit_first, uint32_t staging, uint32_t values_addr, uint32_t kernel,
                        uint32_t bias, uint32_t dyn, KernelTap kernel_tap) {
    using L = layout<taps, units_max, kernel_mode, kernel_elem>;
    const volatile tt_l1_ptr uint32_t * values = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(values_addr);
    for (uint32_t k = 0; k < taps; ++k) {
        for (uint32_t r = 0; r < units; ++r) {
            const uint32_t base = r * L::words_per_unit;
            const uint32_t kslot = staging + r * L::unit_slot + L::kernel_offset;
            const uint32_t row = tile_element(r, 0);
            (void)base;
            (void)kslot;
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t e = row + (c < 16 ? c : 240 + c);
                uint32_t value;
                if constexpr (kernel_mode != 0) {
                    const uint32_t addr = kernel_mode == 1 ? kslot + (c / 16) * L::face_elems_bytes + ((c % 16) * 16 + k) * kernel_elem
                                                           : kslot + c * block_bytes + k * kernel_elem;
                    value = kernel_elem == 4 ? *reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr)
                                             : uint32_t(*reinterpret_cast<volatile tt_l1_ptr uint16_t *>(addr)) << 16;
                } else {
                    value = values[base + L::kernel_word + c * taps + k];
                }
                reinterpret_cast<tt_l1_ptr uint32_t *>(kernel + k * tile_bytes)[e] = value;
            }
        }
        kernel_tap(k);
    }
    for (uint32_t r = 0; r < units; ++r) {
        const uint32_t base = r * L::words_per_unit;
        const uint32_t row = tile_element(r, 0);
        (void)base;
        (void)row;
        for (uint32_t c = 0; c < 32 && (has_bias || dyn_heads != 0); ++c) {
            const uint32_t e = row + (c < 16 ? c : 240 + c);
            if constexpr (has_bias) {
                reinterpret_cast<tt_l1_ptr uint32_t *>(bias)[e] = values[base + L::bias_word + c];
            }
            if constexpr (dyn_heads != 0) {
                // tap k of the window is lag taps - 1 - k of the dynamic taps of the channel's head
                const uint32_t h = (32 * (unit_first + r) + c) / (channels / dyn_heads);
                for (uint32_t k = 0; k < taps; ++k) {
                    reinterpret_cast<tt_l1_ptr uint32_t *>(dyn + k * tile_bytes)[e] = values[L::dyn_word + h * taps + (taps - 1 - k)];
                }
            }
        }
    }
}

}  // namespace conv_step
