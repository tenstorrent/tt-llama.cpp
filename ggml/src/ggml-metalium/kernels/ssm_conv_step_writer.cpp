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

// The writer of the one-token conv step (ssm_conv_step.cpp): the core's output tile holds unit r of [first, last) in row
// r; unit u goes to page u of the [1, 1, 1, C] FLOAT32 output as row 0 of a tile whose other rows are zero.
// With out_bf16 the output is BFLOAT16, each value rounded once (nearest even).
// With split it first builds the kernel, bias and dynamic-taps tiles from the reader's staged blocks and gathered words
// once the reader's cb_token arrives (kernels/conv/ssm_conv_step_params.h); it issues no reads but the zeros' then.
// Named compile args: units_max, out_bf16, split, and for split taps, kernel_mode, kernel_elem, bias, dyn_heads, channels,
// zero_rows. Compile args: the output's TensorAccessorArgs. Runtime args: its address, the first
// unit, one past the last.

namespace {
constexpr uint32_t cb_kernel = 1, cb_bias = 2, cb_dyn = 3;
constexpr uint32_t cb_out = 16, cb_staging = 24, cb_values = 25, cb_tiles = 27, cb_token = 28;
constexpr uint32_t tile_bytes = 4096;   // a FLOAT32 tile
constexpr uint32_t face_bytes = 1024;
constexpr uint32_t face_row_bytes = 64;  // 16 FLOAT32 values

// The byte offset of row r's face row of columns 0 .. 15 in a FLOAT32 tile; columns 16 .. 31 are one face later.
constexpr uint32_t face_row(uint32_t r) { return (r / 16) * 2 * face_bytes + (r % 16) * face_row_bytes; }
}  // namespace

void kernel_main() {
    CV_ZONE("CV-W-all");
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr bool out_bf16 = get_named_compile_time_arg_val("out_bf16") == 1;
    constexpr uint32_t out_tile_bytes = out_bf16 ? tile_bytes / 2 : tile_bytes;
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), out_tile_bytes);
    const uint32_t unit_first = get_arg_val<uint32_t>(1);
    const uint32_t unit_last = get_arg_val<uint32_t>(2);
    const uint32_t units = unit_last - unit_first;

    const uint32_t tiles = get_write_ptr(cb_tiles);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t done = 0; done < units * tile_bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, tiles + done, MEM_ZEROS_SIZE);
    }
    constexpr bool split = get_named_compile_time_arg_val("split") == 1;
    if constexpr (split) {
        constexpr uint32_t taps = get_named_compile_time_arg_val("taps");
        constexpr uint32_t units_max = get_named_compile_time_arg_val("units_max");
        constexpr uint32_t kernel_mode = get_named_compile_time_arg_val("kernel_mode");
        constexpr uint32_t kernel_elem = get_named_compile_time_arg_val("kernel_elem");
        constexpr bool has_bias = get_named_compile_time_arg_val("bias") == 1;
        constexpr uint32_t dyn_heads = get_named_compile_time_arg_val("dyn_heads");
        constexpr uint32_t channels = get_named_compile_time_arg_val("channels");
        constexpr uint32_t zero_mode = get_named_compile_time_arg_val("zero_rows");
        // the tiles' rows of no unit as the reader leaves its own: 0 left, 1 cleared, 2 poisoned (diagnosis)
        const auto clear = [&](uint32_t addr, uint32_t bytes) {
            if constexpr (zero_mode == 2) {
                volatile tt_l1_ptr uint32_t * w = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr);
                for (uint32_t i = 0; i < bytes / 4; ++i) {
                    w[i] = (i & 1) ? 0x7F800000u : 0x7FC00000u;
                }
            } else if constexpr (zero_mode == 1) {
                for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
                    noc_async_read(zeros, addr + done, bytes - done < MEM_ZEROS_SIZE ? bytes - done : MEM_ZEROS_SIZE);
                }
            }
        };
        cb_reserve_back(cb_kernel, taps);
        const uint32_t kernel = get_write_ptr(cb_kernel);
        clear(kernel, taps * tile_bytes);
        uint32_t bias = 0, dyn = 0;
        if constexpr (has_bias) {
            cb_reserve_back(cb_bias, 1);
            bias = get_write_ptr(cb_bias);
            clear(bias, tile_bytes);
        }
        if constexpr (dyn_heads != 0) {
            cb_reserve_back(cb_dyn, taps);
            dyn = get_write_ptr(cb_dyn);
            clear(dyn, taps * tile_bytes);
        }
        noc_async_read_barrier();
        {
            CV_ZONE("CV-W-wait");
            cb_wait_front(cb_token, 1);
        }
        invalidate_l1_cache();   // the staged blocks came by the reader's NoC reads, the words by its stores
        {
            CV_ZONE("CV-W-params");
            conv_step::param_tiles<taps, units_max, kernel_mode, kernel_elem, has_bias, dyn_heads, channels>(
                units, unit_first, conv_step::align_up(get_write_ptr(cb_staging), conv_step::block_bytes), get_write_ptr(cb_values),
                kernel, bias, dyn, [](uint32_t) { cb_push_back(cb_kernel, 1); });
        }
        if constexpr (has_bias) {
            cb_push_back(cb_bias, 1);
        }
        if constexpr (dyn_heads != 0) {
            cb_push_back(cb_dyn, taps);
        }
        cb_pop_front(cb_token, 1);
    } else {
        noc_async_read_barrier();
    }

    cb_wait_front(cb_out, 1);
    const uint32_t rows = get_read_ptr(cb_out);
    for (uint32_t r = 0; r < units; ++r) {
        volatile tt_l1_ptr uint32_t * src = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(rows + face_row(r));
        if constexpr (out_bf16) {
            // a BFLOAT16 tile: faces of 512 B; row 0 is face 0's first 16 values and face 1's
            volatile tt_l1_ptr uint16_t * dst = reinterpret_cast<volatile tt_l1_ptr uint16_t *>(tiles + r * tile_bytes);
            for (uint32_t c = 0; c < 16; ++c) {
                for (uint32_t f = 0; f < 2; ++f) {
                    uint32_t u = src[f * (face_bytes / 4) + c];
                    u = ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) ? ((u | 0x00400000u) & 0xffff0000u)
                                                                                      : ((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
                    dst[f * 256 + c] = uint16_t(u >> 16);
                }
            }
        } else {
            volatile tt_l1_ptr uint32_t * dst = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(tiles + r * tile_bytes);
            for (uint32_t c = 0; c < 16; ++c) {
                dst[c] = src[c];
                dst[face_bytes / 4 + c] = src[face_bytes / 4 + c];
            }
        }
        noc_async_write_page(unit_first + r, out, tiles + r * tile_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, 1);
}
