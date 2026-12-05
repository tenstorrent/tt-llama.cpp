// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the hc_stream_mix program (hc_stream_mix.cpp): per output tile, for each stream s the x tile to DEST 1 and
// the gate tile to DEST 2, the sigmoid of DEST 2, their product into DEST 0 (s = 0) or DEST 1 added to DEST 0, all SFPU
// on the FP32 destination; then the scale, and one pack in the output's format. x and the gate share a format, so one copy
// init serves both CBs. Must match hc_stream_mix_reader's block order.
// Named compile args: hc, block, scaled, scale_bits (the scale as FP32 bits). Runtime args: first, last.

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t block = get_named_compile_time_arg_val("block");
    constexpr bool scaled = get_named_compile_time_arg_val("scaled") == 1;
    constexpr uint32_t scale_bits = get_named_compile_time_arg_val("scale_bits");
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t last = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_x = 0, cb_gate = 1, cb_out = 16;
    constexpr uint32_t acc = 0, product = 1, gate = 2;

    compute_kernel_hw_startup(cb_x, cb_gate, cb_out);
    for (uint32_t i = first; i < last; i += block) {
        const uint32_t n = last - i < block ? last - i : block;
        cb_wait_front(cb_x, block * hc);
        cb_wait_front(cb_gate, block * hc);
        for (uint32_t k = 0; k < n; ++k) {
            tile_regs_acquire();
            for (uint32_t s = 0; s < hc; ++s) {
                copy_init(cb_x);
                copy_tile(cb_x, k * hc + s, product);
                copy_tile(cb_gate, k * hc + s, gate);
                sigmoid_tile_init();
                sigmoid_tile(gate);
                mul_binary_tile_init();
                mul_binary_tile(product, gate, s == 0 ? acc : product);
                if (s > 0) {
                    add_binary_tile_init();
                    add_binary_tile(acc, product, acc);
                }
            }
            if constexpr (scaled) {
                binop_with_scalar_tile_init();
                mul_unary_tile(acc, scale_bits);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_tile(acc, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_x, block * hc);
        cb_pop_front(cb_gate, block * hc);
    }
}
