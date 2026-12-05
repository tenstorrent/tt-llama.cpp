// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the moe_situ program (moe_situ.cpp), on the FP32 destination, per output tile: DEST 0 = tanh(g gate_in)
// gate_out, DEST 1 = sigmoid(g), DEST 0 *= DEST 1; DEST 1 = u, under up_tanh tanh(u up_in) up_out; DEST 0 *= DEST 1,
// packed once in the output's format. The ggml order of the operations (moe-situ.hpp), each rounded to FP32.
// Named compile args: gate_in, gate_out, up_in, up_out (FP32 bits), up_tanh. Runtime args: the tile count.

namespace {

constexpr uint32_t cb_gate = 0, cb_up = 1, cb_out = 16;
uint32_t unpacked = cb_gate;

void copy_from(uint32_t cb, uint32_t dst) {
    if (cb != unpacked) {
        reconfig_data_format_srca(unpacked, cb);
        unpacked = cb;
    }
    copy_init(cb);
    copy_tile(cb, 0, dst);
}

// DEST d = tanh(DEST d in) out
void scaled_tanh(uint32_t d, uint32_t in, uint32_t out) {
    binop_with_scalar_tile_init();
    mul_unary_tile(d, in);
    tanh_tile_init();
    tanh_tile(d);
    binop_with_scalar_tile_init();
    mul_unary_tile(d, out);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t gate_in = get_named_compile_time_arg_val("gate_in");
    constexpr uint32_t gate_out = get_named_compile_time_arg_val("gate_out");
    constexpr bool up_tanh = get_named_compile_time_arg_val("up_tanh") == 1;
    constexpr uint32_t up_in = get_named_compile_time_arg_val("up_in");
    constexpr uint32_t up_out = get_named_compile_time_arg_val("up_out");
    const uint32_t count = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_gate, cb_up, cb_out);
    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(cb_gate, 1);
        cb_wait_front(cb_up, 1);
        tile_regs_acquire();
        copy_from(cb_gate, 0);
        scaled_tanh(0, gate_in, gate_out);
        copy_from(cb_gate, 1);
        sigmoid_tile_init();
        sigmoid_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        copy_from(cb_up, 1);
        if constexpr (up_tanh) {
            scaled_tanh(1, up_in, up_out);
        }
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        cb_pop_front(cb_gate, 1);
        cb_pop_front(cb_up, 1);
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
}
