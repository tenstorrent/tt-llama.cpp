// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the heads_gate program (heads_gate.cpp), on the FP32 destination, per tile: x in DEST 0, the gate in DEST 1,
// sigmoid of DEST 1, the product packed. Runtime args: count.

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_x = 0, cb_g = 1, cb_out = 16;
    compute_kernel_hw_startup(cb_x, cb_g, cb_out);
    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(cb_x, 1);
        cb_wait_front(cb_g, 1);
        tile_regs_acquire();
        copy_init(cb_x);
        copy_tile(cb_x, 0, 0);
        copy_init(cb_g);
        copy_tile(cb_g, 0, 1);
        sigmoid_tile_init();
        sigmoid_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_x, 1);
        cb_pop_front(cb_g, 1);
    }
}
