// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// The one-row decode SWIGLU compute (glu_row.hpp), FP32 destination: per tile of this core, gate (circular buffer 0) into
// DEST 0 and up (circular buffer 1) into DEST 1, then on the SFPU over the rows of faces 0 and 1 that hold row 0
// (VectorMode::R): silu(gate) in FP32, times up in FP32, packed to BFLOAT16 once (circular buffer 16). Runtime args:
// 0 tile_begin, 1 tile_end.
void kernel_main() {
    constexpr uint32_t cb_gate = 0, cb_up = 1, cb_out = 16;
    constexpr int row0 = 2;
    const uint32_t tile_begin = get_arg_val<uint32_t>(0);
    const uint32_t tile_end = get_arg_val<uint32_t>(1);
    if (tile_begin >= tile_end) {
        return;
    }
    const uint32_t n = tile_end - tile_begin;
    compute_kernel_hw_startup(cb_gate, cb_up, cb_out);
    cb_wait_front(cb_gate, n);
    cb_wait_front(cb_up, n);
    copy_init(cb_gate);
    for (uint32_t i = 0; i < n; i++) {
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        copy_tile(cb_gate, i, 0);
        copy_tile(cb_up, i, 1);
        silu_tile_init();
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, row0), 0, ckernel::VectorMode::R));
        mul_binary_tile_init();
        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul,
                               (APPROX, ckernel::BinaryOp::MUL, row0, DST_ACCUM_MODE), 0, 1, 0, ckernel::VectorMode::R)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
    cb_pop_front(cb_gate, n);
    cb_pop_front(cb_up, n);
}
