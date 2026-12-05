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

// Compute of the hc_pre_rows program (hc_pre_rows.cpp), FP32 destination; every step an SFPU pass over FP32 values. One
// acquire for the core's w (at most 3) tiles: per tile j, sigmoid(gate tile j) x the mask (the rows past hc 0) x x's tile j
// in DEST j, summed down the rows (row 0), times the scale in row 0 and 0 below; packed to the output. Named compile args: scale (FP32 bits).
// Runtime args: w.

namespace {

constexpr uint32_t cb_x = 0, cb_gate = 1, cb_mask = 2, cb_out = 16;
constexpr uint32_t row0_dst = 5, mask_dst = 6, x_dst = 7;
uint32_t unpacked = cb_x;

void unpack_from(uint32_t cb) {
    if (cb != unpacked) {
        reconfig_data_format_srca(unpacked, cb);
        unpacked = cb;
    }
    copy_init(cb);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t scale = get_named_compile_time_arg_val("scale");
    const uint32_t w = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_x, cb_x, cb_out);
    cb_wait_front(cb_mask, 2);
    cb_wait_front(cb_gate, w);
    cb_wait_front(cb_x, w);
    tile_regs_acquire();
    unpack_from(cb_gate);
    for (uint32_t j = 0; j < w; ++j) {
        copy_tile(cb_gate, j, j);
    }
    unpack_from(cb_mask);
    copy_tile(cb_mask, 0, mask_dst);
    copy_tile(cb_mask, 1, row0_dst);
    sigmoid_tile_init();
    for (uint32_t j = 0; j < w; ++j) {
        sigmoid_tile(j);
    }
    mul_binary_tile_init();
    for (uint32_t j = 0; j < w; ++j) {
        mul_binary_tile(j, mask_dst, j);
    }
    for (uint32_t j = 0; j < w; ++j) {
        unpack_from(cb_x);
        copy_tile(cb_x, j, x_dst);
        mul_binary_tile_init();
        mul_binary_tile(j, x_dst, j);
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    for (uint32_t j = 0; j < w; ++j) {
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(j);
    }
    // row 0 only: the column sums times the scale, the rows below 0
    binop_with_scalar_tile_init();
    mul_unary_tile(row0_dst, scale);
    mul_binary_tile_init();
    for (uint32_t j = 0; j < w; ++j) {
        mul_binary_tile(j, row0_dst, j);
    }
    tile_regs_commit();
    cb_reserve_back(cb_out, w);
    tile_regs_wait();
    for (uint32_t j = 0; j < w; ++j) {
        pack_tile(j, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, w);
    cb_pop_front(cb_x, w);
    cb_pop_front(cb_gate, w);
    cb_pop_front(cb_mask, 2);
}
