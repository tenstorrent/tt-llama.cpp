// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

// Compute of the gdn_gated_norm program (gdn_gated_norm.cpp), all on the FP32 destination: per unit, the squares of its
// col_tiles x tiles summed tile by tile in DEST 0, the row sums to column 0, times 1 / width, plus eps, rsqrt, packed to
// cb_scale; then per tile column j: x times gamma's row 0 (SFPU row broadcast) times cb_scale's column 0 (SFPU column
// broadcast) times gate(z) (SiLU, or the sigmoid under sigmoid_gate), packed once in the output's format. Must match
// gdn_gated_norm_reader's unit order.
// Named compile args: col_tiles, inv_width and eps (FP32 bits), sigmoid_gate. Runtime args: first, last.

namespace {

constexpr uint32_t cb_x = 0, cb_gamma = 1, cb_z = 2, cb_scale = 3, cb_out = 16;
uint32_t unpacked = cb_x, packed = cb_out;

void copy_from(uint32_t cb, uint32_t tile, uint32_t dst) {
    if (cb != unpacked) {
        reconfig_data_format_srca(unpacked, cb);
        unpacked = cb;
    }
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

void pack_to(uint32_t cb) {
    if (cb != packed) {
        pack_reconfig_data_format(packed, cb);
        packed = cb;
    }
    pack_tile(0, cb);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t inv_width = get_named_compile_time_arg_val("inv_width");
    constexpr uint32_t eps = get_named_compile_time_arg_val("eps");
    constexpr bool sigmoid_gate = get_named_compile_time_arg_val("sigmoid_gate") == 1;
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t last = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_x, cb_gamma, cb_out);
    cb_wait_front(cb_gamma, cols);
    for (uint32_t u = first; u < last; ++u) {
        cb_wait_front(cb_x, cols);
        tile_regs_acquire();
        copy_from(cb_x, 0, 0);
        square_tile_init();
        square_tile(0);
        for (uint32_t j = 1; j < cols; ++j) {
            copy_from(cb_x, j, 1);
            square_tile_init();
            square_tile(1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_width);
        add_unary_tile(0, eps);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        cb_reserve_back(cb_scale, 1);
        tile_regs_wait();
        pack_to(cb_scale);
        tile_regs_release();
        cb_push_back(cb_scale, 1);
        cb_wait_front(cb_scale, 1);
        cb_wait_front(cb_z, cols);
        for (uint32_t j = 0; j < cols; ++j) {
            tile_regs_acquire();
            copy_from(cb_x, j, 0);
            copy_from(cb_gamma, j, 1);
            sfpu_mul_bcast_row_init();
            sfpu_mul_bcast_row(0, 1);
            copy_from(cb_scale, 0, 1);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);
            copy_from(cb_z, j, 1);
            if constexpr (sigmoid_gate) {
                sigmoid_tile_init();
                sigmoid_tile(1);
            } else {
                silu_tile_init();
                silu_tile(1);
            }
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_to(cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_z, cols);
        cb_pop_front(cb_scale, 1);
        cb_pop_front(cb_x, cols);
    }
}
