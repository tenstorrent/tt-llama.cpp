// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

// Compute of the hc_post_norm program (hc_post_norm.cpp), FP32 destination in full-sync mode (8 tiles); every arithmetic
// step is an SFPU pass over FP32 values (no FPU math). The gate: outer x sigmoid(inner x the gate rows tile) (w_s in row s),
// kept in DEST 7 through pass 1. Pass 1, one acquire for the core's w (at most 3) tiles: r_j = residual_j + (w x x_j's row 0
// broadcast down the rows) in DEST j, r_j x r_j summed into DEST 3 and reduced along each row (row s's sum in column 0);
// packed: r to the held FP32 r tiles and the r output, the sums as the partial. The root (k 0) reduces its gather tile down
// the columns (row 0: each group's sums of squares, core m's in group m / 32). Pass 2, one acquire: r_j x gamma_j, then the
// scales, rsqrt(the groups' sums / n + eps) in column 0, broadcast along the columns, packed to the xn output. Must match
// the reader's push order. Named compile args: groups, inner, outer, inv_width, eps (FP32 bits). Runtime args: w, k.

namespace {

constexpr uint32_t cb_x = 0, cb_res = 1, cb_gamma = 2, cb_gate = 3, cb_r = 5, cb_partial = 6, cb_gather = 7,
                   cb_root = 8, cb_scale = 10, cb_r_out = 16, cb_xn = 17;
constexpr uint32_t acc = 3, tmp_w = 4, tmp_x = 5, tmp_sq = 6, gate = 7, scale = 7;
uint32_t unpacked = cb_res, packed = cb_r_out;

void unpack_from(uint32_t cb) {
    if (cb != unpacked) {
        reconfig_data_format_srca(unpacked, cb);
        unpacked = cb;
    }
    copy_init(cb);
}

void pack_to(uint32_t cb) {
    if (cb != packed) {
        pack_reconfig_data_format(packed, cb);
        packed = cb;
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t groups = get_named_compile_time_arg_val("groups");
    constexpr uint32_t inner = get_named_compile_time_arg_val("inner");
    constexpr uint32_t outer = get_named_compile_time_arg_val("outer");
    constexpr uint32_t inv_width = get_named_compile_time_arg_val("inv_width");
    constexpr uint32_t eps = get_named_compile_time_arg_val("eps");
    const uint32_t w = get_arg_val<uint32_t>(0);
    const uint32_t k = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_res, cb_res, cb_r_out);

    // pass 1: the gate, r = residual + w x x, the row sums of r^2
    cb_wait_front(cb_gate, 1);
    cb_wait_front(cb_x, w);
    cb_wait_front(cb_res, w);
    tile_regs_acquire();
    unpack_from(cb_gate);
    copy_tile(cb_gate, 0, gate);
    binop_with_scalar_tile_init();
    mul_unary_tile(gate, inner);
    sigmoid_tile_init();
    sigmoid_tile(gate);
    binop_with_scalar_tile_init();
    mul_unary_tile(gate, outer);
    unpack_from(cb_res);
    for (uint32_t j = 0; j < w; ++j) {
        copy_tile(cb_res, j, j);
    }
    for (uint32_t j = 0; j < w; ++j) {
        unpack_from(cb_x);
        copy_tile(cb_x, j, tmp_x);
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(gate, tmp_w);
        sfpu_mul_bcast_row_init();
        sfpu_mul_bcast_row(tmp_w, tmp_x);
        add_binary_tile_init();
        add_binary_tile(j, tmp_w, j);
        mul_binary_tile_init();
        mul_binary_tile(j, j, j == 0 ? acc : tmp_sq);
        if (j > 0) {
            add_binary_tile_init();
            add_binary_tile(acc, tmp_sq, acc);
        }
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(acc);
    tile_regs_commit();
    cb_reserve_back(cb_r, w);
    cb_reserve_back(cb_r_out, w);
    cb_reserve_back(cb_partial, 1);
    tile_regs_wait();
    pack_to(cb_partial);
    pack_tile(acc, cb_partial);
    pack_to(cb_r);
    for (uint32_t j = 0; j < w; ++j) {
        pack_tile(j, cb_r);
    }
    pack_to(cb_r_out);
    for (uint32_t j = 0; j < w; ++j) {
        pack_tile(j, cb_r_out);
    }
    tile_regs_release();
    cb_push_back(cb_partial, 1);
    cb_push_back(cb_r, w);
    cb_push_back(cb_r_out, w);
    cb_pop_front(cb_gate, 1);
    cb_pop_front(cb_x, w);
    cb_pop_front(cb_res, w);

    if (k == 0) {
        cb_wait_front(cb_gather, 1);
        tile_regs_acquire();
        unpack_from(cb_gather);
        copy_tile(cb_gather, 0, 0);
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(0);
        tile_regs_commit();
        cb_reserve_back(cb_root, 1);
        tile_regs_wait();
        pack_to(cb_root);
        pack_tile(0, cb_root);
        tile_regs_release();
        cb_push_back(cb_root, 1);
        cb_pop_front(cb_gather, 1);
    }

    // pass 2: xn = r x gamma x scale; r x gamma before the scales arrive
    cb_wait_front(cb_r, w);
    cb_wait_front(cb_gamma, w);
    tile_regs_acquire();
    unpack_from(cb_r);
    for (uint32_t j = 0; j < w; ++j) {
        copy_tile(cb_r, j, j);
    }
    // gamma_j in DEST 4 + j (the pass-1 scratch slots)
    unpack_from(cb_gamma);
    for (uint32_t j = 0; j < w; ++j) {
        copy_tile(cb_gamma, j, tmp_w + j);
    }
    mul_binary_tile_init();
    for (uint32_t j = 0; j < w; ++j) {
        mul_binary_tile(j, tmp_w + j, j);
    }
    // the scales: rsqrt(the groups' sums / n + eps), in column 0 of DEST 7 (the groups summed through DEST 4 and 5)
    cb_wait_front(cb_scale, groups);
    unpack_from(cb_scale);
    for (uint32_t g = 0; g < groups; ++g) {
        copy_tile(cb_scale, g, g == 0 ? scale : tmp_w + g - 1);
    }
    add_binary_tile_init();
    for (uint32_t g = 1; g < groups; ++g) {
        add_binary_tile(scale, tmp_w + g - 1, scale);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(scale, inv_width);
    add_unary_tile(scale, eps);
    rsqrt_tile_init();
    rsqrt_tile(scale);
    sfpu_mul_bcast_col_init();
    for (uint32_t j = 0; j < w; ++j) {
        sfpu_mul_bcast_col(j, scale);
    }
    tile_regs_commit();
    cb_reserve_back(cb_xn, w);
    tile_regs_wait();
    pack_to(cb_xn);
    for (uint32_t j = 0; j < w; ++j) {
        pack_tile(j, cb_xn);
    }
    tile_regs_release();
    cb_push_back(cb_xn, w);
    cb_pop_front(cb_scale, groups);
    cb_pop_front(cb_gamma, w);
    cb_pop_front(cb_r, w);
}
