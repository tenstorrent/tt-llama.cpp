// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the one-pass wide RMS norm (rms_norm_wide.cpp, rms_norm_wide_fused), one unit (a tile row's column chunk):
// s = x + r tile by tile, packed for the writer and kept (circular buffer 4, the chunk); the squares of s (FP32) and their
// row sums over the chunk (REDUCE_ROW, scaler 1.0) as one FLOAT32 partial tile for the writer to exchange; then the row's
// partials (circular buffer 3, all chunks, unpacked to DEST at FP32) summed on the SFPU, times 1 / n, plus eps, rsqrt;
// then each kept tile times that column and, where weighted, times the weight's first row, in the output's format. The
// operations of the statistics and apply programs, in one program.
// Named compile args: width_tiles, chunks, weighted, inv_n (FP32 bits), eps (FP32 bits). Runtime args: unit.

void kernel_main() {
    constexpr uint32_t width = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
    constexpr bool weighted = get_named_compile_time_arg_val("weighted") == 1;
    constexpr uint32_t inv_n = get_named_compile_time_arg_val("inv_n");
    constexpr uint32_t eps = get_named_compile_time_arg_val("eps");
    const uint32_t u = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_x = 0, cb_r = 1, cb_scaler = 2, cb_parts = 3, cb_kept = 4, cb_w = 5, cb_x2 = 6, cb_rinv = 7,
                       cb_normed = 8, cb_s = 16, cb_part = 17, cb_out = 18;
    constexpr uint32_t cb_product = weighted ? cb_normed : cb_out;
    const uint32_t c = u % chunks;
    const uint32_t n = (c + 1) * width / chunks - c * width / chunks;

    compute_kernel_hw_startup(cb_x, cb_r, cb_s);
    reconfig_data_format(cb_x, cb_r);
    pack_reconfig_data_format(cb_s);
    add_init(cb_x, cb_r);
    cb_reserve_back(cb_kept, n);
    for (uint32_t j = 0; j < n; ++j) {
        cb_wait_front(cb_x, 1);
        cb_wait_front(cb_r, 1);
        tile_regs_acquire();
        add_tiles(cb_x, cb_r, 0, 0, 0);
        tile_regs_commit();
        cb_pop_front(cb_x, 1);
        cb_pop_front(cb_r, 1);
        cb_reserve_back(cb_s, 1);
        tile_regs_wait();
        pack_tile(0, cb_s);
        pack_tile<true>(0, cb_kept, j);
        tile_regs_release();
        cb_push_back(cb_s, 1);
    }
    cb_push_back(cb_kept, n);

    cb_wait_front(cb_kept, n);
    reconfig_data_format(cb_kept, cb_kept);
    pack_reconfig_data_format(cb_x2);
    mul_init(cb_kept, cb_kept, false);
    cb_reserve_back(cb_x2, n);
    for (uint32_t j = 0; j < n; ++j) {
        tile_regs_acquire();
        mul_tiles(cb_kept, cb_kept, j, j, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_x2);
        tile_regs_release();
    }
    cb_push_back(cb_x2, n);

    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_x2, n);
    reconfig_data_format(cb_scaler, cb_x2);
    pack_reconfig_data_format(cb_part);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scaler, cb_part);
    tile_regs_acquire();
    for (uint32_t j = 0; j < n; ++j) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scaler, j, 0, 0);
    }
    tile_regs_commit();
    cb_reserve_back(cb_part, 1);
    tile_regs_wait();
    pack_tile(0, cb_part);
    tile_regs_release();
    cb_push_back(cb_part, 1);
    reduce_uninit();
    cb_pop_front(cb_x2, n);
    cb_pop_front(cb_scaler, 1);

    cb_wait_front(cb_parts, chunks);
    reconfig_data_format_srca(cb_parts);
    tile_regs_acquire();
    copy_init(cb_parts);
    copy_tile(cb_parts, 0, 0);
    for (uint32_t k = 1; k < chunks; ++k) {
        copy_init(cb_parts);
        copy_tile(cb_parts, k, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_n);
    add_unary_tile(0, eps);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(cb_parts, chunks);
    cb_reserve_back(cb_rinv, 1);
    pack_reconfig_data_format(cb_rinv);
    tile_regs_wait();
    pack_tile(0, cb_rinv);
    tile_regs_release();
    cb_push_back(cb_rinv, 1);
    cb_wait_front(cb_rinv, 1);

    reconfig_data_format(cb_kept, cb_rinv);
    pack_reconfig_data_format(cb_product);
    mul_bcast_cols_init(cb_kept, cb_rinv);
    for (uint32_t j = 0; j < n; ++j) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_kept, cb_rinv, j, 0, 0);
        tile_regs_commit();
        cb_reserve_back(cb_product, 1);
        tile_regs_wait();
        pack_tile(0, cb_product);
        tile_regs_release();
        cb_push_back(cb_product, 1);
    }
    cb_pop_front(cb_kept, n);
    cb_pop_front(cb_rinv, 1);
    if constexpr (weighted) {
        cb_wait_front(cb_w, n);
        reconfig_data_format(cb_normed, cb_w);
        pack_reconfig_data_format(cb_out);
        mul_bcast_rows_init(cb_normed, cb_w);
        for (uint32_t j = 0; j < n; ++j) {
            cb_wait_front(cb_normed, 1);
            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_normed, cb_w, 0, j, 0);
            tile_regs_commit();
            cb_pop_front(cb_normed, 1);
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_w, n);
    }
}
