// SPDX-License-Identifier: MIT

// Compute of the quantized-KV decode attention's softmax (ttggml::kvq_attend), for each problem (NP score tiles each)
// this core has tiles of in [t0, t1): M, every q row's maximum over the problem's scores, is the column maximum of the
// MT stats tiles of its per-core row maxima (c_0, one row a scores core); the core's score tiles of the problem (c_1)
// become exp(scale (s - M)) in BFLOAT16, transposed to [token][q row] for the values pass (c_16) and as they are for
// the sums (c_17), whose row sums go out as a column (c_18).
// Runtime args: 0 t0, 1 t1, 2 NP. Compile args: 0 MT, 1 scale (fp32 bits).

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"

void kernel_main() {
    const uint32_t t0 = get_arg_val<uint32_t>(0);
    const uint32_t t1 = get_arg_val<uint32_t>(1);
    const uint32_t np = get_arg_val<uint32_t>(2);
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t scale = get_compile_time_arg_val(1);

    constexpr uint32_t cb_maxima = tt::CBIndex::c_0;
    constexpr uint32_t cb_scores = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
    constexpr uint32_t cb_peak_row = tt::CBIndex::c_3;
    constexpr uint32_t cb_peak = tt::CBIndex::c_4;
    constexpr uint32_t cb_weights = tt::CBIndex::c_16;
    constexpr uint32_t cb_own = tt::CBIndex::c_17;
    constexpr uint32_t cb_sums = tt::CBIndex::c_18;
    constexpr uint32_t cb_tile = tt::CBIndex::c_20;
    if (t1 <= t0) {
        return;
    }
    compute_kernel_hw_startup(cb_maxima, cb_scaler, cb_peak_row);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t p = t0 / np; p * np < t1; p++) {
        const uint32_t tiles = ((p + 1) * np < t1 ? (p + 1) * np : t1) - (p * np > t0 ? p * np : t0);

        // M as a row (row 0), then as a column (column 0) for the broadcast subtract.
        reconfig_data_format(cb_maxima, cb_scaler);
        pack_reconfig_data_format(cb_peak_row);
        cb_wait_front(cb_maxima, MT);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_COL>(cb_maxima, cb_scaler, cb_peak_row);
        tile_regs_acquire();
        for (uint32_t i = 0; i < MT; i++) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_COL>(cb_maxima, cb_scaler, i, 0, 0);
        }
        tile_regs_commit();
        cb_reserve_back(cb_peak_row, 1);
        tile_regs_wait();
        pack_tile(0, cb_peak_row);
        tile_regs_release();
        cb_push_back(cb_peak_row, 1);
        reduce_uninit();
        cb_pop_front(cb_maxima, MT);

        reconfig_data_format_srca(cb_peak_row);
        transpose_init(cb_peak_row);
        cb_wait_front(cb_peak_row, 1);
        tile_regs_acquire();
        transpose_tile(cb_peak_row, 0, 0);
        tile_regs_commit();
        cb_reserve_back(cb_peak, 1);
        tile_regs_wait();
        pack_tile(0, cb_peak);
        tile_regs_release();
        cb_push_back(cb_peak, 1);
        cb_pop_front(cb_peak_row, 1);

        // exp(scale (s - M)): kept for this core's sums (c_17), and transposed ([token][q row], through c_20) for the
        // writer.
        pack_reconfig_data_format(cb_weights);
        cb_wait_front(cb_peak, 1);
        for (uint32_t t = 0; t < tiles; t++) {
            reconfig_data_format(cb_scores, cb_peak);
            sub_bcast_cols_init(cb_scores, cb_peak);
            cb_wait_front(cb_scores, 1);
            tile_regs_acquire();
            sub_tiles_bcast_cols(cb_scores, cb_peak, 0, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, scale);
            exp_tile_init();
            exp_tile(0);
            tile_regs_commit();
            cb_pop_front(cb_scores, 1);
            cb_reserve_back(cb_own, 1);
            cb_reserve_back(cb_tile, 1);
            tile_regs_wait();
            pack_tile(0, cb_own);
            pack_tile(0, cb_tile);
            tile_regs_release();
            cb_push_back(cb_own, 1);
            cb_push_back(cb_tile, 1);

            reconfig_data_format_srca(cb_tile);
            transpose_init(cb_tile);
            cb_wait_front(cb_tile, 1);
            tile_regs_acquire();
            transpose_tile(cb_tile, 0, 0);
            tile_regs_commit();
            cb_pop_front(cb_tile, 1);
            cb_reserve_back(cb_weights, 1);
            tile_regs_wait();
            pack_tile(0, cb_weights);
            tile_regs_release();
            cb_push_back(cb_weights, 1);
        }
        cb_pop_front(cb_peak, 1);

        // The row sums of the weights as packed, column 0 of c_18.
        reconfig_data_format(cb_scaler, cb_own);
        pack_reconfig_data_format(cb_sums);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_own, cb_scaler, cb_sums);
        cb_wait_front(cb_own, tiles);
        tile_regs_acquire();
        for (uint32_t t = 0; t < tiles; t++) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_own, cb_scaler, t, 0, 0);
        }
        tile_regs_commit();
        cb_reserve_back(cb_sums, 1);
        tile_regs_wait();
        pack_tile(0, cb_sums);
        tile_regs_release();
        cb_push_back(cb_sums, 1);
        reduce_uninit();
        cb_pop_front(cb_own, tiles);
    }
}
