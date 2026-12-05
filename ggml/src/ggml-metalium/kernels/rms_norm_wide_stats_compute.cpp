// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/reg_api.h"

// Compute of the rms_norm_wide statistics program (rms_norm_wide.cpp). Per unit (a tile row's column chunk, the reader's
// order): with a residual, s = x + r tile by tile, packed for the writer and kept for the squares; then the squares of
// the chunk (FP32), and their row sums over the chunk (REDUCE_ROW, scaler 1.0, FP32 destination) packed as one FP32
// partial tile, the sums in its first column. The squares and the reduce run as ttnn's interleaved norm runs them.
// Named compile args: width_tiles, chunks, residual. Runtime args: first, last.

void kernel_main() {
    constexpr uint32_t width = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
    constexpr bool residual = get_named_compile_time_arg_val("residual") == 1;
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t last = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_x = 0, cb_r = 1, cb_scaler = 2, cb_kept = 3, cb_x2 = 4, cb_s = 16, cb_part = 17;
    constexpr uint32_t cb_src = residual ? cb_kept : cb_x;

    compute_kernel_hw_startup(cb_x, residual ? cb_r : cb_x, residual ? cb_s : cb_x2);
    cb_wait_front(cb_scaler, 1);
    for (uint32_t u = first; u < last; ++u) {
        const uint32_t c = u % chunks;
        const uint32_t n = (c + 1) * width / chunks - c * width / chunks;
        if constexpr (residual) {
            reconfig_data_format(cb_x, cb_r);
            pack_reconfig_data_format(cb_s);
            add_init(cb_x, cb_r);
            for (uint32_t j = 0; j < n; ++j) {
                cb_wait_front(cb_x, 1);
                cb_wait_front(cb_r, 1);
                tile_regs_acquire();
                add_tiles(cb_x, cb_r, 0, 0, 0);
                tile_regs_commit();
                cb_pop_front(cb_x, 1);
                cb_pop_front(cb_r, 1);
                cb_reserve_back(cb_s, 1);
                cb_reserve_back(cb_kept, 1);
                tile_regs_wait();
                pack_tile(0, cb_s);
                pack_tile(0, cb_kept);
                tile_regs_release();
                cb_push_back(cb_s, 1);
                cb_push_back(cb_kept, 1);
            }
        }
        cb_wait_front(cb_src, n);
        reconfig_data_format(cb_src, cb_src);
        pack_reconfig_data_format(cb_x2);
        mul_init(cb_src, cb_src, false);
        cb_reserve_back(cb_x2, n);
        for (uint32_t j = 0; j < n; ++j) {
            tile_regs_acquire();
            mul_tiles(cb_src, cb_src, j, j, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_x2);
            tile_regs_release();
        }
        cb_push_back(cb_x2, n);
        cb_pop_front(cb_src, n);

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
    }
    cb_pop_front(cb_scaler, 1);
}
