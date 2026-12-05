// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the hc_stream_post program (hc_stream_post.cpp): per unit and stream s, the residual tile to DEST 0, x times
// the column-broadcast weights tile s to DEST 1 (FPU, FP32 destination), DEST 1 added to DEST 0 (SFPU), one pack in the
// residual's format. The weights tiles of a tile row stay at the front of cb_w until the run leaves the row. Must match
// hc_stream_post_reader's step and tile order.
// Named compile args: hc, col_tiles, block, res_mixed (the residual's format differs from x's). Runtime args: first, last.

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t cols = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t block = get_named_compile_time_arg_val("block");
    constexpr bool res_mixed = get_named_compile_time_arg_val("res_mixed") == 1;
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t last = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_x = 0, cb_res = 1, cb_w = 2, cb_out = 16;
    constexpr uint32_t sum = 0, product = 1;

    compute_kernel_hw_startup(cb_x, cb_w, cb_out);
    uint32_t row = 0xffffffff;
    for (uint32_t i = first; i < last; i += block) {
        const uint32_t n = last - i < block ? last - i : block;
        cb_wait_front(cb_x, block);
        cb_wait_front(cb_res, block * hc);
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t a = (i + k) / cols;
            if (a != row) {
                if (row != 0xffffffff) {
                    cb_pop_front(cb_w, hc);
                }
                cb_wait_front(cb_w, hc);
                row = a;
            }
            for (uint32_t s = 0; s < hc; ++s) {
                tile_regs_acquire();
                if constexpr (res_mixed) {
                    reconfig_data_format_srca(cb_x, cb_res);
                }
                copy_init(cb_res);
                copy_tile(cb_res, k * hc + s, sum);
                if constexpr (res_mixed) {
                    reconfig_data_format_srca(cb_res, cb_x);
                }
                mul_bcast_cols_init(cb_x, cb_w);
                mul_tiles_bcast_cols(cb_x, cb_w, k, s, product);
                add_binary_tile_init();
                add_binary_tile(sum, product, sum);
                tile_regs_commit();
                cb_reserve_back(cb_out, 1);
                tile_regs_wait();
                pack_tile(sum, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 1);
            }
        }
        cb_pop_front(cb_x, block);
        cb_pop_front(cb_res, block * hc);
    }
    if (row != 0xffffffff) {
        cb_pop_front(cb_w, hc);
    }
}
