// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the rms_norm_wide apply program (rms_norm_wide.cpp). Per unit: the row's partial tiles summed in the FP32
// destination (SFPU, unpacked to DEST at FP32), times 1 / n, plus eps, rsqrt: one FP32 tile whose first column holds each
// row's 1 / rms. Then each tile of the chunk: x times that column (FPU column broadcast), and where weighted that
// product (kept at FP32) times the weight's first row (FPU row broadcast), packed in the output's format.
// Named compile args: width_tiles, chunks, weighted, inv_n (FP32 bits), eps (FP32 bits). Runtime args: first, last.

void kernel_main() {
    constexpr uint32_t width = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
    constexpr bool weighted = get_named_compile_time_arg_val("weighted") == 1;
    constexpr uint32_t inv_n = get_named_compile_time_arg_val("inv_n");
    constexpr uint32_t eps = get_named_compile_time_arg_val("eps");
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t last = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_x = 0, cb_part = 1, cb_w = 2, cb_rinv = 3, cb_normed = 4, cb_out = 16;
    constexpr uint32_t cb_product = weighted ? cb_normed : cb_out;

    compute_kernel_hw_startup(cb_x, cb_rinv, cb_out);
    for (uint32_t u = first; u < last; ++u) {
        const uint32_t c = u % chunks;
        const uint32_t n = (c + 1) * width / chunks - c * width / chunks;

        cb_wait_front(cb_part, chunks);
        reconfig_data_format_srca(cb_part);
        tile_regs_acquire();
        copy_init(cb_part);
        copy_tile(cb_part, 0, 0);
        for (uint32_t k = 1; k < chunks; ++k) {
            copy_init(cb_part);
            copy_tile(cb_part, k, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_n);
        add_unary_tile(0, eps);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        cb_pop_front(cb_part, chunks);
        cb_reserve_back(cb_rinv, 1);
        pack_reconfig_data_format(cb_rinv);
        tile_regs_wait();
        pack_tile(0, cb_rinv);
        tile_regs_release();
        cb_push_back(cb_rinv, 1);
        cb_wait_front(cb_rinv, 1);

        for (uint32_t j = 0; j < n; ++j) {
            cb_wait_front(cb_x, 1);
            reconfig_data_format(cb_x, cb_rinv);
            mul_bcast_cols_init(cb_x, cb_rinv);
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_x, cb_rinv, 0, 0, 0);
            tile_regs_commit();
            cb_pop_front(cb_x, 1);
            cb_reserve_back(cb_product, 1);
            pack_reconfig_data_format(cb_product);
            tile_regs_wait();
            pack_tile(0, cb_product);
            tile_regs_release();
            cb_push_back(cb_product, 1);
            if constexpr (weighted) {
                cb_wait_front(cb_normed, 1);
                cb_wait_front(cb_w, 1);
                reconfig_data_format(cb_normed, cb_w);
                mul_bcast_rows_init(cb_normed, cb_w);
                tile_regs_acquire();
                mul_tiles_bcast_rows(cb_normed, cb_w, 0, 0, 0);
                tile_regs_commit();
                cb_pop_front(cb_normed, 1);
                cb_pop_front(cb_w, 1);
                cb_reserve_back(cb_out, 1);
                pack_reconfig_data_format(cb_out);
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 1);
            }
        }
        cb_pop_front(cb_rinv, 1);
    }
}
