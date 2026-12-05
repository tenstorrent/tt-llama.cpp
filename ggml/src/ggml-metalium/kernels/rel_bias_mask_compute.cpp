// SPDX-License-Identifier: MIT

#include <cstdint>

// Phase zones for the device profiler where REL_BIAS_ZONES is defined (kernel_profiler.hpp's DeviceZoneScopedN).
#if defined(REL_BIAS_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define RB_ZONE(name) DeviceZoneScopedN(name)
#else
#define RB_ZONE(name)
#endif

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

// Compute of the rel_bias_mask program (rel_bias_mask.cpp), on the FP32 destination, per block: (G - S) + M, the ggml
// order (the sinks' SUB, then the mask's ADD), in the decode form times decode_scale, packed once in the output's format.
// Folded (fold), G is r times the block's w^T tile (FPU). Named compile args: decode_form, decode_scale (FP32
// bits), fold. Runtime args: the block count.

void kernel_main() {
    RB_ZONE("RB-C-all");
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr bool decode_form = get_named_compile_time_arg_val("decode_form") == 1;
    constexpr uint32_t decode_scale = get_named_compile_time_arg_val("decode_scale");
    constexpr bool fold = get_named_compile_time_arg_val("fold") == 1;
    constexpr uint32_t cb_g = 0, cb_s = 1, cb_m = 2, cb_out = 16, cb_wg = 7, cb_r = 8;
    constexpr bool fast = get_named_compile_time_arg_val("fast") == 1;
    if constexpr (fast) {
        // fast: G = r w_block^T; - S down column 0 (column broadcast); + M's row 0 (row broadcast); x the row mask (rows past the
        // heads to 0, column broadcast); x decode_scale. The same order as below. SrcA follows every CB change explicitly.
        constexpr uint32_t cb_rm = 10;
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_r, cb_wg, cb_out);
        cb_wait_front(cb_r, 1);
        cb_wait_front(cb_s, 1);
        cb_wait_front(cb_rm, 1);
        for (uint32_t i = 0; i < count; ++i) {
            cb_wait_front(cb_wg, 1);
            cb_wait_front(cb_m, 1);
            tile_regs_acquire();
            if (i != 0) {
                reconfig_data_format_srca(cb_rm, cb_wg);
            }
            matmul_init(cb_r, cb_wg);
            matmul_tiles(cb_r, cb_wg, 0, 0, 0);
            reconfig_data_format_srca(cb_wg, cb_s);
            copy_init(cb_s);
            copy_tile(cb_s, 0, 1);
            sfpu_sub_bcast_col_init();
            sfpu_sub_bcast_col(0, 1);
            reconfig_data_format_srca(cb_s, cb_m);
            copy_init(cb_m);
            copy_tile(cb_m, 0, 1);
            sfpu_add_bcast_row_init();
            sfpu_add_bcast_row(0, 1);
            reconfig_data_format_srca(cb_m, cb_rm);
            copy_init(cb_rm);
            copy_tile(cb_rm, 0, 1);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, decode_scale);
            tile_regs_commit();
            cb_pop_front(cb_wg, 1);
            cb_pop_front(cb_m, 1);
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_r, 1);
        cb_pop_front(cb_s, 1);
        cb_pop_front(cb_rm, 1);
        return;
    }

    if constexpr (fold) {
        // matmul's operand order: in0 (r) on SrcB, in1 (the block's w^T) on SrcA
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_r, cb_wg, cb_out);
        cb_wait_front(cb_r, 1);
    } else {
        compute_kernel_hw_startup(cb_g, cb_s, cb_out);
    }
    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(fold ? cb_wg : cb_g, 1);
        cb_wait_front(cb_s, 1);
        cb_wait_front(cb_m, 1);
        tile_regs_acquire();
        if constexpr (fold) {
            // G = r w_block^T (the reader wrote w_block^T): rows = heads, columns = the block's picks. SrcA goes back to w's
            // format and, after the product, to the sinks' explicitly: copy_init alone leaves an FP32 unpack-to-dest copy
            // after a product landing wrong (mm_probe)
            if (i != 0) {
                reconfig_data_format_srca(cb_m, cb_wg);
            }
            matmul_init(cb_r, cb_wg);
            matmul_tiles(cb_r, cb_wg, 0, 0, 0);
            reconfig_data_format_srca(cb_wg, cb_s);
        } else {
            copy_init(cb_g);
            copy_tile(cb_g, 0, 0);
        }
        copy_init(cb_s);
        copy_tile(cb_s, 0, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        copy_init(cb_m);
        copy_tile(cb_m, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        if constexpr (decode_form) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, decode_scale);
        }
        tile_regs_commit();
        cb_pop_front(fold ? cb_wg : cb_g, 1);
        cb_pop_front(cb_s, 1);
        cb_pop_front(cb_m, 1);
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
    if constexpr (fold) {
        cb_pop_front(cb_r, 1);
    }
}
