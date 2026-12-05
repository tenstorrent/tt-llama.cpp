// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the mm_probe program (mm_probe.cpp): DEST 0 += x_k w_k^T over the K tiles (matmul_tiles(cb 0, cb 1)), the
// init sequence by variant (mm_probe.hpp), packed as FLOAT32. Named compile args: k_tiles, variant.

void kernel_main() {
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t variant = get_named_compile_time_arg_val("variant");
    constexpr uint32_t cb_x = 0, cb_w = 1, cb_z = 2, cb_out = 16;
    if constexpr ((variant & 2u) != 0) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    } else {
        compute_kernel_hw_startup(cb_x, cb_w, cb_out);
    }
    cb_wait_front(cb_x, k_tiles);
    cb_wait_front(cb_w, k_tiles);
    cb_wait_front(cb_z, 1);
    constexpr uint32_t cb_zb = 3;   // zeros as BFLOAT16, no unpack to dest
    cb_wait_front(cb_zb, 1);
    tile_regs_acquire();
    if constexpr ((variant & 64u) != 0) {
        // the copy first, then the product
        copy_init(cb_z);
        copy_tile(cb_z, 0, 1);
    }
    matmul_init(cb_x, cb_w, (variant & 1u) != 0 ? 1 : 0);
    for (uint32_t k = 0; k < k_tiles; ++k) {
        matmul_tiles(cb_x, cb_w, k, k, 0);
    }
    if constexpr ((variant & 4u) != 0) {
        if constexpr ((variant & 16u) != 0) {
            copy_init(cb_zb);   // BFLOAT16 through SrcA
            copy_tile(cb_zb, 0, 1);
        } else if constexpr ((variant & 64u) == 0) {
            if constexpr ((variant & 32u) != 0) {
                reconfig_data_format_srca(cb_w, cb_z);
            }
            copy_init(cb_z);
            copy_tile(cb_z, 0, 1);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    cb_reserve_back(cb_out, 1);
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_x, k_tiles);
    cb_pop_front(cb_w, k_tiles);
    cb_pop_front(cb_z, 1);
    cb_pop_front(cb_zb, 1);
}
