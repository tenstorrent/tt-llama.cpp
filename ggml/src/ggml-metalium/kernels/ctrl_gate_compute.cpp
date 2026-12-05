// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

// Compute of the ctrl_gate program (ctrl_gate.cpp) on the FP32 destination. Every core over its w tile columns:
//   a a^T, b b^T                         (w products each; (0, 0) is the core's x.x)
//   a w_a(n)^T, b w_b(n)^T               (w products each per output tile n)
// packed in that order to cb_part (the writer stages row 0 of each at the root). The root, per output tile n: the gather
// tiles reduced over rows (row 0 = the group's sums), r = 1 / sqrt(x.x / W + eps) for a and b once (cb_r), out_n =
// r_a (a w_a(n)^T) + r_b (b w_b(n)^T) (r from column 0 of row 0, an SFPU column broadcast). Every product starts in matmul operand order
// (SrcOrder::Reverse) with both formats set; SrcA is set explicitly before every copy.
// Named compile args: n_tiles, parts, inv_width, eps_a, eps_b (FP32 bits). Runtime args: w, m.

namespace {

constexpr uint32_t cb_a = 0, cb_b = 1, cb_wa = 2, cb_wb = 3, cb_part = 4, cb_gather = 5, cb_r = 6, cb_out = 16;

inline void product(uint32_t in0, uint32_t in1) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    matmul_init(in0, in1, 1);
}

inline void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

inline void pack_to(uint32_t dst, uint32_t cb) {
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
}

inline void column_sums(uint32_t dst) {
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(dst);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t n_tiles = get_named_compile_time_arg_val("n_tiles");
    constexpr uint32_t parts = get_named_compile_time_arg_val("parts");
    constexpr uint32_t inv_width = get_named_compile_time_arg_val("inv_width");
    constexpr uint32_t eps_a = get_named_compile_time_arg_val("eps_a");
    constexpr uint32_t eps_b = get_named_compile_time_arg_val("eps_b");
    const uint32_t w = get_arg_val<uint32_t>(0), m = get_arg_val<uint32_t>(1);
    DeviceZoneScopedN("CG-C-all");

    {
        DeviceZoneScopedN("CG-C-startup");
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_a, cb_out);
    }
    {
        DeviceZoneScopedN("CG-C-wait-in");
        cb_wait_front(cb_a, w);
        cb_wait_front(cb_b, w);
        cb_wait_front(cb_wa, n_tiles * w);
        cb_wait_front(cb_wb, n_tiles * w);
        cb_reserve_back(cb_part, parts);
    }

    {
    DeviceZoneScopedN("CG-C-squares");
    tile_regs_acquire();
    product(cb_a, cb_a);
    for (uint32_t i = 0; i < w; ++i) {
        matmul_tiles(cb_a, cb_a, i, i, 0);
    }
    product(cb_b, cb_b);
    for (uint32_t i = 0; i < w; ++i) {
        matmul_tiles(cb_b, cb_b, i, i, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_part);
    pack_to(1, cb_part);
    tile_regs_release();
    }

    {
    DeviceZoneScopedN("CG-C-products");
    tile_regs_acquire();
    product(cb_a, cb_wa);
    for (uint32_t n = 0; n < n_tiles; ++n) {
        for (uint32_t i = 0; i < w; ++i) {
            matmul_tiles(cb_a, cb_wa, i, n * w + i, n);
        }
    }
    product(cb_b, cb_wb);
    for (uint32_t n = 0; n < n_tiles; ++n) {
        for (uint32_t i = 0; i < w; ++i) {
            matmul_tiles(cb_b, cb_wb, i, n * w + i, n_tiles + n);
        }
    }
    mm_uninit(cb_b, cb_wb);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < 2 * n_tiles; ++d) {
        pack_to(d, cb_part);
    }
    tile_regs_release();
    cb_push_back(cb_part, parts);
    }

    if (m != 0) {
        return;
    }
    {
        DeviceZoneScopedN("CG-C-root-wait");
        cb_wait_front(cb_gather, parts);
    }
    // both factors once: r_a in DEST 0, r_b in DEST 1, packed to cb_r
    tile_regs_acquire();
    {
        DeviceZoneScopedN("CG-C-factors");
        load(cb_gather, 0, 0);
        load(cb_gather, 1, 1);
        column_sums(0);
        column_sums(1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_width);
        add_unary_tile(0, eps_a);
        mul_unary_tile(1, inv_width);
        add_unary_tile(1, eps_b);
        sqrt_tile_init();
        sqrt_tile(0);
        sqrt_tile(1);
        recip_tile_init();
        recip_tile(0);
        recip_tile(1);
    }
    tile_regs_commit();
    cb_reserve_back(cb_r, 2);
    tile_regs_wait();
    pack_to(0, cb_r);
    pack_to(1, cb_r);
    tile_regs_release();
    cb_push_back(cb_r, 2);
    cb_wait_front(cb_r, 2);
    for (uint32_t n = 0; n < n_tiles; ++n) {
        tile_regs_acquire();
        {
            DeviceZoneScopedN("CG-C-out-tile");
            load(cb_r, 0, 0);
            load(cb_r, 1, 1);
            load(cb_gather, 2 + n, 2);
            load(cb_gather, 2 + n_tiles + n, 3);
            column_sums(2);
            column_sums(3);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(2, 0);
            sfpu_mul_bcast_col(3, 1);
            add_binary_tile_init();
            add_binary_tile(2, 3, 2);
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_to(2, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
    cb_pop_front(cb_r, 2);
    cb_pop_front(cb_gather, parts);
}
