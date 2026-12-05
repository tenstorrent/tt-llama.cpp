// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/mask.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

// Compute of the norm_concat program (norm_concat.cpp), on the FP32 destination. Per row (a, then b): the squares of the
// core's chunk tiles (BFLOAT16: the odd rows masked to 0 first) summed in DEST 0 and reduced over columns then rows to (0, 0):
// the core's partial, packed to cb_partial (the writer stages it at the root). The root (m 0): per row, the group's partials
// down column 0 of a cb_sum tile reduced over columns to (0, 0), x 1 / W, + eps, sqrt, reciprocal: the factor, packed to
// cb_factor (the reader sends it to every core). Every core: per row, each chunk tile times the factor down column 0 of
// cb_column (SFPU column broadcast), packed in the output's format. Named compile args: dense, masked, inv_width, eps_a,
// eps_b (FP32 bits), rows (1 or 2), weighted (one row times w's chunks). Runtime args: m.

namespace {

constexpr uint32_t cb_w = 7;
constexpr uint32_t cb_a = 0, cb_b = 5, cb_mask = 6, cb_factor = 2, cb_column = 3, cb_sum = 8, cb_partial = 11, cb_out = 16;
uint32_t unpacked = cb_a, packed = cb_out;

void copy_from(uint32_t cb, uint32_t tile, uint32_t dst) {
    if (cb != unpacked) {
        reconfig_data_format_srca(unpacked, cb);
        unpacked = cb;
    }
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

void pack_to(uint32_t cb, uint32_t dst = 0) {
    if (cb != packed) {
        pack_reconfig_data_format(packed, cb);
        packed = cb;
    }
    pack_tile(dst, cb);
}

// DEST dst = the squares of chunk tile k (dst + 1 holds the mask)
template <bool masked>
void load_square(uint32_t cb, uint32_t k, uint32_t dst) {
    copy_from(cb, k, dst);
    if constexpr (masked) {
        copy_from(cb_mask, 0, dst + 1);
        mask_tile_init();
        mask_tile(dst, dst + 1);
    }
    square_tile_init();
    square_tile(dst);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t dense = get_named_compile_time_arg_val("dense");
    constexpr bool masked = get_named_compile_time_arg_val("masked") == 1;
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr bool weighted = get_named_compile_time_arg_val("weighted") == 1;
    constexpr uint32_t inv_width = get_named_compile_time_arg_val("inv_width");
    constexpr uint32_t eps_bits[2] = {get_named_compile_time_arg_val("eps_a"), get_named_compile_time_arg_val("eps_b")};

    compute_kernel_hw_startup(cb_a, cb_a, cb_out);
    if constexpr (masked) {
        cb_wait_front(cb_mask, 1);
    }
    if constexpr (weighted) {
        cb_wait_front(cb_w, dense);
    }
    const uint32_t m = get_arg_val<uint32_t>(0);
    // the core's partial sums of squares
    cb_reserve_back(cb_partial, rows);
    for (uint32_t s = 0; s < rows; ++s) {
        const uint32_t cb = s == 0 ? cb_a : cb_b;
        cb_wait_front(cb, dense);
        tile_regs_acquire();
        load_square<masked>(cb, 0, 0);
        for (uint32_t k = 1; k < dense; ++k) {
            load_square<masked>(cb, k, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(0);
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(cb_partial);
        tile_regs_release();
    }
    cb_push_back(cb_partial, rows);

    if (m == 0) {
        // the factors from the group's partials
        cb_wait_front(cb_sum, rows);
        cb_reserve_back(cb_factor, rows);
        for (uint32_t s = 0; s < rows; ++s) {
            tile_regs_acquire();
            copy_from(cb_sum, s, 0);
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, inv_width);
            add_unary_tile(0, eps_bits[s]);
            sqrt_tile_init();
            sqrt_tile(0);
            recip_tile_init();
            recip_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(cb_factor);
            tile_regs_release();
        }
        cb_push_back(cb_factor, rows);
        cb_pop_front(cb_sum, rows);
    }

    cb_wait_front(cb_column, rows);
    for (uint32_t s = 0; s < rows; ++s) {
        const uint32_t cb = s == 0 ? cb_a : cb_b;
        for (uint32_t k = 0; k < dense; ++k) {
            tile_regs_acquire();
            copy_from(cb, k, 0);
            copy_from(cb_column, s, 1);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);
            if constexpr (weighted) {
                copy_from(cb_w, k, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_to(cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb, dense);
    }
    cb_pop_front(cb_column, rows);
    if constexpr (masked) {
        cb_pop_front(cb_mask, 1);
    }
    if constexpr (weighted) {
        cb_pop_front(cb_w, dense);
    }
}
