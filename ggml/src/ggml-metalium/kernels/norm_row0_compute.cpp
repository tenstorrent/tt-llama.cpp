// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/experimental/add_rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

// The norm_row0 compute (norm_row0.hpp), FP32 destination, SFPU only. The core's packed x tile squared and summed to (0, 0)
// (cb_part, sent to the other cores by the reader); then from the cores' sums down column 0 of cb_stage (element (0, 0)
// zero): their sum, rsqrt(sum / D + eps) (times the scale), x times that broadcast from element (0, 0), times the packed
// weight, packed once in x's format (cb_out). Named compile args: weighted, inv_width, eps, scale (FP32 bits).

namespace {

constexpr uint32_t cb_x = 0, cb_w = 1, cb_part = 2, cb_stage = 3, cb_out = 16;
uint32_t unpacked = cb_x, packed = cb_out;

void copy_from(uint32_t cb, uint32_t dst) {
    if (cb != unpacked) {
        reconfig_data_format_srca(unpacked, cb);
        unpacked = cb;
    }
    copy_init(cb);
    copy_tile(cb, 0, dst);
}

void pack_to(uint32_t cb) {
    if (cb != packed) {
        pack_reconfig_data_format(packed, cb);
        packed = cb;
    }
    pack_tile(0, cb);
}

}  // namespace

void kernel_main() {
    constexpr bool weighted = get_named_compile_time_arg_val("weighted") == 1;
    constexpr uint32_t inv_width = get_named_compile_time_arg_val("inv_width");
    constexpr uint32_t eps = get_named_compile_time_arg_val("eps");
    constexpr uint32_t scale = get_named_compile_time_arg_val("scale");

    compute_kernel_hw_startup(cb_x, cb_x, cb_out);
    cb_wait_front(cb_x, 1);
    tile_regs_acquire();
    copy_from(cb_x, 0);
    square_tile_init();
    square_tile(0);
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(0);
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
    tile_regs_commit();
    cb_reserve_back(cb_part, 1);
    tile_regs_wait();
    pack_to(cb_part);
    tile_regs_release();
    cb_push_back(cb_part, 1);

    cb_wait_front(cb_stage, 1);
    tile_regs_acquire();
    copy_from(cb_x, 0);
    copy_from(cb_stage, 1);
    copy_from(cb_stage, 2);
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(2);
    add_rsqrt_tile_init();
    add_rsqrt_tile<false, VectorMode::RC, 8, false, inv_width>(2, eps);
    if constexpr (scale != 0x3f800000u) {
        binop_with_scalar_tile_init();
        mul_unary_tile(2, scale);
    }
    sfpu_normalize_bcast_scalar_init();
    sfpu_normalize_bcast_scalar(0, 1, 2);
    if constexpr (weighted) {
        cb_wait_front(cb_w, 1);
        copy_from(cb_w, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    cb_reserve_back(cb_out, 1);
    tile_regs_wait();
    pack_to(cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_stage, 1);
    cb_pop_front(cb_x, 1);
    if constexpr (weighted) {
        cb_pop_front(cb_w, 1);
    }
}
