// SPDX-License-Identifier: MIT

#include <cstdint>
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_binary.h"

using namespace ckernel;

// The compute of a row reduction chain (eltwise_chain.cpp): per unit, each of x's width tiles through ROW_REDUCE_PRE
// (x in CB 0, result register pre_register) packed FLOAT32 to CB 3, or x itself where there is no prologue; their row
// sums (REDUCE_ROW, scaler 1.0, FP32 destination) packed to CB 2; ROW_REDUCE_POST on them (CB 2), register
// post_register packed to CB 16. The generated steps load "input 0" from the CB the define names.
// Named compile args: pre_register, post_register. Runtime args: count, width tiles.

namespace {
constexpr uint32_t cb_x = 0, cb_scaler = 1, cb_sum = 2, cb_pre = 3, cb_out = 16;

inline float bits_f(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } v{u};
    return v.f;
}

template <BroadcastType B>
void load(uint32_t cb, uint32_t reg) {
    unary_bcast_init<B>(cb);
    unary_bcast<B>(cb, 0, reg);
    unary_bcast_uninit<B>(cb);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t pre_register = get_named_compile_time_arg_val("pre_register");
    constexpr uint32_t post_register = get_named_compile_time_arg_val("post_register");
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t wt = get_arg_val<uint32_t>(1);
#if defined(ROW_REDUCE_PRE) || defined(ROW_REDUCE_SQUARE)
    constexpr uint32_t cb_red = cb_pre;
#else
    constexpr uint32_t cb_red = cb_x;
#endif

    compute_kernel_hw_startup(cb_x, cb_scaler, cb_out);
    cb_wait_front(cb_scaler, 1);
    for (uint32_t u = 0; u < count; ++u) {
#ifdef ROW_REDUCE_SQUARE
        // the squares on the FPU from x's CB, as the backend's wide RMS norm statistics take them (rms_norm_wide_stats_compute)
        cb_wait_front(cb_x, wt);
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_pre);
        mul_init(cb_x, cb_x, false);
        cb_reserve_back(cb_pre, wt);
        for (uint32_t j = 0; j < wt; ++j) {
            tile_regs_acquire();
            mul_tiles(cb_x, cb_x, j, j, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_pre);
            tile_regs_release();
        }
        cb_push_back(cb_pre, wt);
        cb_pop_front(cb_x, wt);
#endif
#ifdef ROW_REDUCE_PRE
        for (uint32_t j = 0; j < wt; ++j) {
            cb_wait_front(cb_x, 1);
            tile_regs_acquire();
            ROW_REDUCE_PRE
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_pre, 1);
            pack_reconfig_data_format(cb_pre);
            pack_tile(pre_register, cb_pre);
            cb_push_back(cb_pre, 1);
            tile_regs_release();
            cb_pop_front(cb_x, 1);
        }
#endif
        cb_wait_front(cb_red, wt);
        reconfig_data_format(cb_scaler, cb_red);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_red, cb_scaler, cb_out);
        tile_regs_acquire();
        // the sums into DEST register 3, where the epilogue reads them (copy_dest_values), never packed and read back
        for (uint32_t j = 0; j < wt; ++j) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_red, cb_scaler, j, 0, 3);
        }
        reduce_uninit();
        cb_pop_front(cb_red, wt);
        ROW_REDUCE_POST
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_reconfig_data_format(cb_out);
        pack_tile(post_register, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
    }
}
