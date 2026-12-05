// SPDX-License-Identifier: MIT

#include <cstdint>

// Phase zones for the device profiler where SSM_CONV_ZONES is defined (kernel_profiler.hpp's DeviceZoneScopedN).
#if defined(SSM_CONV_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define CV_ZONE(name) DeviceZoneScopedN(name)
#else
#define CV_ZONE(name)
#endif

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// The compute of the one-token conv step (ssm_conv_step.cpp): out = act(sum_k window_k * kernel_k [+ bias]) over the
// reader's tiles (the core's units in their rows), the products and sums in tap order in FLOAT32 on the SFPU (every CB
// it reads is UnpackToDestFp32, so the values reach DEST exact), the SiLU last, packed FLOAT32.
// Inkling 2's form (dyn, residual, scaled): then the dynamic taps' products in lag order (window tap taps - 1 - lag times
// the head's lag tap), the token itself, the scale, as inkling2.cpp convolve adds them.
// Named compile args: taps, bias, silu, dyn, residual, scaled, scale (FLOAT32 bits).

namespace {
constexpr uint32_t cb_window = 0, cb_kernel = 1, cb_bias = 2, cb_dyn = 3, cb_out = 16;

void copy_from(uint32_t cb, uint32_t tile, uint32_t dst) {
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
}  // namespace

void kernel_main() {
    CV_ZONE("CV-C-all");
    constexpr uint32_t taps = get_named_compile_time_arg_val("taps");
    constexpr bool has_bias = get_named_compile_time_arg_val("bias") == 1;
    constexpr bool silu = get_named_compile_time_arg_val("silu") == 1;
    constexpr bool dyn = get_named_compile_time_arg_val("dyn") == 1;
    constexpr bool residual = get_named_compile_time_arg_val("residual") == 1;
    constexpr bool scaled = get_named_compile_time_arg_val("scaled") == 1;
    constexpr uint32_t scale = get_named_compile_time_arg_val("scale");

    // each tap's product as soon as its window and kernel tiles are pushed (the reader and the writer push them tap by tap)
    compute_kernel_hw_startup(cb_window, cb_kernel, cb_out);
    cb_reserve_back(cb_out, 1);
    tile_regs_acquire();
    cb_wait_front(cb_window, 1);
    cb_wait_front(cb_kernel, 1);
    copy_from(cb_window, 0, 0);
    copy_from(cb_kernel, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    for (uint32_t k = 1; k < taps; ++k) {
        cb_wait_front(cb_window, k + 1);
        cb_wait_front(cb_kernel, k + 1);
        copy_from(cb_window, k, 1);
        copy_from(cb_kernel, k, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    if constexpr (has_bias) {
        cb_wait_front(cb_bias, 1);
        copy_from(cb_bias, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    if constexpr (dyn) {
        cb_wait_front(cb_dyn, taps);
        for (uint32_t lag = 0; lag < taps; ++lag) {
            const uint32_t k = taps - 1 - lag;
            copy_from(cb_window, k, 1);
            copy_from(cb_dyn, k, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
    }
    if constexpr (residual) {
        copy_from(cb_window, taps - 1, 1);
        add_binary_tile_init();
        add_binary_tile(1, 0, 0);
    }
    if constexpr (scaled) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale);
    }
    if constexpr (silu) {
        silu_tile_init();
        silu_tile(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_window, taps);
    cb_pop_front(cb_kernel, taps);
    if constexpr (has_bias) {
        cb_pop_front(cb_bias, 1);
    }
    if constexpr (dyn) {
        cb_pop_front(cb_dyn, taps);
    }
}
