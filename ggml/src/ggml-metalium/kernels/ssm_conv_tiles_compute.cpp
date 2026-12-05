// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"

// Compute of the ssm_conv_tiles program (ssm_conv_tiles.cpp): per output tile, tap k's shifted tile times row k of the
// strip's tap rows tile (FPU row broadcast) into DST k, the taps summed into DST 0 in tap order on the SFPU (FP32
// destination), the SiLU there, packed in the output's format. Must match ssm_conv_tiles_reader's tile and strip order.
// Named compile args: taps (at most the 4 FP32 tiles of a DST half), row_tiles, silu. Runtime args: first, last.

void kernel_main() {
    constexpr uint32_t taps = get_named_compile_time_arg_val("taps");
    constexpr uint32_t rows = get_named_compile_time_arg_val("row_tiles");
    constexpr bool silu = get_named_compile_time_arg_val("silu") == 1;
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t last = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_shifted = 0, cb_weights = 1, cb_out = 16;

    compute_kernel_hw_startup(cb_shifted, cb_weights, cb_out);
    for (uint32_t i = first; i < last; ++i) {
        if (i == first || i % rows == 0) {
            if (i != first) {
                cb_pop_front(cb_weights, 1);
            }
            cb_wait_front(cb_weights, 1);
        }
        cb_wait_front(cb_shifted, taps);
        tile_regs_acquire();
        mul_bcast_rows_init(cb_shifted, cb_weights);
        for (uint32_t k = 0; k < taps; ++k) {
            mul_tiles_bcast_rows(cb_shifted, cb_weights, k, 0, k, k);
        }
        add_binary_tile_init();
        for (uint32_t k = 1; k < taps; ++k) {
            add_binary_tile(0, k, 0);
        }
        if constexpr (silu) {
            silu_tile_init();
            silu_tile(0);
        }
        tile_regs_commit();
        cb_pop_front(cb_shifted, taps);
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
    if (last > first) {
        cb_pop_front(cb_weights, 1);
    }
}
