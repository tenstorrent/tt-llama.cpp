// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"

// Compute of the gdn_state_tiles program (gdn_prefill_io.cpp): each FLOAT32 tile of circular buffer 0 unpacked to the
// FP32 destination (exact) and, under `transpose`, transposed there, then packed to circular buffer 16.
// Named compile args: transpose. Runtime args: tiles.

void kernel_main() {
    constexpr bool transpose = get_named_compile_time_arg_val("transpose") == 1;
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_in = 0, cb_out = 16;

    compute_kernel_hw_startup(cb_in, cb_out);
    if constexpr (transpose) {
        transpose_init(cb_in);
    } else {
        copy_init(cb_in);
    }
    for (uint32_t i = 0; i < tiles; ++i) {
        cb_wait_front(cb_in, 1);
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        if constexpr (transpose) {
            transpose_tile(cb_in, 0, 0);
        } else {
            copy_tile(cb_in, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_in, 1);
    }
}
