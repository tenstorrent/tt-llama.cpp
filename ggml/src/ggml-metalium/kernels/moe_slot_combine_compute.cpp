// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"

// The one-token weighted slot sum compute (moe_slot_combine.hpp): with a factor, the coefficient row first becomes
// w diag(s) (circular buffer 1 by circular buffer 2, packed FLOAT32 into circular buffer 3); then each rows tile of this
// core (circular buffer 0) is multiplied by the coefficient row: out row 0 = sum_q c[q] rows[q], an FP32 destination
// (HiFi4), packed once into circular buffer 16 in the output format.
// Named compile args: factor. Runtime args: 0 tile_begin, 1 tile_end.
void kernel_main() {
    constexpr bool FACTOR = get_named_compile_time_arg_val("factor") != 0;
    constexpr uint32_t cb_rows = 0;
    constexpr uint32_t cb_w = 1;
    constexpr uint32_t cb_s = 2;
    constexpr uint32_t cb_c = 3;
    constexpr uint32_t cb_out = 16;
    const uint32_t tile_begin = get_arg_val<uint32_t>(0);
    const uint32_t tile_end = get_arg_val<uint32_t>(1);
    if (tile_begin >= tile_end) {
        return;
    }
    uint32_t cb_a = cb_w;
    if constexpr (FACTOR) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_w, cb_s, cb_c);
        cb_wait_front(cb_w, 1);
        cb_wait_front(cb_s, 1);
        matmul_init(cb_w, cb_s);
        tile_regs_acquire();
        matmul_tiles(cb_w, cb_s, 0, 0, 0);
        tile_regs_commit();
        cb_reserve_back(cb_c, 1);
        tile_regs_wait();
        pack_tile(0, cb_c);
        tile_regs_release();
        cb_push_back(cb_c, 1);
        cb_pop_front(cb_w, 1);
        cb_pop_front(cb_s, 1);
        cb_a = cb_c;
        reconfig_data_format<SrcOrder::Reverse>(cb_a, cb_rows);
        pack_reconfig_data_format(cb_out);
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_w, cb_rows, cb_out);
    }
    cb_wait_front(cb_a, 1);
    matmul_init(cb_a, cb_rows);
    for (uint32_t j = tile_begin; j < tile_end; j++) {
        cb_wait_front(cb_rows, 1);
        tile_regs_acquire();
        matmul_tiles(cb_a, cb_rows, 0, 0, 0);
        tile_regs_commit();
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_rows, 1);
    }
    cb_pop_front(cb_a, 1);
}
