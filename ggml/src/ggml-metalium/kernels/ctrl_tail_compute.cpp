// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the ctrl_tail program (ctrl_tail.cpp), on the FP32 destination, per output tile: f = gate w_forget^T into DEST 0
// and g = gate w_gain^T into DEST 1 (K tiles each, the weight tile transposed), tanh of both, cur in DEST 2 and msg in
// DEST 3, then out = cur - tanh(f) cur + tanh(g) msg, packed once. Named compile args: k_tiles. Runtime args: count.

void kernel_main() {
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_gate = 0, cb_wf = 1, cb_wg = 2, cb_cur = 3, cb_msg = 4, cb_out = 16;
    DeviceZoneScopedN("CT-C-all");

    // matmul's operand order: in0 (the gate) on SrcB, in1 (the weight) on SrcA
    {
        DeviceZoneScopedN("CT-C-startup");
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_gate, cb_wf, cb_out);
    }
    {
        DeviceZoneScopedN("CT-C-wait-gate");
        cb_wait_front(cb_gate, k_tiles);
    }
    for (uint32_t i = 0; i < count; ++i) {
        {
            DeviceZoneScopedN("CT-C-wait-tile");
            cb_wait_front(cb_wf, k_tiles);
            cb_wait_front(cb_wg, k_tiles);
            cb_wait_front(cb_cur, 1);
            cb_wait_front(cb_msg, 1);
        }
        DeviceZoneScopedN("CT-C-tile");
        tile_regs_acquire();
        // SrcA back to the weights' format explicitly (copy_init alone does not restore it after a product: mm_probe)
        if (i != 0) {
            reconfig_data_format_srca(cb_msg, cb_wf);
        }
        matmul_init(cb_gate, cb_wf, 1);
        for (uint32_t k = 0; k < k_tiles; ++k) {
            matmul_tiles(cb_gate, cb_wf, k, k, 0);
        }
        matmul_init(cb_gate, cb_wg, 1);
        for (uint32_t k = 0; k < k_tiles; ++k) {
            matmul_tiles(cb_gate, cb_wg, k, k, 1);
        }
        mm_uninit(cb_gate, cb_wg);
        tanh_tile_init();
        tanh_tile(0);
        tanh_tile(1);
        reconfig_data_format_srca(cb_wg, cb_cur);
        copy_init(cb_cur);
        copy_tile(cb_cur, 0, 2);
        copy_init(cb_msg);
        copy_tile(cb_msg, 0, 3);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);   // tanh(f) cur
        mul_binary_tile(1, 3, 1);   // tanh(g) msg
        sub_binary_tile_init();
        sub_binary_tile(2, 0, 2);   // cur - tanh(f) cur
        add_binary_tile_init();
        add_binary_tile(2, 1, 2);
        tile_regs_commit();
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(2, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_wf, k_tiles);
        cb_pop_front(cb_wg, k_tiles);
        cb_pop_front(cb_cur, 1);
        cb_pop_front(cb_msg, 1);
    }
    cb_pop_front(cb_gate, k_tiles);
}
