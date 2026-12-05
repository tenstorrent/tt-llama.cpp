// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the depth_mix program (depth_mix.cpp) on the FP32 destination. X [k, W] states, Q [nq, W] queries, the core's
// w tile columns of each:
//   S_m = X Q^T, G_m = X X^T over the core's columns (w products each), sent to the root by the writer
// on the root: S = sum_m I S_m, G = sum_m I G_m (FPU products accumulating)
//   R = rsqrt((G o I) 1_k / W + eps)              R[i][j] = r_i
//   E = exp(scale S o R) o keep                   keep: rows < k, columns < nq
//   C^T = E / (1_k^T E) o R,  C = I (C^T)^T     (sent to every core by the root's reader)
// on every core: out_t = C X_t                    (one product per output tile of the core)
// Every product starts from the matmul operand order (SrcOrder::Reverse) with both formats set explicitly, and SrcA is set
// explicitly before every copy (copy_init does not restore it after a product).
// Named compile args: group. Runtime args: scale, eps, 1 / W (FP32 bits), w, m.

namespace {

constexpr uint32_t cb_x = 0, cb_q = 1, cb_eye = 2, cb_ones_rows = 3, cb_ones_cols = 4, cb_keep = 5, cb_eye_d = 6, cb_s = 7,
                   cb_e = 8, cb_e_d = 9, cb_ct = 10, cb_gd = 11, cb_c_send = 12, cb_r = 13, cb_partial = 14, cb_gather = 15,
                   cb_out = 16, cb_c = 17;
constexpr uint32_t tiny_f32 = 0x0da24260u;  // 1e-30: a column with no state (past nq) sums to it, not to 0

inline void product(uint32_t in0, uint32_t in1, uint32_t transpose) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    matmul_init(in0, in1, transpose);
}

inline void load(uint32_t cb, uint32_t dst, uint32_t tile = 0) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

inline void pack_to(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    cb_push_back(cb, 1);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    const uint32_t scale = get_arg_val<uint32_t>(0), eps = get_arg_val<uint32_t>(1), inv_w = get_arg_val<uint32_t>(2);
    const uint32_t w = get_arg_val<uint32_t>(3), m = get_arg_val<uint32_t>(4);
    DeviceZoneScopedN("DM-C-all");

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_q, cb_out);
    cb_wait_front(cb_x, w);
    cb_wait_front(cb_q, w);

    // the core's partial S in DEST 0, G in DEST 1
    {
    DeviceZoneScopedN("DM-C-partial");
    tile_regs_acquire();
    product(cb_x, cb_q, 1);
    for (uint32_t t = 0; t < w; ++t) {
        matmul_tiles(cb_x, cb_q, t, t, 0);
    }
    product(cb_x, cb_x, 1);
    for (uint32_t t = 0; t < w; ++t) {
        matmul_tiles(cb_x, cb_x, t, t, 1);
    }
    mm_uninit(cb_x, cb_x);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_partial);
    pack_to(1, cb_partial);
    tile_regs_release();
    }

    if (m == 0) {
        for (uint32_t cb : {cb_eye, cb_ones_rows, cb_ones_cols, cb_keep, cb_eye_d}) {
            cb_wait_front(cb, 1);
        }
        DeviceZoneScopedN("DM-C-root");
        // S in DEST 0, G o I in DEST 1
        {
            DeviceZoneScopedN("DM-C-root-wait");
            cb_wait_front(cb_gather, 2 * group);
        }
        tile_regs_acquire();
        {
            // the group's partials summed as I P_m products accumulating in DEST (FPU), not SFPU copies and adds
            DeviceZoneScopedN("DM-C-gather-sum");
            product(cb_eye, cb_gather, 0);
            for (uint32_t i = 0; i < group; ++i) {
                matmul_tiles(cb_eye, cb_gather, 0, 2 * i, 0);
            }
            for (uint32_t i = 0; i < group; ++i) {
                matmul_tiles(cb_eye, cb_gather, 0, 2 * i + 1, 1);
            }
            mm_uninit(cb_eye, cb_gather);
        }
        load(cb_eye_d, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_s);
        pack_to(1, cb_gd);
        tile_regs_release();
        cb_pop_front(cb_gather, 2 * group);

        // R in DEST 0, E in DEST 1
        cb_wait_front(cb_gd, 1);
        cb_wait_front(cb_s, 1);
        tile_regs_acquire();
        product(cb_gd, cb_ones_rows, 0);
        matmul_tiles(cb_gd, cb_ones_rows, 0, 0, 0);
        mm_uninit(cb_gd, cb_ones_rows);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_w);
        add_unary_tile(0, eps);
        rsqrt_tile_init();
        rsqrt_tile(0);
        load(cb_s, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(1, scale);
        exp_tile_init();
        exp_tile(1);
        load(cb_keep, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_r);
        pack_to(1, cb_e);
        pack_to(1, cb_e_d);
        tile_regs_release();

        // C^T in DEST 1
        cb_wait_front(cb_e, 1);
        cb_wait_front(cb_e_d, 1);
        cb_wait_front(cb_r, 1);
        tile_regs_acquire();
        product(cb_ones_cols, cb_e, 0);
        matmul_tiles(cb_ones_cols, cb_e, 0, 0, 0);
        mm_uninit(cb_ones_cols, cb_e);
        binop_with_scalar_tile_init();
        add_unary_tile(0, tiny_f32);
        recip_tile_init();
        recip_tile(0);
        load(cb_e_d, 1);
        load(cb_r, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 1);
        mul_binary_tile(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(1, cb_ct);
        tile_regs_release();

        // C = I (C^T)^T, to the reader, which sends it to every core
        cb_wait_front(cb_ct, 1);
        tile_regs_acquire();
        product(cb_eye, cb_ct, 1);
        matmul_tiles(cb_eye, cb_ct, 0, 0, 0);
        mm_uninit(cb_eye, cb_ct);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_c_send);
        tile_regs_release();
    }

    // out_t = C X_t
    {
        DeviceZoneScopedN("DM-C-wait-c");
        cb_wait_front(cb_c, 1);
    }
    {
    DeviceZoneScopedN("DM-C-out");
    product(cb_c, cb_x, 0);
    pack_reconfig_data_format(cb_out);
    for (uint32_t t = 0; t < w; ++t) {
        tile_regs_acquire();
        matmul_tiles(cb_c, cb_x, 0, t, 0);
        tile_regs_commit();
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
    mm_uninit(cb_c, cb_x);
    }
}
