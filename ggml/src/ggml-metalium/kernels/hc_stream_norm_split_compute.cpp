// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

// Compute of the hc_stream_norm_split program (hc_stream_norm_split.cpp), on the FP32 destination in full-sync mode
// (8 tiles). Pass 1, one tile row at a time as the reader pushes it: the core's w x tiles squared and summed into DEST 0
// (batches of up to 7), the row sums to column 0, packed to cb_partial. The stream's root core (k 0) then sums the group's
// partial tiles from its gather slots (row a of slot m: core m's row sums of tile row a), times 1 / width, plus eps,
// rsqrt, packed to cb_root (row a: the scales of tile row a). Pass 2, per tile row a, a tile at a time: x times gamma's
// row 0 (FPU row broadcast for BFLOAT16 x and gamma, exact at HiFi4; else SFPU), times scale tile a's column 0 (SFPU column
// broadcast), packed in the output's format. Must match the reader's push order. Batches of row-broadcast multiplies into
// further DEST tiles gave wrong tiles, so pass 2 keeps one tile a destination acquire.
// Named compile args: rows, group, inv_width and eps (FP32 bits), fpu_gamma. Runtime args: w, k.

namespace {

constexpr uint32_t cb_x = 0, cb_gamma = 1, cb_partial = 2, cb_scale = 3, cb_gather = 4, cb_root = 5, cb_out = 16;
constexpr uint32_t square_batch = 6, apply_batch = 1, scale_dst = 6;
uint32_t unpacked = cb_x, packed = cb_out;

void unpack_from(uint32_t cb) {
    if (cb != unpacked) {
        reconfig_data_format_srca(unpacked, cb);
        unpacked = cb;
    }
    copy_init(cb);
}

void pack_to(uint32_t cb) {
    if (cb != packed) {
        pack_reconfig_data_format(packed, cb);
        packed = cb;
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t inv_width = get_named_compile_time_arg_val("inv_width");
    constexpr uint32_t eps = get_named_compile_time_arg_val("eps");
    constexpr bool fpu_gamma = get_named_compile_time_arg_val("fpu_gamma") == 1;
    const uint32_t w = get_arg_val<uint32_t>(0);
    const uint32_t k = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_x, cb_gamma, cb_out);
    for (uint32_t a = 0; a < rows; ++a) {
        cb_wait_front(cb_x, (a + 1) * w);
        tile_regs_acquire();
        // DEST 0 holds the running sum; a batch after the first lands in DEST 1 onwards
        for (uint32_t j0 = 0; j0 < w;) {
            const uint32_t base = j0 == 0 ? 0 : 1;
            const uint32_t n = w - j0 < square_batch ? w - j0 : square_batch;
            unpack_from(cb_x);
            for (uint32_t i = 0; i < n; ++i) {
                copy_tile(cb_x, a * w + j0 + i, base + i);
            }
            square_tile_init();
            for (uint32_t i = 0; i < n; ++i) {
                square_tile(base + i);
            }
            add_binary_tile_init();
            for (uint32_t i = j0 == 0 ? 1 : 0; i < n; ++i) {
                add_binary_tile(0, base + i, 0);
            }
            j0 += n;
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
        tile_regs_commit();
        cb_reserve_back(cb_partial, 1);
        tile_regs_wait();
        pack_to(cb_partial);
        pack_tile(0, cb_partial);
        tile_regs_release();
        cb_push_back(cb_partial, 1);
    }

    if (k == 0) {
        cb_wait_front(cb_gather, group);
        tile_regs_acquire();
        for (uint32_t m0 = 0; m0 < group;) {
            const uint32_t base = m0 == 0 ? 0 : 1;
            const uint32_t n = group - m0 < square_batch ? group - m0 : square_batch;
            unpack_from(cb_gather);
            for (uint32_t i = 0; i < n; ++i) {
                copy_tile(cb_gather, m0 + i, base + i);
            }
            add_binary_tile_init();
            for (uint32_t i = m0 == 0 ? 1 : 0; i < n; ++i) {
                add_binary_tile(0, base + i, 0);
            }
            m0 += n;
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_width);
        add_unary_tile(0, eps);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        cb_reserve_back(cb_root, 1);
        tile_regs_wait();
        pack_to(cb_root);
        pack_tile(0, cb_root);
        tile_regs_release();
        cb_push_back(cb_root, 1);
        cb_pop_front(cb_gather, group);
    }

    cb_wait_front(cb_gamma, w);
    cb_wait_front(cb_scale, rows);
    for (uint32_t a = 0; a < rows; ++a) {
        if constexpr (fpu_gamma) {
            for (uint32_t j0 = 0; j0 < w; j0 += apply_batch) {
                const uint32_t n = w - j0 < apply_batch ? w - j0 : apply_batch;
                tile_regs_acquire();
                if (unpacked != cb_x) {
                    reconfig_data_format_srca(unpacked, cb_x);
                    unpacked = cb_x;
                }
                mul_bcast_rows_init(cb_x, cb_gamma);
                for (uint32_t i = 0; i < n; ++i) {
                    mul_tiles_bcast_rows(cb_x, cb_gamma, a * w + j0 + i, j0 + i, i);
                }
                unpack_from(cb_scale);
                copy_tile(cb_scale, a, scale_dst);
                sfpu_mul_bcast_col_init();
                for (uint32_t i = 0; i < n; ++i) {
                    sfpu_mul_bcast_col(i, scale_dst);
                }
                tile_regs_commit();
                cb_reserve_back(cb_out, n);
                tile_regs_wait();
                pack_to(cb_out);
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile(i, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, n);
            }
        } else {
            // one tile at a time, x in DEST 0 and its operand in DEST 1 (the SFPU binary broadcasts' adjacent pair)
            for (uint32_t j = 0; j < w; ++j) {
                tile_regs_acquire();
                unpack_from(cb_x);
                copy_tile(cb_x, a * w + j, 0);
                unpack_from(cb_gamma);
                copy_tile(cb_gamma, j, 1);
                sfpu_mul_bcast_row_init();
                sfpu_mul_bcast_row(0, 1);
                unpack_from(cb_scale);
                copy_tile(cb_scale, a, 1);
                sfpu_mul_bcast_col_init();
                sfpu_mul_bcast_col(0, 1);
                tile_regs_commit();
                cb_reserve_back(cb_out, 1);
                tile_regs_wait();
                pack_to(cb_out);
                pack_tile(0, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 1);
            }
        }
    }
    cb_pop_front(cb_scale, rows);
    cb_pop_front(cb_gamma, w);
    cb_pop_front(cb_x, rows * w);
}
