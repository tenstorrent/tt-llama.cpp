// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

#if defined(TRISC_MATH)
#include "ckernel_sfpu_sigmoid.h"

namespace ckernel::sfpu {

// One SFPU pass over a row group: DEST 0 = sum over the hc streams of DEST hc + s x sigmoid(DEST s), the sigmoid the
// library's FP32 one (sigmoid_tile_init programs its constants).
template <uint32_t HC, int ITERATIONS = 8>
inline void calculate_gated_stream_sum() {
    constexpr uint32_t tile = 32;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat acc = 0.0f;
        for (uint32_t s = 0; s < HC; ++s) {
            const sfpi::vFloat g = sfpi::dst_reg[s * tile];
            const sfpi::vFloat x = sfpi::dst_reg[(HC + s) * tile];
            acc = acc + x * _sfpu_sigmoid_prgm_<true>(g, EXP_21F_C0, EXP_21F_C1, EXP_21F_C2, EXP_FP32_NEG_LN2_HI, EXP_FP32_P0,
                                                    EXP_FP32_P1);
        }
        sfpi::dst_reg[0] = acc;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu

template <uint32_t HC>
inline void gated_stream_sum_tile() {
    SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gated_stream_sum, (HC, 8), 0, VectorMode::RC);
}
#endif

// Compute of the hc_up_mix program (hc_up_mix.cpp), in the reader's order: for each lo tile row, each run tile in it. Per
// output tile, in the full-sync FP32 destination: the hc gate tiles of the tile's column into DEST 0..hc-1 (one matmul
// block, weight tiles transposed), the hc x tiles into DEST hc..2hc-1, then one SFPU pass for the sigmoid of the gates,
// their products with x and the sum into DEST 0, the scale, one pack.
// The matmul reads the weight through srcA and the copy x: srcA's format is switched between them (the formats differ for
// a block-float weight); srcB keeps lo's.
// Named compile args: hc, rows, k_tiles, scaled, scale_bits (the scale as FP32 bits). Runtime args: first, last.

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr bool scaled = get_named_compile_time_arg_val("scaled") == 1;
    constexpr uint32_t scale_bits = get_named_compile_time_arg_val("scale_bits");
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t last = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_lo = 0, cb_w = 1, cb_x = 2, cb_out = 16;
    constexpr uint32_t transpose = 1;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_lo, cb_w, cb_out);
    const bool any = last > first;
    const uint32_t col0 = any ? first / rows : 0, col1 = any ? (last - 1) / rows : 0;
    if (any) {
        cb_wait_front(cb_w, (col1 - col0 + 1) * k_tiles * hc);
    }
    for (uint32_t a = 0; a < rows; ++a) {
        cb_wait_front(cb_lo, k_tiles);
        for (uint32_t j = col0; any && j <= col1; ++j) {
            const uint32_t i = j * rows + a;
            if (i < first || i >= last) {
                continue;
            }
            const uint32_t w0 = (j - col0) * k_tiles * hc;
            cb_wait_front(cb_x, hc);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_x, cb_w);
            matmul_block_init(cb_lo, cb_w, transpose, hc, 1, k_tiles);
            for (uint32_t k = 0; k < k_tiles; ++k) {
                matmul_block(cb_lo, cb_w, k, w0 + k * hc, 0, transpose, hc, 1, k_tiles);
            }
            reconfig_data_format_srca(cb_w, cb_x);
            copy_init(cb_x);
            for (uint32_t s = 0; s < hc; ++s) {
                copy_tile(cb_x, s, hc + s);
            }
            sigmoid_tile_init();
            MATH((gated_stream_sum_tile<hc>()));
            if constexpr (scaled) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, scale_bits);
            }
            tile_regs_commit();
            cb_pop_front(cb_x, hc);
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_lo, k_tiles);
    }
    if (any) {
        cb_pop_front(cb_w, (col1 - col0 + 1) * k_tiles * hc);
    }
}
