// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

// The weighted rows sum compute (moe_rows_wsum.hpp): per unit of this core, the k slots' row-major blocks (circular
// buffer 0, block_tiles pages each) tilized into circular buffer 1 (k x block_tiles tiles, slot major); then per output
// tile j the k products diag_q x rows_q[j] (circular buffer 2, the token tile row's k diagonal coefficient tiles)
// accumulated in the FP32 destination, plus the term tile (circular buffer 4, unpacked to the destination) on the SFPU,
// packed to circular buffer 16 in the output format. The diagonal tiles are held while the token tile row lasts.
// Named compile args: k, block_tiles, width_tiles, term. Runtime args: 0 unit_begin, 1 unit_end.
void kernel_main() {
    constexpr uint32_t K = get_named_compile_time_arg_val("k");
    constexpr uint32_t BLOCK_TILES = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t WIDTH_TILES = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t TERM = get_named_compile_time_arg_val("term");
    constexpr uint32_t BLOCKS_A_ROW = WIDTH_TILES / BLOCK_TILES;
    constexpr uint32_t cb_rows = 0;
    constexpr uint32_t cb_tiled = 1;
    constexpr uint32_t cb_diag = 2;
    constexpr uint32_t cb_term = 4;
    constexpr uint32_t cb_out = 16;
    const uint32_t unit_begin = get_arg_val<uint32_t>(0);
    const uint32_t unit_end = get_arg_val<uint32_t>(1);
    if (unit_begin >= unit_end) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_diag, cb_tiled, cb_out);
    uint32_t current = 0xFFFFFFFFu;
    for (uint32_t unit = unit_begin; unit < unit_end; unit++) {
        const uint32_t b = unit / BLOCKS_A_ROW;
        if (b != current) {
            if (current != 0xFFFFFFFFu) {
                cb_pop_front(cb_diag, K);
            }
            cb_wait_front(cb_diag, K);
            current = b;
        }
        compute_kernel_lib::tilize<BLOCK_TILES, cb_rows, cb_tiled>(K);
        cb_wait_front(cb_tiled, K * BLOCK_TILES);
        reconfig_data_format<SrcOrder::Reverse>(cb_diag, cb_tiled);
        pack_reconfig_data_format(cb_out);
        for (uint32_t j = 0; j < BLOCK_TILES; j++) {
            matmul_init(cb_diag, cb_tiled);
            tile_regs_acquire();
            for (uint32_t q = 0; q < K; q++) {
                matmul_tiles(cb_diag, cb_tiled, q, q * BLOCK_TILES + j, 0);
            }
            if constexpr (TERM) {
                reconfig_data_format_srca(cb_term);
                copy_init(cb_term);
                cb_wait_front(cb_term, 1);
                copy_tile(cb_term, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                cb_pop_front(cb_term, 1);
                reconfig_data_format_srca(cb_tiled);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_tiled, K * BLOCK_TILES);
    }
    cb_pop_front(cb_diag, K);
}
