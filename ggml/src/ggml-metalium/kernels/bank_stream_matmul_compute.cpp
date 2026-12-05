// SPDX-License-Identifier: MIT

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Per group of `rows` activation tile rows (circular buffer 0, rows x K tiles, held for the group), the worker's columns
// `chunk` at a time: every K block of a chunk accumulates into the same rows x chunk destination tiles, held from the chunk's
// first K block to its last, then the chunk is packed row-major to circular buffer 16 in the output format.
//
// Compile args: 0 k_tiles, 1 k_block, 2 chunk, 3 rows (rows x chunk at most the destination's tiles), 4 whether the weight
// tiles are transposed.
// Runtime args: 0 cols, 1 groups.
void kernel_main() {
    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t k_block = get_compile_time_arg_val(1);
    constexpr uint32_t chunk = get_compile_time_arg_val(2);
    constexpr uint32_t rows = get_compile_time_arg_val(3);
    constexpr uint32_t transpose = get_compile_time_arg_val(4);
    const uint32_t cols = get_arg_val<uint32_t>(0);
    const uint32_t groups = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_act = 0;
    constexpr uint32_t cb_weight = 1;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t k_blocks = k_tiles / k_block;
    const uint32_t chunks = (cols + chunk - 1) / chunk;
    if (chunks == 0) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_weight, cb_out);
    for (uint32_t g = 0; g < groups; ++g) {
        cb_wait_front(cb_act, rows * k_tiles);
        matmul_block_init(cb_act, cb_weight, transpose, chunk, rows, k_tiles);
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t width = cols - c * chunk < chunk ? cols - c * chunk : chunk;
            if (width != chunk) {
                matmul_block_init(cb_act, cb_weight, transpose, width, rows, k_tiles);
            }
            tile_regs_acquire();
            for (uint32_t kb = 0; kb < k_blocks; ++kb) {
                cb_wait_front(cb_weight, k_block * chunk);
                for (uint32_t i = 0; i < k_block; ++i) {
                    matmul_block(cb_act, cb_weight, kb * k_block + i, i * chunk, 0, transpose, width, rows, k_tiles);
                }
                cb_pop_front(cb_weight, k_block * chunk);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, rows * chunk);
            tile_regs_wait();
            for (uint32_t t = 0; t < rows * width; ++t) {
                pack_tile(t, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, rows * chunk);
        }
        cb_pop_front(cb_act, rows * k_tiles);
    }
}
