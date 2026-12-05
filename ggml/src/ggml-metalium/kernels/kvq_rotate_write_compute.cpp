// SPDX-License-Identifier: MIT

// Compute of the one-token rotated K/V write (ttggml::kvq_rotate_write): rotated tile d of the head = sum over k of
// source tile k (c_0) times the transpose of rotation tile (d, k) (c_1), as ggml's MUL_MAT(rot, x) = x rot^T, into c_16
// in the source's format. Compile args: 0 NT.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr auto cb_x = tt::CBIndex::c_0, cb_rot = tt::CBIndex::c_1, cb_out = tt::CBIndex::c_16;
    compute_kernel_hw_startup(cb_x, cb_rot, cb_out);
    matmul_init(cb_x, cb_rot, true);
    cb_wait_front(cb_x, NT);
    cb_wait_front(cb_rot, NT);
    tile_regs_acquire();
    for (uint32_t k = 0; k < NT; k++) {
        matmul_tiles(cb_x, cb_rot, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(cb_out, 1);
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_x, NT);
    cb_pop_front(cb_rot, NT);
}
