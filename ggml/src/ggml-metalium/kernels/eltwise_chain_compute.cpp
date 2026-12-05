// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

using namespace ckernel;

// The compute of an elementwise chain (eltwise_chain.cpp): per output tile, the generated ELTWISE_CHAIN_BODY loads each
// input's tile from CB i into a DEST register (copy_tile, or unary_bcast where the input is broadcast within the tile)
// and runs the chain's SFPU steps on the registers in FLOAT32; register out_register is packed to CB 16.
// Named compile args: inputs, out_register. Define: ELTWISE_CHAIN_BODY.

namespace {
constexpr uint32_t cb_out = 16;

// a FLOAT32 constant of the chain, written as its bits
inline float bits_f(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } v{u};
    return v.f;
}

// unary_bcast picks the unpack path per operand (a 32-bit CB unpacks straight to DEST, a 16-bit one through SrcA), so BFLOAT16
// and FLOAT32 inputs mix in one chain; copy_tile's path is fixed per kernel and garbles one of them.
template <BroadcastType B>
void load(uint32_t cb, uint32_t reg) {
#ifdef ELTWISE_CHAIN_RECONFIG
    // inputs of different formats: point both source registers' formats at this CB before its unpack
    reconfig_data_format(cb, cb);
#endif
    unary_bcast_init<B>(cb);
    unary_bcast<B>(cb, 0, reg);
    unary_bcast_uninit<B>(cb);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t inputs = get_named_compile_time_arg_val("inputs");
    constexpr uint32_t out_register = get_named_compile_time_arg_val("out_register");
    const uint32_t count = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(0, cb_out);
    for (uint32_t t = 0; t < count; ++t) {
        for (uint32_t i = 0; i < inputs; ++i) {
            cb_wait_front(i, 1);
        }
        tile_regs_acquire();
        ELTWISE_CHAIN_BODY
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_reconfig_data_format(cb_out);
        pack_tile(out_register, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
        for (uint32_t i = 0; i < inputs; ++i) {
            cb_pop_front(i, 1);
        }
    }
}
