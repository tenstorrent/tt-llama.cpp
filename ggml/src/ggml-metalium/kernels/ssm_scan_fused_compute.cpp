// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/log1p.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

// The compute of the fused SSM_SCAN program (ssm_scan_fused.cpp), per sequence b, per token t and per 32-channel unit of
// this core, in FLOAT32 on the SFPU in the CPU kernel's order (ggml-cpu ops.cpp, ggml_compute_forward_ssm_scan_f32):
//   at a head's first unit  dt' = softplus(dt), dA = exp(dt' A)                       (column tiles, kept for the head)
//                           softplus(t) = relu(t) + log1p(exp(-|t|)) from the FP32 exp and log1p (DEST 2 the residual)
//   per state tile          S' = S * dA + B * (x * dt'),  P = S' * C                  (dA and x * dt' broadcast by column)
//   per unit                Q = sum_i Sel_i P_i,  y = Q 1                             (two 0/1 matmuls, the y reduce)
// S is the reader's state at the first token and the carry after it: S' goes back to the carry for the next token and
// to the writer at the tokens whose state is a snapshot (slot T - 1 - t below K). A state tile leaves its CB before the
// carry's reserve, so the carry holds the units' tiles of one token in order.
// Every CB the SFPU reads is UnpackToDestFp32 (the state, the carry, x, dt, A, dt', dA, B, C), so those values reach
// DEST exact. Only the reduce reads srcA / srcB, from Default-mode CBs of its own (P, the selectors, Q, the ones
// column): the selectors and the ones are exact there, P and Q round to TF32. copy_tile's math step waits for its
// unpack-to-DEST copy (math_unpack_to_dest_tile_ready), so no matmul overlaps a copy that turns the SrcA swizzle off.
//
// Named compile args: d_state, head_dim, heads_per_group, state_plain, tokens, seqs, snapshots. Runtime args: the first
// unit, one past the last.

namespace {

constexpr uint32_t cb_state = 0, cb_x = 1, cb_dt = 2, cb_a = 3, cb_dtp = 4, cb_da = 5, cb_b = 6, cb_c = 7;
constexpr uint32_t cb_sel = 8, cb_ones = 9, cb_p = 10, cb_q = 11, cb_carry = 12, cb_state_out = 16, cb_y = 17;
constexpr uint32_t cb_y_raw = 13, cb_gate = 14, cb_dcol = 15;   // the gate form
constexpr uint32_t none = 0xffffffff;

void copy_from(uint32_t cb, uint32_t tile, uint32_t dst) {
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t d_state = get_named_compile_time_arg_val("d_state");
    constexpr uint32_t head_dim = get_named_compile_time_arg_val("head_dim");
    constexpr uint32_t heads_per_group = get_named_compile_time_arg_val("heads_per_group");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t seqs = get_named_compile_time_arg_val("seqs");
    constexpr uint32_t snapshots = get_named_compile_time_arg_val("snapshots");
    constexpr bool gate = get_named_compile_time_arg_val("gate") == 1;
    constexpr uint32_t tiles_per_unit = d_state / 32;
    constexpr bool plain = get_named_compile_time_arg_val("state_plain") == 1;
    constexpr uint32_t group_tiles = plain ? tiles_per_unit : 1;
    const uint32_t unit_first = get_arg_val<uint32_t>(0);
    const uint32_t unit_last = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_state, cb_state_out);
    cb_wait_front(cb_sel, tiles_per_unit);
    cb_wait_front(cb_ones, 1);

    for (uint32_t b = 0; b < seqs; ++b) {
        for (uint32_t t = 0; t < tokens; ++t) {
            const uint32_t source = t == 0 ? cb_state : cb_carry;
            const bool carry = t + 1 < tokens, snapshot = tokens - 1 - t < snapshots;
            uint32_t head = none, group = none;
            for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
                // A head's dt' and dA columns, kept while its units last.
                const uint32_t unit_head = unit * 32 / head_dim;
                if (unit_head != head) {
                    if (head != none) {
                        cb_pop_front(cb_dtp, 1);
                        cb_pop_front(cb_da, 1);
                    }
                    head = unit_head;
                    cb_wait_front(cb_dt, 1);
                    cb_wait_front(cb_a, 1);
                    cb_reserve_back(cb_dtp, 1);
                    cb_reserve_back(cb_da, 1);
                    tile_regs_acquire();
                    // Past 20, log1p(exp(-t)) is under half of t's ULP, so dt' is t: ggml_compute_softplus_f32's threshold.
                    copy_from(cb_dt, 0, 0);
                    copy_tile(cb_dt, 0, 2);
                    abs_tile_init();
                    abs_tile(2);
                    negative_tile_init();
                    negative_tile(2);
                    exp_tile_init();
                    exp_tile(2);
                    log1p_tile_init();
                    log1p_tile(2);
                    relu_tile_init();
                    relu_tile(0);
                    add_binary_tile_init();
                    add_binary_tile(0, 2, 0);
                    copy_from(cb_a, 0, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 1);
                    exp_tile_init();
                    exp_tile(1);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_dtp);
                    pack_tile(1, cb_da);
                    tile_regs_release();
                    cb_push_back(cb_dtp, 1);
                    cb_push_back(cb_da, 1);
                    cb_pop_front(cb_dt, 1);
                    cb_pop_front(cb_a, 1);
                    cb_wait_front(cb_dtp, 1);
                    cb_wait_front(cb_da, 1);
                }
                // A group's B and C rows, kept while its units last.
                if (head / heads_per_group != group) {
                    if (group != none) {
                        cb_pop_front(cb_b, group_tiles);
                        cb_pop_front(cb_c, group_tiles);
                    }
                    group = head / heads_per_group;
                    cb_wait_front(cb_b, group_tiles);
                    cb_wait_front(cb_c, group_tiles);
                }

                // The unit's state tiles: the new state, kept and written where it is a snapshot, and its product with C.
                cb_wait_front(cb_x, tiles_per_unit);
                for (uint32_t i = 0; i < tiles_per_unit; ++i) {
                    const uint32_t rows = plain ? i : 0;
                    tile_regs_acquire();
                    cb_wait_front(source, 1);
                    copy_from(source, 0, 0);
                    cb_pop_front(source, 1);
                    if (carry) {
                        cb_reserve_back(cb_carry, 1);
                    }
                    if (snapshot) {
                        cb_reserve_back(cb_state_out, 1);
                    }
                    cb_reserve_back(cb_p, 1);
                    copy_from(cb_da, 0, 1);
                    sfpu_mul_bcast_col_init();
                    sfpu_mul_bcast_col(0, 1);          // S * dA
                    copy_from(cb_x, i, 1);
                    copy_from(cb_dtp, 0, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(1, 2, 1);          // x * dt'
                    copy_from(cb_b, rows, 2);
                    sfpu_mul_bcast_col_init();
                    sfpu_mul_bcast_col(2, 1);          // B * (x * dt')
                    add_binary_tile_init();
                    add_binary_tile(0, 2, 0);          // S'
                    copy_from(cb_c, rows, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 1);          // P = S' * C
                    tile_regs_commit();
                    tile_regs_wait();
                    if (carry) {
                        pack_tile(0, cb_carry);
                    }
                    if (snapshot) {
                        pack_tile(0, cb_state_out);
                    }
                    pack_tile(1, cb_p);
                    tile_regs_release();
                    if (carry) {
                        cb_push_back(cb_carry, 1);
                    }
                    if (snapshot) {
                        cb_push_back(cb_state_out, 1);
                    }
                    cb_push_back(cb_p, 1);
                }
                cb_pop_front(cb_x, tiles_per_unit);

                // y of the unit's 32 channels, a column: Q = sum_i Sel_i P_i adds a channel's rows, Q 1 its 32 columns.
                cb_wait_front(cb_p, tiles_per_unit);
                cb_reserve_back(cb_q, 1);
                reconfig_data_format(cb_p, cb_sel);   // srcA the matmul's in1, srcB its in0
                matmul_init(cb_sel, cb_p);
                tile_regs_acquire();
                for (uint32_t i = 0; i < tiles_per_unit; ++i) {
                    matmul_tiles(cb_sel, cb_p, i, i, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_q);
                tile_regs_release();
                cb_push_back(cb_q, 1);
                cb_pop_front(cb_p, tiles_per_unit);
                cb_wait_front(cb_q, 1);
                constexpr uint32_t y_out = gate ? cb_y_raw : cb_y;
                cb_reserve_back(y_out, 1);
                reconfig_data_format(cb_ones, cb_q);
                matmul_init(cb_q, cb_ones);
                tile_regs_acquire();
                matmul_tiles(cb_q, cb_ones, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, y_out);
                tile_regs_release();
                cb_push_back(y_out, 1);
                cb_pop_front(cb_q, 1);
                reconfig_data_format(cb_state, cb_state);
                if constexpr (gate) {
                    // y = (y + x D) SiLU(z) in FLOAT32 on the SFPU, ggml's order (mamba-base.cpp: add, then swiglu_split)
                    cb_wait_front(cb_y_raw, 1);
                    cb_wait_front(cb_gate, 2);
                    cb_wait_front(cb_dcol, 1);
                    cb_reserve_back(cb_y, 1);
                    tile_regs_acquire();
                    copy_from(cb_y_raw, 0, 0);
                    copy_from(cb_gate, 0, 1);
                    copy_from(cb_dcol, 0, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(1, 2, 1);          // x D
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);          // y + x D
                    copy_from(cb_gate, 1, 1);
                    silu_tile_init();
                    silu_tile(1);                      // SiLU(z)
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_y);
                    tile_regs_release();
                    cb_push_back(cb_y, 1);
                    cb_pop_front(cb_y_raw, 1);
                    cb_pop_front(cb_gate, 2);
                    cb_pop_front(cb_dcol, 1);
                }
            }
            // The token's last dt', dA, B and C: the next token's first unit takes its own.
            cb_pop_front(cb_dtp, 1);
            cb_pop_front(cb_da, 1);
            cb_pop_front(cb_b, group_tiles);
            cb_pop_front(cb_c, group_tiles);
        }
    }
}
