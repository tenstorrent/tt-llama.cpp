// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

#include <type_traits>

// Non-legacy reciprocal across tt-metal versions: older recip_tile<legacy_compat> defaults to the legacy path, newer
// headers take a ckernel::ReciprocalDestAcc and have only the non-legacy one. The header is probed through an opaque
// redeclaration of ReciprocalDestAcc; the branch not taken is never instantiated.
namespace ckernel {
enum class ReciprocalDestAcc;
}
namespace ttggml_recip {
template <typename E, typename = void>
struct typed_api : std::false_type {};
template <typename E>
struct typed_api<E, std::void_t<decltype(E::BF16)>> : std::true_type {};
template <typename E>
struct legacy_compat {
    static constexpr bool value = false;   // the old API's Boolean: false = the non-legacy reciprocal
};
template <typename E = ckernel::ReciprocalDestAcc>
ALWI void init() {
    if constexpr (typed_api<E>::value) {
        ckernel::recip_tile_init();
    } else {
        ckernel::recip_tile_init<legacy_compat<E>::value>();
    }
}
template <typename E = ckernel::ReciprocalDestAcc>
ALWI void tile(uint32_t idst, ckernel::VectorMode mode = ckernel::VectorMode::RC) {
    if constexpr (typed_api<E>::value) {
        ckernel::recip_tile(idst, mode);
    } else {
        ckernel::recip_tile<legacy_compat<E>::value>(idst);
    }
}
}  // namespace ttggml_recip

// The compute of the fused GDN step (gdn_step_fused.cpp), per value head and per unit of this core, in FLOAT32 in the
// CPU kernel's order (ggml-cpu ops.cpp, ggml_compute_forward_gated_delta_net_one_chunk, at one token, after
// ggml_compute_forward_l2_norm_f32):
//   per head   kn = k / max(sqrt(sum k^2 + root_k), eps_k), qn likewise (row 0 of S / 32 row tiles; ggml_l2_norm is
//              root 0, llama's build_gdn_l2_norm x * rsqrt(sum x^2 + eps) is eps 0)
//              decay = exp(g)                                           (a column)
//   per unit   per k block b:  Sd_b = S_b decay,  P_b = Sd_b kn_b       (kn_b broadcast by row)
//              delta = (v - sum_b P_b 1) beta                          (columns: value v0 + r in row r)
//              per k block b:  S'_b = Sd_b + delta kn_b,  P_b = S'_b qn_b
//              o = (sum_b P_b 1) / sqrt(S)
// The state tiles are value-major (tile b holds k block b, value v0 + r in row r), so every product and the update are
// elementwise SFPU operations on FLOAT32 operands in DEST: every CB the compute reads is UnpackToDestFp32, and nothing
// passes through srcA / srcB. The sums over k (of the products, and of the squares) are SFPU FLOAT32 adds too: the term
// tiles of the k blocks added tile by tile, then each row's 32 columns (sfpu_reduce SUM over the row, into column 0).
// Not an FPU reduce: one MVMUL aligns each group of 8 products to its largest and keeps about 16 bits of their sum.
//
// Named compile args: head_width, q_eps, k_eps, q_root_eps, k_root_eps, scale (FLOAT32 bits). Runtime args: the first unit, one past the last.
//
// The layer form (GDN_LAYER defined) computes the step's inputs and its output gate too, in FLOAT32 in the CPU's order:
//   per head   q / k block b = silu(sum_t taps_t kernel_t)                  (tap t in row t: the sum over rows, into row 0)
//              decay = exp(softplus(alpha + dt_bias) A), beta = sigmoid(b)   (softplus(x) = log(1 + exp(x)), x past 20)
//   per unit   v = silu(sum_t taps_t kernel_t)                              (tap t in column t: the sum into column 0)
//              then the step; o is kept, and after the head's last unit here sum o^2 over them goes to the writer
//   per head   once the reader has every core's sum: scale = 1 / sqrt(sum / S + eps), and per unit
//              o scale w gate(z) to the writer (ggml_rms_norm, its weight, then the gate: SiLU, or sigmoid where
//              output_gate is 1)
// Named compile args then also: norm_eps, inv_width (FLOAT32 bits), output_gate.
//
// The loop form (GDN_LOOP too: kernels/gdn_layer_loop_*.cpp) runs the layer form over `tokens` tokens in turn. Token 0
// reads the states the reader pushes; every later token reads the states the token before left in cb_carry. Token t's
// new states also go to the writer where bit t of the runtime mask is set. Named compile arg: tokens; runtime arg 2: the
// mask.
//
// The DEST chain (GDN_DEST_CHAIN, one-token layer only) runs the same operations in the same order with fewer packs and
// unpacks: the squares of a norm summed and inverted in one section; per unit the products S_b decay kn_b summed over b
// and delta in one section (decay held in DEST), the decayed state recomputed from the input state where the update needs
// it, and the output scale applied in the section of its sum. No cb_decayed, cb_sum.

// Lean SFPU (GDN_LEAN_SFPU): the vector tiles' elementwise operations over the part that carries values: a row tile's
// row 0 and the q / k conv's tap rows 0 .. 3 (faces 0 and 1, the first two SFPU iterations: square takes rows in pairs of
// iterations), a column tile's
// column 0 (faces 0 and 2, every row). The same operations on those elements; the reductions, the broadcasts and the
// scalar chains stay whole-tile, and nothing reads the elements left out.
namespace lean {
using ckernel::VectorMode;
constexpr VectorMode row = VectorMode::R, col = VectorMode::C;
constexpr int row0 = 2, tap_rows = 2, all_rows = 8;
#ifdef GDN_LEAN_SFPU
template <VectorMode mode, int iterations>
ALWI void mul(uint32_t a, uint32_t b, uint32_t out) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, iterations, DST_ACCUM_MODE), a, b, out, mode)));
}
template <VectorMode mode, int iterations>
ALWI void add(uint32_t a, uint32_t b, uint32_t out) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::ADD, iterations, DST_ACCUM_MODE), a, b, out, mode)));
}
template <VectorMode mode, int iterations>
ALWI void silu(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, iterations), d, mode));
}
template <VectorMode mode, int iterations>
ALWI void square(uint32_t d) { square_tile<DST_ACCUM_MODE, mode, iterations>(d); }
template <VectorMode mode, int iterations>
ALWI void sigmoid(uint32_t d) { sigmoid_tile<mode, false, DST_ACCUM_MODE, iterations>(d); }
template <VectorMode mode, int iterations>
ALWI void exp(uint32_t d) { exp_tile<false, false, ckernel::InputClamping::ClampToNegative, iterations>(d, mode); }
#else
template <VectorMode, int> ALWI void mul(uint32_t a, uint32_t b, uint32_t out) { mul_binary_tile(a, b, out); }
template <VectorMode, int> ALWI void add(uint32_t a, uint32_t b, uint32_t out) { add_binary_tile(a, b, out); }
template <VectorMode, int> ALWI void silu(uint32_t d) { silu_tile(d); }
template <VectorMode, int> ALWI void square(uint32_t d) { square_tile(d); }
template <VectorMode, int> ALWI void sigmoid(uint32_t d) { sigmoid_tile(d); }
template <VectorMode, int> ALWI void exp(uint32_t d) { exp_tile(d); }
#endif
}  // namespace lean

// The scalar chains over the rows that carry them (lean = true: GDN_LEAN_TAIL's output scale, GDN_LEAN_NORM's inverse
// norms): a sum lands at (0, 0) of its tile and nothing reads past face row 3 of faces 0 and 1, so the same operations
// run over those rows only (VectorMode R, two iterations a face where the API takes them).
namespace scalar {
using ckernel::VectorMode;
#if defined(GDN_LEAN_TAIL) || defined(GDN_LEAN_NORM)
template <bool L>
ALWI void mul(uint32_t d, uint32_t bits) { mul_unary_tile(d, bits, L ? VectorMode::R : VectorMode::RC); }
template <bool L>
ALWI void add(uint32_t d, uint32_t bits) { add_unary_tile(d, bits, L ? VectorMode::R : VectorMode::RC); }
template <bool L>
ALWI void sqrt(uint32_t d) {
    if constexpr (L) {
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sqrt, (APPROX, lean::row0, DST_ACCUM_MODE, false), d, VectorMode::R));
    } else {
        sqrt_tile(d);
    }
}
template <bool L>
ALWI void max(uint32_t d, uint32_t bits) {
    if constexpr (L) {
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_max_min, (true, APPROX), d, VectorMode::R, bits));
    } else {
        unary_max_tile(d, bits);
    }
}
template <bool L>
ALWI void recip(uint32_t d) { ttggml_recip::tile(d, L ? VectorMode::R : VectorMode::RC); }
#else
template <bool> ALWI void mul(uint32_t d, uint32_t bits) { mul_unary_tile(d, bits); }
template <bool> ALWI void add(uint32_t d, uint32_t bits) { add_unary_tile(d, bits); }
template <bool> ALWI void sqrt(uint32_t d) { sqrt_tile(d); }
template <bool> ALWI void max(uint32_t d, uint32_t bits) { unary_max_tile(d, bits); }
template <bool> ALWI void recip(uint32_t d) { ttggml_recip::tile(d); }
#endif
#ifdef GDN_LEAN_TAIL
constexpr bool tail = true;
#else
constexpr bool tail = false;
#endif
#ifdef GDN_LEAN_NORM
constexpr bool norm = true;
#else
constexpr bool norm = false;
#endif
}  // namespace scalar

// The q / k tap tiles' rows 4 .. 31 are not zeroed in L1 (GDN_QK_ROWS, the fast feed's conv taps): the conv zeroes them in
// DEST after the product of rows 0 .. 3, before the sum over the rows. DEST entries 0, 1, 8, 9 of a tile are rows 0 .. 3.
#if defined(GDN_QK_ROWS) && defined(TRISC_MATH)
namespace qk_rows {
inline void zero_below_taps() {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
#pragma GCC unroll 32
    for (int k = 0; k < 32; ++k) {
        if (k != 0 && k != 1 && k != 8 && k != 9) {
            sfpi::dst_reg[k] = 0.0f;
        }
    }
    math::clear_dst_reg_addr();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
}
}  // namespace qk_rows
#endif

// The lean norm (GDN_LEAN_NORM): the inverse norm at (0, 0) of DEST tile `from` copied to every column of rows 0 .. 3 of
// tile `to` (row r takes its own column 0; only row 0 is read), so the normalize is an elementwise lean multiply of the
// raw rows 0 .. 3 (the same SFPU multiply the column broadcast did for row 0). An SFPLOAD of entry k of a FLOAT32 tile
// holds rows (k >> 4) 16 + ((k >> 1) & 3) 4 + i in lanes 8 i .. 8 i + 7, columns ((k >> 3) & 1) 16 + (k & 1) + 2 c in lane
// 8 i + c: entries 0, 1, 8, 9 are rows 0 .. 3, every column, and lane 8 i of entry 0 is (i, 0).
#if defined(GDN_LEAN_NORM) && defined(TRISC_MATH)
namespace lean_norm {
using namespace sfpi;
constexpr int T = 32;   // DEST entries a FLOAT32 tile
inline void spread_inverse(int from, int to) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    const vFloat x = dst_reg[from * T];
    vFloat b = 0.0f;
    v_if ((vConstTileId & 15) == 0) { b = x; }   // lane 8 i: column 0 (LTILEID holds twice the lane)
    v_endif;
    vFloat t = subvec_shflror1(b);            // each row's 8 lanes: lane 0 added to zeros, exact
    b = b + t;
    t = subvec_shflror1(b);
    t = subvec_shflror1(t);
    b = b + t;
    t = subvec_shflror1(b);
    t = subvec_shflror1(t);
    t = subvec_shflror1(t);
    t = subvec_shflror1(t);
    b = b + t;
    dst_reg[to * T] = b;
    dst_reg[to * T + 1] = b;
    dst_reg[to * T + 8] = b;
    dst_reg[to * T + 9] = b;
    math::clear_dst_reg_addr();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
}
}  // namespace lean_norm
#endif

// The fused unit (GDN_UNIT_FUSED, with the lean norm and the DEST chain): the unit's elementwise work as SFPU passes over
// rep tiles, in the half-sync sections of the DEST chain. kn_b and qn_b carry the normalized row in every row (the lean
// norm's row 0 copied down by two SFPTRANSPs), the decay tile its value in every element, and the delta section leaves a
// tile with delta (row r: delta_r) in every column of faces 0 / 2 and the decay in faces 1 / 3. Each pass is SFPMUL /
// SFPADD in the order the broadcast passes took (one rounding each, no fused multiply-add):
//   delta section, per k block b:  P = (S_b decay) kn_b;  acc = P (b = 0), acc + P (b > 0)
//   update section, per k block b: S' = S_b decay + kn_b delta;  terms = S' qn_b
// Raw SFPLOAD / SFPSTORE addresses: a FLOAT32 tile is 64 units; a 4-row band of 8 columns (one load) at
// 16 face + 4 band + 2 half, faces 0 / 1 rows 0 .. 15, faces 2 / 3 rows 16 .. 31 (ckernel_sfpu_binary_bcast.h's map).
#if defined(GDN_UNIT_FUSED) && defined(TRISC_MATH)
namespace unit_fused {
using namespace sfpi;
constexpr uint32_t tile = 64;
constexpr uint32_t bands[8] = {0, 4, 8, 12, 32, 36, 40, 44};   // the row bands' first slots (faces 0 / 2)
constexpr uint32_t groups[4] = {0, 2, 16, 18};                  // a band's 4 column groups
constexpr InstrModLoadStore im = InstrModLoadStore::DEFAULT;
inline void begin() {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
}
inline void end() {
    math::clear_dst_reg_addr();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
}
// Each row's lane 0 (column 0 of its 8) in all 8 lanes: zeros elsewhere, then rotations added (exact).
sfpi_inline vFloat lane0(vFloat x) {
    vFloat b = 0.0f;
    v_if ((vConstTileId & 15) == 0) { b = x; }
    v_endif;
    vFloat t = subvec_shflror1(b);
    b = b + t;
    t = subvec_shflror1(b);
    t = subvec_shflror1(t);
    b = b + t;
    t = subvec_shflror1(b);
    t = subvec_shflror1(t);
    t = subvec_shflror1(t);
    t = subvec_shflror1(t);
    return b + t;
}
// Column 0 of every row of DEST tile `t` in all 32 columns (sfpi entries: a band's groups are entries 0, 1, 8, 9).
inline void spread_column(int t) {
    begin();
#pragma GCC unroll 8
    for (int g = 0; g < 8; ++g) {
        const int k = t * 32 + 16 * (g >> 2) + 2 * (g & 3);
        const vFloat x = dst_reg[k];
        const vFloat b = lane0(x);
        dst_reg[k] = b;
        dst_reg[k + 1] = b;
        dst_reg[k + 8] = b;
        dst_reg[k + 9] = b;
    }
    end();
}
// Row 0 of DEST tile `t` in every row: band 0's 4 groups transposed (LREG0 = row 0), copied to LREG0 .. 3 and transposed
// back (LREG i = group i of row 0 in all 4 rows), stored to every band.
inline void spread_row(uint32_t t) {
    begin();
    const uint32_t base = t * tile;
    for (uint32_t i = 0; i < 4; ++i) {
        TT_SFPLOAD(i, im, ADDR_MOD_7, base + groups[i]);
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);
    TTI_SFPNOP;
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPNOP;
    for (uint32_t band : bands) {
        for (uint32_t i = 0; i < 4; ++i) {
            TT_SFPSTORE(i, im, ADDR_MOD_7, base + band + groups[i]);
        }
    }
    end();
}
// Delta section, one k block: DEST 0 the sum, 1 S_b, 2 kn_b (rep), 3 the decay (rep).
inline void delta_pass(bool first) {
    begin();
    for (uint32_t band : bands) {
        TT_SFPLOAD(p_sfpu::LREG7, im, ADDR_MOD_7, 3 * tile + band);
        for (uint32_t g : groups) {
            const uint32_t at = band + g;
            TT_SFPLOAD(p_sfpu::LREG0, im, ADDR_MOD_7, tile + at);
            TT_SFPLOAD(p_sfpu::LREG1, im, ADDR_MOD_7, 2 * tile + at);
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);   // S decay
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);   // (S decay) kn
            if (!first) {
                TT_SFPLOAD(p_sfpu::LREG2, im, ADDR_MOD_7, at);
                TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG0, 0);   // acc + P
            }
            TT_SFPSTORE(p_sfpu::LREG0, im, ADDR_MOD_7, at);
        }
    }
    end();
}
// The delta tile for the update sections into DEST `out`: delta (column 0 of DEST 0) in every column of faces 0 / 2,
// the decay (DEST 3, rep) in faces 1 / 3.
inline void delta_tile(int out) {
    begin();
#pragma GCC unroll 8
    for (int g = 0; g < 8; ++g) {
        const int k = 16 * (g >> 2) + 2 * (g & 3);
        const vFloat x = dst_reg[k];
        const vFloat d = lane0(x);
        dst_reg[out * 32 + k] = d;
        dst_reg[out * 32 + k + 1] = d;
        const vFloat e = dst_reg[3 * 32 + k];
        dst_reg[out * 32 + k + 8] = e;
        dst_reg[out * 32 + k + 9] = e;
    }
    end();
}
// Update section, one k block: DEST 0 S_b (to S'), 1 kn_b (rep; to the terms), 2 qn_b (rep), 3 the delta tile.
inline void update_pass() {
    begin();
    for (uint32_t band : bands) {
        TT_SFPLOAD(p_sfpu::LREG6, im, ADDR_MOD_7, 3 * tile + band);        // delta
        TT_SFPLOAD(p_sfpu::LREG7, im, ADDR_MOD_7, 3 * tile + band + 16);   // decay
        for (uint32_t g : groups) {
            const uint32_t at = band + g;
            TT_SFPLOAD(p_sfpu::LREG0, im, ADDR_MOD_7, at);
            TT_SFPLOAD(p_sfpu::LREG1, im, ADDR_MOD_7, tile + at);
            TT_SFPLOAD(p_sfpu::LREG2, im, ADDR_MOD_7, 2 * tile + at);
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);   // S decay
            TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);   // kn delta
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);   // S'
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);   // S' qn
            TT_SFPSTORE(p_sfpu::LREG0, im, ADDR_MOD_7, at);
            TT_SFPSTORE(p_sfpu::LREG1, im, ADDR_MOD_7, tile + at);
        }
    }
    end();
}
}  // namespace unit_fused
#endif

namespace {

constexpr uint32_t cb_state = 0, cb_q_raw = 1, cb_k_raw = 2, cb_g = 3, cb_beta = 4, cb_v = 5;
constexpr uint32_t cb_terms = 7, cb_sum = 8, cb_inv = 9, cb_qn = 10, cb_kn = 11, cb_decay = 12, cb_decayed = 13;
constexpr uint32_t cb_delta = 14, cb_state_out = 16, cb_out = 17;
constexpr uint32_t none = 0xffffffff;
// the decay's tiles a head: one column, or (GDN_KDA, the per-key-column gate, the one-token step alone) one row per k block
#ifdef GDN_KDA
#if defined(GDN_LAYER) || defined(GDN_DEST_CHAIN)
#error "the per-key-column gate is the one-token step alone: no layer form, no DEST chain"
#endif
#define GDN_G_TILES(k_blocks) (k_blocks)
#else
#define GDN_G_TILES(k_blocks) 1u
#endif
#ifdef GDN_LAYER
constexpr uint32_t cb_gates = 3, cb_qk_taps = 6, cb_qk_kernel = 15, cb_v_taps = 18, cb_v_kernel = 19, cb_o = 20;
constexpr uint32_t cb_partial = 21, cb_total = 22, cb_scale = 23, cb_z = 27, cb_w = 28;
constexpr uint32_t cb_gated = 13;   // the lean tail's gate(z) and w a unit (the decayed state's CB, unused by the DEST chain)
constexpr uint32_t gate_alpha = 0, gate_dt = 1, gate_a = 2, gate_b = 3;   // the reader's order in cb_gates
constexpr uint32_t one = 0x3f800000, softplus_threshold = 0x41a00000;     // 1.0f, 20.0f
#endif
#ifdef GDN_LOOP
constexpr uint32_t cb_carry = 24;                                          // the states one token leaves the next
#endif

// Every CB the compute reads is FLOAT32 unpacked to DEST and no FPU math runs between copies, so the DEST chain sets the
// copy up once (kernel_main) and each copy_tile names its CB.
void copy_from(uint32_t cb, uint32_t tile, uint32_t dst) {
#ifndef GDN_DEST_CHAIN
    copy_init(cb);
#endif
    copy_tile(cb, tile, dst);
}

#ifdef GDN_LAYER
// One block of the conv to `out`: the taps times the kernel taps, summed over the taps along `dim`, then SiLU.
template <ReduceDim dim>
void conv_silu(uint32_t taps, uint32_t kernel, uint32_t tile, uint32_t out) {
    tile_regs_acquire();
    copy_from(taps, tile, 0);
    copy_from(kernel, tile, 1);
    // q / k: taps in rows 0 .. 3, the sum in row 0; v: taps in columns 0 .. 3, the sum in column 0
    constexpr bool rows = dim == ReduceDim::REDUCE_COL;
    mul_binary_tile_init();
    lean::mul<rows ? lean::row : lean::col, rows ? lean::tap_rows : lean::all_rows>(0, 1, 0);
#ifdef GDN_QK_ROWS
    if constexpr (rows) {
        MATH((qk_rows::zero_below_taps()));
    }
#endif
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, dim>(0);
    silu_tile_init();
    lean::silu<rows ? lean::row : lean::col, rows ? lean::row0 : lean::all_rows>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
}
#endif

#ifdef GDN_DEST_CHAIN
// Inside an acquired section: the row sums of the k_blocks term tiles in cb_terms, in column 0 of DEST 0 (uses 0 and 1).
template <uint32_t k_blocks>
void sum_terms_in_dest() {
    copy_from(cb_terms, 0, 0);
    for (uint32_t b = 1; b < k_blocks; ++b) {
        copy_from(cb_terms, b, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
}
#endif

// The row sums of the k_blocks term tiles in cb_terms, in column 0 of one tile, to cb_sum (its other columns are not
// read).
template <uint32_t k_blocks>
void sum_rows() {
    cb_wait_front(cb_terms, k_blocks);
    cb_reserve_back(cb_sum, 1);
    tile_regs_acquire();
    copy_from(cb_terms, 0, 0);
    for (uint32_t b = 1; b < k_blocks; ++b) {
        copy_from(cb_terms, b, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_sum);
    tile_regs_release();
    cb_push_back(cb_sum, 1);
    cb_pop_front(cb_terms, k_blocks);
}

// Row 0 of the k_blocks raw tiles divided by max(sqrt(its sum of squares + root), eps) to `normed` (ggml_l2_norm: root
// 0; llama's build_gdn_l2_norm: eps 0); pops `raw`.
template <uint32_t k_blocks>
void l2_normalize(uint32_t raw, uint32_t normed, uint32_t eps_bits, uint32_t root_bits) {
    cb_wait_front(raw, k_blocks);
#ifdef GDN_LEAN_NORM
    // The DEST chain's sum of squares, the scalar chain over rows 0 .. 3, the inverse spread over row 0 (DEST 1, to
    // cb_inv), and the first two blocks normalized in the same section; the other blocks in a second one.
    static_assert(k_blocks == 4, "the lean norm is written for 4 k blocks");
    cb_reserve_back(cb_inv, 1);
    cb_reserve_back(normed, k_blocks);
    tile_regs_acquire();
    copy_from(raw, 0, 0);
    square_tile_init();
    lean::square<lean::row, lean::row0>(0);
    for (uint32_t b = 1; b < k_blocks; ++b) {
        copy_from(raw, b, 1);
        square_tile_init();
        lean::square<lean::row, lean::row0>(1);
        add_binary_tile_init();
        lean::add<lean::row, lean::row0>(0, 1, 0);
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
    if (root_bits != 0) {
        binop_with_scalar_tile_init();
        scalar::add<true>(0, root_bits);
    }
    sqrt_tile_init();
    scalar::sqrt<true>(0);
    unary_max_tile_init();
    scalar::max<true>(0, eps_bits);
    ttggml_recip::init();
    scalar::recip<true>(0);
    MATH((lean_norm::spread_inverse(0, 1)));
    copy_from(raw, 0, 2);
    copy_from(raw, 1, 3);
    mul_binary_tile_init();
    lean::mul<lean::row, lean::row0>(2, 1, 2);
    lean::mul<lean::row, lean::row0>(3, 1, 3);
#ifdef GDN_UNIT_FUSED
    MATH((unit_fused::spread_row(2)));
    MATH((unit_fused::spread_row(3)));
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(1, cb_inv);
    pack_tile(2, normed);
    pack_tile(3, normed);
    tile_regs_release();
    cb_push_back(cb_inv, 1);
    cb_wait_front(cb_inv, 1);
    tile_regs_acquire();
    copy_from(cb_inv, 0, 2);
    copy_from(raw, 2, 0);
    copy_from(raw, 3, 1);
    mul_binary_tile_init();
    lean::mul<lean::row, lean::row0>(0, 2, 0);
    lean::mul<lean::row, lean::row0>(1, 2, 1);
#ifdef GDN_UNIT_FUSED
    MATH((unit_fused::spread_row(0)));
    MATH((unit_fused::spread_row(1)));
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, normed);
    pack_tile(1, normed);
    tile_regs_release();
    cb_push_back(normed, k_blocks);
    cb_pop_front(cb_inv, 1);
    cb_pop_front(raw, k_blocks);
    return;
#endif
#ifdef GDN_DEST_CHAIN
    cb_reserve_back(cb_inv, 1);
    tile_regs_acquire();
    copy_from(raw, 0, 0);
    square_tile_init();
    lean::square<lean::row, lean::row0>(0);
    for (uint32_t b = 1; b < k_blocks; ++b) {
        copy_from(raw, b, 1);
        square_tile_init();
        lean::square<lean::row, lean::row0>(1);
        add_binary_tile_init();
        lean::add<lean::row, lean::row0>(0, 1, 0);
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
#else
    for (uint32_t b = 0; b < k_blocks; ++b) {
        cb_reserve_back(cb_terms, 1);
        tile_regs_acquire();
        copy_from(raw, b, 0);
        square_tile_init();
        lean::square<lean::row, lean::row0>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_terms);
        tile_regs_release();
        cb_push_back(cb_terms, 1);
    }
    sum_rows<k_blocks>();
    // the inverse norm at (0, 0); the rows past 0 hold 1 / max(sqrt(root), eps) and scale zeros
    cb_wait_front(cb_sum, 1);
    cb_reserve_back(cb_inv, 1);
    tile_regs_acquire();
    copy_from(cb_sum, 0, 0);
#endif
    if (root_bits != 0) {
        binop_with_scalar_tile_init();
        add_unary_tile(0, root_bits);
    }
    sqrt_tile_init();
    sqrt_tile(0);
    unary_max_tile_init();
    unary_max_tile(0, eps_bits);
    ttggml_recip::init();
    ttggml_recip::tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inv);
    tile_regs_release();
    cb_push_back(cb_inv, 1);
#ifndef GDN_DEST_CHAIN
    cb_pop_front(cb_sum, 1);
#endif
    cb_wait_front(cb_inv, 1);
    cb_reserve_back(normed, k_blocks);
    for (uint32_t b = 0; b < k_blocks; ++b) {
        tile_regs_acquire();
        copy_from(raw, b, 0);
        copy_from(cb_inv, 0, 1);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, normed);
        tile_regs_release();
    }
    cb_push_back(normed, k_blocks);
    cb_pop_front(cb_inv, 1);
    cb_pop_front(raw, k_blocks);
}

#ifdef GDN_LAYER
// The head's gates: decay = exp(softplus(alpha + dt_bias) A) and beta = sigmoid(b), from the reader's cb_gates.
void head_gates() {
    cb_wait_front(cb_gates, 4);
    cb_reserve_back(cb_decay, 1);
    tile_regs_acquire();
    copy_from(cb_gates, gate_alpha, 0);
    copy_from(cb_gates, gate_dt, 1);
    add_binary_tile_init();
    lean::add<lean::col, lean::all_rows>(0, 1, 0);          // x = alpha + dt_bias
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(0, 1);
    unary_min_tile_init();
    unary_min_tile(0, softplus_threshold);
    exp_tile_init();
    lean::exp<lean::col, lean::all_rows>(0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, one);
    log_tile_init();
    log_tile(0);                       // log(1 + exp(min(x, 20)))
    binop_with_scalar_tile_init();
    sub_unary_tile(1, softplus_threshold);
    relu_tile_init();
    relu_tile(1);
    add_binary_tile_init();
    lean::add<lean::col, lean::all_rows>(0, 1, 0);          // + max(x - 20, 0)
    copy_from(cb_gates, gate_a, 1);
    mul_binary_tile_init();
    lean::mul<lean::col, lean::all_rows>(0, 1, 0);          // g
    exp_tile_init();
    lean::exp<lean::col, lean::all_rows>(0);
#ifdef GDN_UNIT_FUSED
    MATH((unit_fused::spread_column(0)));                    // the decay in every element (the unit passes read any)
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_decay);
    tile_regs_release();
    cb_push_back(cb_decay, 1);
    cb_reserve_back(cb_beta, 1);
    tile_regs_acquire();
    copy_from(cb_gates, gate_b, 0);
    sigmoid_tile_init();
    lean::sigmoid<lean::col, lean::all_rows>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_beta);
    tile_regs_release();
    cb_push_back(cb_beta, 1);
    cb_pop_front(cb_gates, 4);
}
#endif

// The head's tiles, kept while its units last.
template <uint32_t k_blocks>
void release_head() {
    cb_pop_front(cb_qn, k_blocks);
    cb_pop_front(cb_kn, k_blocks);
    cb_pop_front(cb_decay, GDN_G_TILES(k_blocks));
    cb_pop_front(cb_beta, 1);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t k_blocks = get_named_compile_time_arg_val("head_width") / 32;
    constexpr uint32_t q_eps = get_named_compile_time_arg_val("q_eps");
    constexpr uint32_t k_eps = get_named_compile_time_arg_val("k_eps");
    constexpr uint32_t q_root_eps = get_named_compile_time_arg_val("q_root_eps");
    constexpr uint32_t k_root_eps = get_named_compile_time_arg_val("k_root_eps");
    constexpr uint32_t scale = get_named_compile_time_arg_val("scale");
    const uint32_t unit_first = get_arg_val<uint32_t>(0);
    const uint32_t unit_last = get_arg_val<uint32_t>(1);
    [[maybe_unused]] constexpr uint32_t g_tiles = GDN_G_TILES(k_blocks);

    compute_kernel_hw_startup(cb_state, cb_state_out);
#ifdef GDN_DEST_CHAIN
    copy_init(cb_state);
#endif
#ifdef GDN_LAYER
    constexpr uint32_t norm_eps = get_named_compile_time_arg_val("norm_eps");
    constexpr uint32_t inv_width = get_named_compile_time_arg_val("inv_width");
    constexpr bool sigmoid_gate = get_named_compile_time_arg_val("output_gate") == 1;
    uint32_t outputs = 0;   // the output columns kept in cb_o
#endif

#ifdef GDN_LOOP
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    const uint32_t write_mask = get_arg_val<uint32_t>(2);
    for (uint32_t token = 0; token < tokens; ++token) {
    outputs = 0;
    const uint32_t cb_in = token == 0 ? cb_state : cb_carry;
    const bool carry = token + 1 < tokens, out = ((write_mask >> token) & 1) != 0;
#else
    constexpr uint32_t cb_in = cb_state;
    constexpr bool out = true;
#endif
    uint32_t head = none;
    for (uint32_t unit = unit_first; unit < unit_last; ++unit) {
        if (unit / k_blocks != head) {
            if (head != none) {
                release_head<k_blocks>();
            }
            head = unit / k_blocks;
#ifdef GDN_LAYER
            cb_wait_front(cb_qk_taps, 2 * k_blocks);
            cb_wait_front(cb_qk_kernel, 2 * k_blocks);
            cb_reserve_back(cb_q_raw, k_blocks);
            for (uint32_t b = 0; b < k_blocks; ++b) {
                conv_silu<ReduceDim::REDUCE_COL>(cb_qk_taps, cb_qk_kernel, b, cb_q_raw);
            }
            cb_push_back(cb_q_raw, k_blocks);
            cb_reserve_back(cb_k_raw, k_blocks);
            for (uint32_t b = 0; b < k_blocks; ++b) {
                conv_silu<ReduceDim::REDUCE_COL>(cb_qk_taps, cb_qk_kernel, k_blocks + b, cb_k_raw);
            }
            cb_push_back(cb_k_raw, k_blocks);
            cb_pop_front(cb_qk_taps, 2 * k_blocks);
            cb_pop_front(cb_qk_kernel, 2 * k_blocks);
#endif
            l2_normalize<k_blocks>(cb_q_raw, cb_qn, q_eps, q_root_eps);
            l2_normalize<k_blocks>(cb_k_raw, cb_kn, k_eps, k_root_eps);
#ifndef GDN_LAYER
            // decay = exp(g): a column (the head's g in every row), or with the per-key-column gate (GDN_KDA) a row per k block
            cb_wait_front(cb_g, g_tiles);
            cb_reserve_back(cb_decay, g_tiles);
            for (uint32_t b = 0; b < g_tiles; ++b) {
                tile_regs_acquire();
                copy_from(cb_g, b, 0);
                exp_tile_init();
                exp_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_decay);
                tile_regs_release();
            }
            cb_push_back(cb_decay, g_tiles);
            cb_pop_front(cb_g, g_tiles);
#else
            head_gates();
#endif
            cb_wait_front(cb_qn, k_blocks);
            cb_wait_front(cb_kn, k_blocks);
            cb_wait_front(cb_decay, GDN_G_TILES(k_blocks));
            cb_wait_front(cb_beta, 1);
        }

#ifdef GDN_LAYER
        cb_wait_front(cb_v_taps, 1);
        cb_wait_front(cb_v_kernel, 1);
        cb_reserve_back(cb_v, 1);
        conv_silu<ReduceDim::REDUCE_ROW>(cb_v_taps, cb_v_kernel, 0, cb_v);
        cb_push_back(cb_v, 1);
        cb_pop_front(cb_v_taps, 1);
        cb_pop_front(cb_v_kernel, 1);
#endif

#ifdef GDN_UNIT_FUSED
        // delta = (v - sum_b (S_b decay) kn_b) beta in one section by the fused passes, then the delta tile for the updates
        cb_wait_front(cb_in, k_blocks);
        cb_wait_front(cb_v, 1);
        cb_reserve_back(cb_delta, 1);
        tile_regs_acquire();
        copy_from(cb_decay, 0, 3);
        for (uint32_t b = 0; b < k_blocks; ++b) {
            copy_from(cb_in, b, 1);
            copy_from(cb_kn, b, 2);
            MATH((unit_fused::delta_pass(b == 0)));
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
        copy_from(cb_v, 0, 1);
        sub_binary_tile_init();
        sub_binary_tile(1, 0, 0);
        copy_from(cb_beta, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        MATH((unit_fused::delta_tile(2)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(2, cb_delta);
        tile_regs_release();
        cb_push_back(cb_delta, 1);
        cb_pop_front(cb_v, 1);
#elif defined(GDN_DEST_CHAIN)
        // delta = (v - sum_b S_b exp(g) kn_b) beta in one section, decay held in DEST 3; the input state stays for the update
        cb_wait_front(cb_in, k_blocks);
        cb_wait_front(cb_v, 1);
        cb_reserve_back(cb_delta, 1);
        tile_regs_acquire();
        copy_from(cb_decay, 0, 3);
        for (uint32_t b = 0; b < k_blocks; ++b) {
            const uint32_t d = b == 0 ? 0 : 1;
            copy_from(cb_in, b, d);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(d, 3);          // Sd = S exp(g)
            copy_from(cb_kn, b, 2);
            sfpu_mul_bcast_row_init();
            sfpu_mul_bcast_row(d, 2);          // P = Sd kn
            if (b != 0) {
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
        copy_from(cb_v, 0, 1);
        sub_binary_tile_init();
        sub_binary_tile(1, 0, 0);
        copy_from(cb_beta, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_delta);
        tile_regs_release();
        cb_push_back(cb_delta, 1);
        cb_pop_front(cb_v, 1);
#else
        // The decayed state and its products with kn.
        cb_wait_front(cb_in, k_blocks);
        cb_reserve_back(cb_decayed, k_blocks);
        for (uint32_t b = 0; b < k_blocks; ++b) {
            cb_reserve_back(cb_terms, 1);
            tile_regs_acquire();
            copy_from(cb_in, b, 0);
#ifdef GDN_KDA
            copy_from(cb_decay, b, 1);
            sfpu_mul_bcast_row_init();
            sfpu_mul_bcast_row(0, 1);          // Sd = S diag(exp(g_b)): the state is value-major, k along the row
#else
            copy_from(cb_decay, 0, 1);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);          // Sd = S exp(g)
#endif
            copy_from(cb_kn, b, 2);
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            sfpu_mul_bcast_row_init();
            sfpu_mul_bcast_row(1, 2);          // P = Sd kn
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_decayed);
            pack_tile(1, cb_terms);
            tile_regs_release();
            cb_push_back(cb_terms, 1);
        }
        cb_push_back(cb_decayed, k_blocks);
        cb_pop_front(cb_in, k_blocks);

        // delta = (v - Sd kn) beta
        sum_rows<k_blocks>();
        cb_wait_front(cb_v, 1);
        cb_wait_front(cb_sum, 1);
        cb_reserve_back(cb_delta, 1);
        tile_regs_acquire();
        copy_from(cb_v, 0, 0);
        copy_from(cb_sum, 0, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        copy_from(cb_beta, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_delta);
        tile_regs_release();
        cb_push_back(cb_delta, 1);
        cb_pop_front(cb_v, 1);
        cb_pop_front(cb_sum, 1);
#endif

        // The new state, to the writer, and its products with qn.
        cb_wait_front(cb_delta, 1);
#ifdef GDN_UNIT_FUSED
        for (uint32_t b = 0; b < k_blocks; ++b) {
            if (out) {
                cb_reserve_back(cb_state_out, 1);
            }
            cb_reserve_back(cb_terms, 1);
            tile_regs_acquire();
            copy_from(cb_in, b, 0);
            copy_from(cb_kn, b, 1);
            copy_from(cb_qn, b, 2);
            copy_from(cb_delta, 0, 3);
            MATH((unit_fused::update_pass()));
            tile_regs_commit();
            tile_regs_wait();
            if (out) {
                pack_tile(0, cb_state_out);
            }
            pack_tile(1, cb_terms);
            tile_regs_release();
            if (out) {
                cb_push_back(cb_state_out, 1);
            }
            cb_push_back(cb_terms, 1);
        }
#else
#ifndef GDN_DEST_CHAIN
        cb_wait_front(cb_decayed, k_blocks);
#endif
        for (uint32_t b = 0; b < k_blocks; ++b) {
            if (out) {
                cb_reserve_back(cb_state_out, 1);
            }
#ifdef GDN_LOOP
            if (carry) {
                cb_reserve_back(cb_carry, 1);
            }
#endif
            cb_reserve_back(cb_terms, 1);
            tile_regs_acquire();
            fill_tile_init();
            fill_tile(1, 1.0f);
            copy_from(cb_kn, b, 2);
            sfpu_mul_bcast_row_init();
            sfpu_mul_bcast_row(1, 2);          // kn in every row
            copy_from(cb_delta, 0, 2);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(1, 2);          // delta kn
#ifdef GDN_DEST_CHAIN
            copy_from(cb_in, b, 0);
            copy_from(cb_decay, 0, 2);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(0, 2);          // Sd = S exp(g), as in the delta's section
#else
            copy_from(cb_decayed, b, 0);
#endif
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);          // S' = Sd + delta kn
            copy_from(cb_qn, b, 2);
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            sfpu_mul_bcast_row_init();
            sfpu_mul_bcast_row(1, 2);          // P = S' qn
            tile_regs_commit();
            tile_regs_wait();
            if (out) {
                pack_tile(0, cb_state_out);
            }
#ifdef GDN_LOOP
            if (carry) {
                pack_tile(0, cb_carry);
            }
#endif
            pack_tile(1, cb_terms);
            tile_regs_release();
            if (out) {
                cb_push_back(cb_state_out, 1);
            }
#ifdef GDN_LOOP
            if (carry) {
                cb_push_back(cb_carry, 1);
            }
#endif
            cb_push_back(cb_terms, 1);
        }
#endif
#ifdef GDN_DEST_CHAIN
        cb_pop_front(cb_in, k_blocks);
#else
        cb_pop_front(cb_decayed, k_blocks);
#endif
        cb_pop_front(cb_delta, 1);

        // o = (S' qn) / sqrt(S), the CPU kernel's scale after the sum; the layer keeps it for the output gate
#ifndef GDN_LAYER
        constexpr uint32_t cb_unit_out = cb_out;
#else
        constexpr uint32_t cb_unit_out = cb_o;
#endif
#ifdef GDN_DEST_CHAIN
        cb_wait_front(cb_terms, k_blocks);
        cb_reserve_back(cb_unit_out, 1);
        tile_regs_acquire();
        sum_terms_in_dest<k_blocks>();
#else
        sum_rows<k_blocks>();
        cb_wait_front(cb_sum, 1);
        cb_reserve_back(cb_unit_out, 1);
        tile_regs_acquire();
        copy_from(cb_sum, 0, 0);
#endif
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_unit_out);
        tile_regs_release();
        cb_push_back(cb_unit_out, 1);
#ifdef GDN_DEST_CHAIN
        cb_pop_front(cb_terms, k_blocks);
#else
        cb_pop_front(cb_sum, 1);
#endif
#ifdef GDN_LAYER
        // after the head's last unit here: the sum of o^2 over its units here, column 0 summed into (0, 0)
        ++outputs;
        if (unit + 1 == unit_last || (unit + 1) / k_blocks != head) {
            const uint32_t here = unit + 1 - (head * k_blocks > unit_first ? head * k_blocks : unit_first);
            cb_wait_front(cb_o, outputs);
            cb_reserve_back(cb_partial, 1);
            tile_regs_acquire();
            copy_from(cb_o, outputs - here, 0);
            square_tile_init();
            lean::square<lean::col, lean::all_rows>(0);
            for (uint32_t i = outputs - here + 1; i < outputs; ++i) {
                copy_from(cb_o, i, 1);
                square_tile_init();
                lean::square<lean::col, lean::all_rows>(1);
                add_binary_tile_init();
                lean::add<lean::col, lean::all_rows>(0, 1, 0);
            }
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_partial);
            tile_regs_release();
            cb_push_back(cb_partial, 1);
        }
#endif
    }
    if (head != none) {
        release_head<k_blocks>();
    }
#ifdef GDN_LEAN_TAIL
    // gate(z) and w of every unit here while the heads' sums are exchanged (the reader pushed z and w ahead of them):
    // gate(z) then w, two tiles a unit in cb_gated (the same values the gate below took from cb_z and cb_w).
    for (uint32_t i = 0; i < outputs; ++i) {
        cb_wait_front(cb_z, 1);
        cb_wait_front(cb_w, 1);
        cb_reserve_back(cb_gated, 2);
        tile_regs_acquire();
        copy_from(cb_z, 0, 1);
        if constexpr (sigmoid_gate) {
            sigmoid_tile_init();
            lean::sigmoid<lean::col, lean::all_rows>(1);
        } else {
            silu_tile_init();
            lean::silu<lean::col, lean::all_rows>(1);
        }
        copy_from(cb_w, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, cb_gated);
        pack_tile(0, cb_gated);
        tile_regs_release();
        cb_push_back(cb_gated, 2);
        cb_pop_front(cb_z, 1);
        cb_pop_front(cb_w, 1);
    }
#endif
#ifdef GDN_LAYER
    // The output gate per head, once the reader has every core's sum: scale = 1 / sqrt(sum / S + eps), then per unit
    // o scale w gate(z).
    uint32_t first = 0;
    for (uint32_t h = unit_first / k_blocks; h <= (unit_last - 1) / k_blocks; ++h) {
        cb_wait_front(cb_total, 1);
        cb_reserve_back(cb_scale, 1);
        tile_regs_acquire();
        copy_from(cb_total, 0, 0);
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
        binop_with_scalar_tile_init();
        scalar::mul<scalar::tail>(0, inv_width);
        scalar::add<scalar::tail>(0, norm_eps);
        sqrt_tile_init();
        scalar::sqrt<scalar::tail>(0);
        ttggml_recip::init();
        scalar::recip<scalar::tail>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_scale);
        tile_regs_release();
        cb_push_back(cb_scale, 1);
        cb_pop_front(cb_total, 1);
        cb_wait_front(cb_scale, 1);
        const uint32_t units_here = ((h + 1) * k_blocks < unit_last ? (h + 1) * k_blocks : unit_last) -
                                    (h * k_blocks > unit_first ? h * k_blocks : unit_first);
#ifdef GDN_LEAN_TAIL
        cb_wait_front(cb_gated, 2 * (first + units_here));
#endif
        for (uint32_t i = 0; i < units_here; ++i) {
#ifndef GDN_LEAN_TAIL
            cb_wait_front(cb_z, 1);
            cb_wait_front(cb_w, 1);
#endif
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
            copy_from(cb_o, first + i, 0);
            copy_from(cb_scale, 0, 1);
            sfpu_mul_bcast_row_init();
            sfpu_mul_bcast_row(0, 1);          // o scale
#ifdef GDN_LEAN_TAIL
            copy_from(cb_gated, 2 * (first + i) + 1, 1);
#else
            copy_from(cb_w, 0, 1);
#endif
            mul_binary_tile_init();
            lean::mul<lean::col, lean::all_rows>(0, 1, 0);          // w
#ifdef GDN_LEAN_TAIL
            copy_from(cb_gated, 2 * (first + i), 1);
#else
            copy_from(cb_z, 0, 1);
            if constexpr (sigmoid_gate) {
                sigmoid_tile_init();
                lean::sigmoid<lean::col, lean::all_rows>(1);
            } else {
                silu_tile_init();
                lean::silu<lean::col, lean::all_rows>(1);
            }
#endif
            mul_binary_tile_init();
            lean::mul<lean::col, lean::all_rows>(0, 1, 0);          // gate(z)
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
#ifndef GDN_LEAN_TAIL
            cb_pop_front(cb_z, 1);
            cb_pop_front(cb_w, 1);
#endif
        }
        cb_pop_front(cb_scale, 1);
        first += units_here;
    }
    cb_pop_front(cb_o, outputs);
#ifdef GDN_LEAN_TAIL
    cb_pop_front(cb_gated, 2 * outputs);
#endif
#endif
#ifdef GDN_LOOP
    }
#endif
}
