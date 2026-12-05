// SPDX-License-Identifier: MIT

#include "api/compute/pack.h"
#include "api/compute/reg_api.h"

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"   // log_tile

#if __has_include("api/compute/transpose_wh.h")
#include "api/compute/transpose_wh.h"
#else
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/transpose.h"
#endif

// transpose_wh.h is gone in newer tt-metal; fall back to compute_kernel_hw_startup + transpose_init.
namespace ttggml_compat {
ALWI void transpose_wh_init(uint32_t icb, uint32_t ocb, uint32_t call_line = __builtin_LINE()) {
#if __has_include("api/compute/transpose_wh.h")
    ckernel::transpose_wh_init(icb, ocb, call_line);
#else
    ckernel::compute_kernel_hw_startup(icb, ocb);
    ckernel::transpose_init(icb, call_line);
#endif
}
}  // namespace ttggml_compat

// On-device SFPU generation of the resident const tiles; [r,c] are tile row/column, cl the real tokens in the chunk.
//   GM_TRI : r >= c (inclusive prefix sum)       GM_MSL: r < cl && c < r (strict lower, causal grams)
//   GM_MLI : r < cl && c <= r (output grams)     GM_IDN: r == c
//   GM_SEL : 1 at [cl-1, 0] (extracts the last real token)
//   GM_NCL : c >= cl (pads stale token columns)  GM_RWM: r < cl (zeros stale rows before transpose)
//   GM_D8 / GM_O8 / GM_O16: same 8-block / same 16-block but other 8-block / other 16-block; they partition the
//   tile and cut the solve's N into its diagonal 8-blocks and the joins between them.
namespace { enum { GM_TRI = 0, GM_MSL, GM_MLI, GM_IDN, GM_SEL, GM_NCL, GM_RWM, GM_D8, GM_O8, GM_O16 }; }
#ifdef TRISC_MATH
namespace {
using namespace sfpi;
// logical right shift of a non-negative vInt (sfpi's vInt >> is Blackhole-only)
inline vInt shr(vInt x, unsigned n) { return as<vInt>(as<vUInt>(x) >> n); }
// Fills DST tile 0 with the const pattern `which` (GM_*) for a chunk of `cl` real tokens. Runs on the SFPU only; the
// dst_reg[] writes sit in the LLK's SFPU bracket (Wormhole selects address modifiers 4..7 around them).
// vConstTileId bit arithmetic recovers the logical [r,c] of each of the 32 sub-rows.
inline void wkv7_gen_const(int which, int cl) {
    _llk_math_eltwise_sfpu_start_(0);
    for (int k = 0; k < 32; k++) {
        const int col_base = ((k >> 3) & 1) * 16 + (k & 1);
        const int row_base = (k >> 4) * 16 + ((k >> 1) & 3) * 4;
        vInt tid = vConstTileId;                       // materialize CReg for shr
        vInt c = (vConstTileId & 15) + col_base;
        vInt r = shr(tid, 4) + row_base;
        vFloat val = 0.0f;
        switch (which) {
            case GM_TRI: v_if (r <= c) { val = 1.0f; } v_endif; break;
            case GM_MSL: v_if (r < cl) { v_if (c < r)     { val = 1.0f; } v_endif; } v_endif; break;
            case GM_MLI: v_if (r < cl) { v_if (c < r + 1) { val = 1.0f; } v_endif; } v_endif; break;
            case GM_IDN: v_if (r == c) { val = 1.0f; } v_endif; break;
            case GM_SEL: v_if (r == cl - 1) { v_if (c == 0) { val = 1.0f; } v_endif; } v_endif; break;
            case GM_NCL: v_if (c >= cl) { val = 1.0f; } v_endif; break;
            case GM_RWM: v_if (r < cl) { val = 1.0f; } v_endif; break;
            case GM_D8:  v_if (shr(r, 3) == shr(c, 3)) { val = 1.0f; } v_endif; break;
            case GM_O8:  v_if (shr(r, 4) == shr(c, 4)) {
                             val = 1.0f; v_if (shr(r, 3) == shr(c, 3)) { val = 0.0f; } v_endif;
                         } v_endif; break;
            case GM_O16: val = 1.0f; v_if (shr(r, 4) == shr(c, 4)) { val = 0.0f; } v_endif; break;
        }
        dst_reg[k] = val;
    }
    _llk_math_eltwise_sfpu_done_();
}
}
#endif

// Too large to inline.
#pragma GCC optimize("Os")

namespace {
// CB index assignments; some slots are shared between phases whose lifetimes do not overlap.
constexpr uint32_t cb_a = 0, cb_w = 1, cb_k = 2, cb_v = 3, cb_r = 4, cb_b = 5;
// Initial recurrent state S0 for the group (NB*NS tiles, [head,S,S]):
constexpr uint32_t cb_state = 6;
// The triangular solve's Float32 CBs: P (the product, then T), M (the powers, then the joins N_o P) and the copy of M a
// squaring reads.
constexpr uint32_t cb_invP = 7, cb_invM = 19, cb_invMsq = 20;
// Omega chain; logw, cumlog, omega and romega are reused by the triangular solve for N and its blocks.
constexpr uint32_t cb_logw = 8, cb_cumlog = 9, cb_omega = 10;
constexpr uint32_t cb_romega = 11, cb_rw = 12, cb_oprev = 13;
// Normalized per-token coefficient tiles (live across several stages):
constexpr uint32_t cb_ahat = 14, cb_btil = 15, cb_out = 16;
constexpr uint32_t cb_ktil = 17, cb_rhat = 18;

constexpr uint32_t cb_ahatT = 8, cb_rhatT = 13;
// Reader -> extract staging CBs:
constexpr uint32_t c_natstage = 21, c_selstage = 22;
// Gram-matrix intermediates and raw scratch:
constexpr uint32_t cb_B = 23, cb_Ka = 24, cb_Mb = 25, cb_Mk = 26, cb_gramraw = 27;
// Resident const tiles share cb_ident (never popped): 0 identity, 1 sel_last, 2 notcol, 3 rowmask, 4 tri (omega prefix
// sum), 5 maskSL, 6 maskLI (causal gram masks), 7 maskD8, 8 maskO8, 9 maskO16 (the solve's blocks).
constexpr uint32_t cb_ident = 28;   // identity [L,L] (resident)
// The consts share the ident CB, which frees CB indices for the solve's Float32 CBs.
constexpr uint32_t cb_sel_last = cb_ident, SELLAST = 1;
// notcol pads w on a partial last chunk (cl < 32) so log/recip stay finite; rowmask zeros stale rows before the
// transpose. Both are neutral when cl == 32.
constexpr uint32_t cb_notcol = cb_ident, NOTCOL = 2;
constexpr uint32_t cb_rowmask = cb_ident, ROWM = 3;
constexpr uint32_t cb_tri = cb_ident, TRI = 4;
constexpr uint32_t MASKSL = 5, MASKLI = 6, MASKD8 = 7, MASKO8 = 8, MASKO16 = 9, NCONST = 10;
// Last column (token cl-1) of omega, [S,1] per instance: the decay factor at the chunk boundary.
constexpr uint32_t cb_omega_last = 30;
// SA [S,L]: S0*Ahat + V*Ka^T, parked from the SA stage until Out and the final state consume it.
constexpr uint32_t cb_SA = 31;
// On-chip Sfinal carry between consecutive chunks when L > 32 (NC > 1), so chunks exchange state without DRAM.
constexpr uint32_t cb_carry = 29;
}

// SA is computed into scratch cb_rw and consumed by Out; a copy is parked in cb_SA because the final state needs it later.

namespace ttggml {

// Produces n tiles into cb_dst: runs `init()` once, then processes tiles in groups of up to 4 per DST acquire
// (body(dstIdx, tileIdx) fills one DST slot), packs them, and waits for `held + pad` tiles to be visible.
// `pad > n` reserves extra slots so a mixed-width CB's write pointer stays aligned to the widest later read (NT-wide
// reads in SA/Out), which would otherwise straddle fifo_limit into the neighbouring CB. The pad slots are never read.
template <typename Init, typename Body>
inline void gen_tiles(uint32_t cb_dst, uint32_t n, Init init, Body body,
                      uint32_t held = 0, uint32_t pad = 0) {
    uint32_t pn = pad < n ? n : pad;
    cb_reserve_back(cb_dst, pn);
    init();
    for (uint32_t b = 0; b < n; b += 4) {
        uint32_t c = (n - b) < 4 ? (n - b) : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < c; i++) body(i, b + i);
        tile_regs_commit(); tile_regs_wait();
        for (uint32_t i = 0; i < c; i++) pack_tile(i, cb_dst, b + i);
        tile_regs_release();
    }
    cb_push_back(cb_dst, pn);
    cb_wait_front(cb_dst, held + pn);
}

// n-tile wrappers over gen_tiles; `held` and `pad` as there.
inline void copy(uint32_t dst, uint32_t in, uint32_t n, uint32_t held = 0, uint32_t pad = 0) {
    gen_tiles(dst, n, [&]{ copy_init(in); },
        [&](uint32_t d, uint32_t t){ copy_tile(in, t, d); }, held, pad);
}
inline void add(uint32_t dst, uint32_t x, uint32_t y, uint32_t n, uint32_t held = 0) {
    gen_tiles(dst, n, [&]{ add_init(x, y); },
        [&](uint32_t d, uint32_t t){ add_tiles(x, y, t, t, d); }, held);
}
inline void mul(uint32_t dst, uint32_t x, uint32_t y, uint32_t n, uint32_t held = 0) {
    gen_tiles(dst, n, [&]{ mul_init(x, y); },
        [&](uint32_t d, uint32_t t){ mul_tiles(x, y, t, t, d); }, held);
}
inline void transpose(uint32_t dst, uint32_t in, uint32_t n, uint32_t held = 0, uint32_t pad = 0) {
    gen_tiles(dst, n, [&]{ ttggml_compat::transpose_wh_init(in, dst); },
        [&](uint32_t d, uint32_t t){ transpose_tile(in, t, d); }, held, pad);
}

// dst[t] = a0[0] + y[t]: a software loop that pins the left operand to tile 0 (not the hardware broadcast); forms I + N
// from the identity tile.
inline void add_bc0(uint32_t dst, uint32_t a0, uint32_t y, uint32_t n, uint32_t held = 0, uint32_t pad = 0) {
    gen_tiles(dst, n, [&]{ add_init(a0, y); },
        [&](uint32_t d, uint32_t t){ add_tiles(a0, y, 0, t, d); }, held, pad);
}
// dst[base+t] = x[base+t] * col[:,0] with the hardware column broadcast, col a [S,1] tile per instance at base+t.
inline void mul_bcast(uint32_t dst, uint32_t x, uint32_t col, uint32_t n,
                      uint32_t base, uint32_t held = 0) {
    gen_tiles(dst, n, [&]{ mul_bcast_cols_init(x, col); },
        [&](uint32_t d, uint32_t t){ mul_tiles_bcast_cols(x, col, base + t, base + t, d); }, held);
}

// Two-phase SFPU unary: copy the group's tiles into DST, then apply `op` in place, then pack. copy_tile and the SFPU
// op need different math configurations, so all copies run under copy_init and op_init reconfigures once per group.
template <typename InitOp, typename Op>
inline void sfpu(uint32_t dst, uint32_t in, uint32_t n, InitOp op_init, Op op,
                 uint32_t held = 0) {
    cb_reserve_back(dst, n);
    for (uint32_t b = 0; b < n; b += 4) {
        uint32_t c = (n - b) < 4 ? (n - b) : 4;
        tile_regs_acquire();
        copy_init(in);
        for (uint32_t i = 0; i < c; i++) copy_tile(in, b + i, i);
        op_init();
        for (uint32_t i = 0; i < c; i++) op(i);
        tile_regs_commit(); tile_regs_wait();
        for (uint32_t i = 0; i < c; i++) pack_tile(i, dst, b + i);
        tile_regs_release();
    }
    cb_push_back(dst, n);
    cb_wait_front(dst, held + n);
}

}  // namespace ttggml

void kernel_main() {
    // Args: St = tiles per head dimension (S/32); IC = instances (G*H); L = chunk length in tokens (<= 32); Ht is unused
    // here (kept for the reader's ABI).
    uint32_t St = get_arg_val<uint32_t>(0);
    uint32_t IC = get_arg_val<uint32_t>(1);
    uint32_t L  = get_arg_val<uint32_t>(2);
    uint32_t Ht = get_arg_val<uint32_t>(3);
    // tiles in one head's [S,S] state
    const uint32_t NS = St * St;
    // streamed [S,L] input tiles per head
    const uint32_t nin = L * St;   // streamed input tiles/head = one head's row-tile (Ht-agnostic)
    // NC chunks of up to 32 tokens per instance; [inst_lo, inst_hi) is this core's SPMD slice of the IC instances.
    uint32_t NC = get_arg_val<uint32_t>(4);   // number of 32-token chunks (group-carry)
    uint32_t inst_lo = get_arg_val<uint32_t>(5);   // SPMD: this core's instance slice
    uint32_t inst_hi = get_arg_val<uint32_t>(6);   // (defaults 0..IC for single core)
    (void)Ht;

    // gram: dst[g] = ident[mask] * (at[g] @ y[g]) with the contraction over St tiles; `at` is a transposed coefficient
    // matrix, `y` the matching [S,L] matrix, `mask` the cb_ident slot (MASKSL: causal, strictly earlier tokens; MASKLI).
    auto gram = [&](uint32_t at, uint32_t y, uint32_t mask, uint32_t dst, uint32_t nbi) {
        ttggml::gen_tiles(cb_gramraw, nbi, [&]{ matmul_init(at, y); },
            [&](uint32_t d, uint32_t o){ for (uint32_t kt = 0; kt < St; kt++)
                matmul_tiles(at, y, o*St + kt, o*St + kt, d); });
        ttggml::gen_tiles(dst, nbi, [&]{ mul_init(cb_gramraw, cb_ident); },
            [&](uint32_t d, uint32_t o){ mul_tiles(cb_gramraw, cb_ident, o, mask, d); });
        cb_pop_front(cb_gramraw, nbi);
    };
    // mmstate: dst[g*St + it] = sum_jt s[g*NS + it*St + jt] @ x[g*St + jt] ([S,S] state block times an [S,L] matrix).
    auto mmstate = [&](uint32_t s, uint32_t x, uint32_t dst, uint32_t nbi) {
        ttggml::gen_tiles(dst, nbi*St, [&]{ matmul_init(s, x); },
            [&](uint32_t d, uint32_t o){ uint32_t g = o/St, it = o%St;
                for (uint32_t jt = 0; jt < St; jt++)
                    matmul_tiles(s, x, g*NS + it*St + jt, g*St + jt, d); });
    };
    // mmcolt: dst[g*St + it] = x[g*St + it] @ C[g] for one [L,L] tile per instance. tr=1 sets the B-transpose flag of
    // matmul_init (X @ C^T without a transpose pass); do not mix tr=0 and tr=1 within one acquire group.
    auto mmcolt = [&](uint32_t x, uint32_t col, uint32_t dst, uint32_t nbi, uint32_t tr = 0) {
        ttggml::gen_tiles(dst, nbi*St, [&]{ matmul_init(x, col, tr); },
            [&](uint32_t d, uint32_t o){ uint32_t g = o/St, it = o%St;
                matmul_tiles(x, col, g*St + it, g, d); });
    };
    // P <- P (I + M) = P + P @ M for nbi instances: DST is seeded with P and the matmul accumulates on top, so I + M is
    // never formed. The new P is queued behind the old one, which is popped. SrcA/SrcB must be configured for Float32 CBs.
    auto p_times_i_plus_m = [&](uint32_t nbi) {
        cb_reserve_back(cb_invP, nbi);
        tile_regs_acquire();
        copy_init(cb_invP);
        for (uint32_t g = 0; g < nbi; g++) copy_tile(cb_invP, g, g);
        matmul_init(cb_invP, cb_invM, 0);
        for (uint32_t g = 0; g < nbi; g++) matmul_tiles(cb_invP, cb_invM, g, g, g);
        tile_regs_commit(); tile_regs_wait();
        for (uint32_t g = 0; g < nbi; g++) pack_tile(g, cb_invP, g);
        tile_regs_release();
        cb_push_back(cb_invP, nbi); cb_wait_front(cb_invP, 2 * nbi);
        cb_pop_front(cb_invP, nbi);
    };
    // P <- P (I + N_o P): P = (I - A)^{-1} becomes (I - A - N_o)^{-1}, N_o linking P's diagonal blocks pairwise
    // (N_o P N_o = 0). M = N_o P (N_o a BF16 CB pushed NT-padded), then the product step; N_o and M are popped.
    auto join_blocks = [&](uint32_t no, uint32_t nbi) {
        reconfig_data_format_srcb(no);
        ttggml::gen_tiles(cb_invM, nbi, [&]{ matmul_init(no, cb_invP); },
            [&](uint32_t d, uint32_t g){ matmul_tiles(no, cb_invP, g, g, d); });
        cb_pop_front(no, nbi * St);
        reconfig_data_format_srcb(cb_invP);
        p_times_i_plus_m(nbi);
        cb_pop_front(cb_invM, nbi);
    };

    compute_kernel_hw_startup(cb_w, cb_out);
    copy_init(cb_w);
    // wkv7_gen_const is raw sfpi and the init above writes no SFPU state: reset the control register and ADDR_MOD_7.
    MATH((llk_math_sfpu_init_once()));

    auto gc = [&](int which, uint32_t cb, uint32_t slot) {
        tile_regs_acquire();
        MATH(wkv7_gen_const(which, (int)L));
        tile_regs_commit(); tile_regs_wait();
        pack_tile(0, cb, slot);
        tile_regs_release();
    };
    cb_reserve_back(cb_ident, NCONST);
    gc(GM_IDN, cb_ident, 0); gc(GM_SEL, cb_ident, SELLAST); gc(GM_NCL, cb_ident, NOTCOL); gc(GM_RWM, cb_ident, ROWM);
    gc(GM_TRI, cb_ident, TRI); gc(GM_MSL, cb_ident, MASKSL); gc(GM_MLI, cb_ident, MASKLI);
    gc(GM_D8, cb_ident, MASKD8); gc(GM_O8, cb_ident, MASKO8); gc(GM_O16, cb_ident, MASKO16);
    cb_push_back(cb_ident, NCONST);
    cb_wait_front(cb_ident, NCONST);   // resident global constants

    // NB = 2 instances per group; NB = 1 hits a bug in the chunked recurrence path, do not reduce it.
    constexpr uint32_t NB = 2;
    const uint32_t inst_first = inst_lo, inst_last = inst_hi;
    for (uint32_t inst0 = inst_first; inst0 < inst_last; inst0 += NB) {
        uint32_t nb = (IC - inst0) < NB ? (IC - inst0) : NB;
        uint32_t NT = nb * St;

        // Chunk loop (NC == 1 when L <= 32): the first chunk seeds cb_state from the reader's S0, later ones from cb_carry;
        // all but the last stash S_final into cb_carry instead of emitting it.
        for (uint32_t cc = 0; cc < NC; cc++) {
            const bool first = (cc == 0), last = (cc + 1 == NC);

        for (uint32_t inp = 0; inp < 6; inp++) cb_reserve_back(cb_a + inp, NT);
        if (first) cb_reserve_back(cb_state, nb * NS);
        // Stage inputs instance-major: per instance, 6 inputs of St [token,dim] tiles, then (chunk 0) its NS state tiles.
        for (uint32_t g = 0; g < nb; g++) {
            for (uint32_t inp = 0; inp < 6; inp++) {
                cb_wait_front(c_natstage, St);
                for (uint32_t st = 0; st < St; st++) {
                    uint32_t xsrc = c_natstage, xidx = st;
                    // Zero stale rows (token >= cl) with cb_rowmask before the transpose; cb_logw is scratch.
                    cb_reserve_back(cb_logw, 1);
                    mul_init(c_natstage, cb_rowmask);
                    tile_regs_acquire();
                    mul_tiles(c_natstage, cb_rowmask, st, ROWM, 0);
                    tile_regs_commit(); tile_regs_wait();
                    pack_tile(0, cb_logw, 0);
                    tile_regs_release();
                    cb_push_back(cb_logw, 1); cb_wait_front(cb_logw, 1);
                    xsrc = cb_logw; xidx = 0;
                    ttggml_compat::transpose_wh_init(xsrc, cb_a + inp);
                    tile_regs_acquire();
                    transpose_tile(xsrc, xidx, 0);
                    tile_regs_commit(); tile_regs_wait();
                    pack_tile(0, cb_a + inp, g * St + st);
                    tile_regs_release();
                    cb_pop_front(cb_logw, 1);
                }
                cb_pop_front(c_natstage, St);
            }
            if (first) {
                cb_wait_front(c_natstage, NS);
                copy_init(c_natstage);
                tile_regs_acquire();
                for (uint32_t t = 0; t < NS; t++) copy_tile(c_natstage, t, t);
                tile_regs_commit(); tile_regs_wait();
                for (uint32_t t = 0; t < NS; t++) pack_tile(t, cb_state, g * NS + t);
                tile_regs_release();
                cb_pop_front(c_natstage, NS);
            }
        }
        for (uint32_t inp = 0; inp < 6; inp++) cb_push_back(cb_a + inp, NT);
        if (first) cb_push_back(cb_state, nb * NS);
        else {
            // Later chunks start from the Sfinal stashed in cb_carry.
            cb_wait_front(cb_carry, nb * NS);
            ttggml::copy(cb_state, cb_carry, nb * NS);
            cb_pop_front(cb_carry, nb * NS);
        }

        cb_wait_front(cb_state, nb * NS);
        cb_wait_front(cb_a, NT); cb_wait_front(cb_w, NT); cb_wait_front(cb_k, NT);
        cb_wait_front(cb_v, NT); cb_wait_front(cb_r, NT); cb_wait_front(cb_b, NT);

        // Per-token decay: omega = exp(logw @ TriIncl), the cumulative product of w along the token axis as a log-space
        // prefix sum. wclamp = clamp(w [+ notcol], WMIN, WMAX) goes to cb_cumlog (scratch, reused by the triangular solve
        // later). notcol turns padded columns (w = 0) into 1 so log/recip stay finite. WMIN keeps omega = prod(w) >= 0.1^32,
        // representable in bf16; outside [WMIN, WMAX] the clamp computes another recurrence, so the backend takes a node only
        // where the graph bounds w to [0.1, 1] (ggml_metalium_wkv7_refusal); WMIN must match GGML_METALIUM_WKV7_CHUNKED_DECAY_MIN.
        constexpr uint32_t WMIN = 0x3dcccccdu;  // 0.1f
        constexpr uint32_t WMAX = 0x40000000u;  // 2.0f  (admitted w <= 1, so upper is inert)
        ttggml::gen_tiles(cb_cumlog, NT, [&]{ add_init(cb_w, cb_notcol); clamp_tile_init(); },
            [&](uint32_t d, uint32_t t){ add_tiles(cb_w, cb_notcol, t, NOTCOL, d); clamp_tile(d, WMIN, WMAX); });
        // logw = log(wclamp) -> cb_logw, from the same clamped copy as 1/wclamp.
        ttggml::sfpu(cb_logw, cb_cumlog, NT, []{ log_tile_init(); }, [](uint32_t d){ log_tile(d); });
        // omega = exp(logw @ TriIncl): matmul into DST, then exp in place.
        ttggml::gen_tiles(cb_omega, NT, [&]{ matmul_init(cb_logw, cb_tri); exp_tile_init(); },
            [&](uint32_t d, uint32_t t){ matmul_tiles(cb_logw, cb_tri, t, TRI, d); exp_tile(d); });

        // omega_last = omega @ sel_last: column cl-1 of omega as a [S,1] tile per instance.
        ttggml::gen_tiles(cb_omega_last, NT, [&]{ matmul_init(cb_omega, cb_sel_last); },
            [&](uint32_t d, uint32_t t){ matmul_tiles(cb_omega, cb_sel_last, t, SELLAST, d); });

        // romega = 1/omega, rw = 1/wclamp, oprev = omega/w (decay to the previous step), ahat = a*oprev, btil = b*romega,
        // ktil = k*romega, rhat = r*omega.
        ttggml::sfpu(cb_romega, cb_omega, NT, []{ recip_tile_init(); }, [](uint32_t d){ recip_tile(d); });
        ttggml::sfpu(cb_rw, cb_cumlog, NT, []{ recip_tile_init(); }, [](uint32_t d){ recip_tile(d); });
        cb_pop_front(cb_cumlog, NT);   // free scratch for the triangular inverse
        ttggml::mul(cb_oprev, cb_omega, cb_rw, NT);
        ttggml::mul(cb_ahat, cb_a, cb_oprev, NT);
        ttggml::mul(cb_btil, cb_b, cb_romega, NT);
        ttggml::mul(cb_ktil, cb_k, cb_romega, NT);
        ttggml::mul(cb_rhat, cb_r, cb_omega, NT);

        cb_pop_front(cb_logw, NT); cb_pop_front(cb_omega, NT);   // cumlog fused away
        cb_pop_front(cb_romega, NT); cb_pop_front(cb_rw, NT); cb_pop_front(cb_oprev, NT);

        // Causal grams per instance: B = maskSL*(ahatT@btil), Ka = maskSL*(ahatT@ktil), Mb = maskLI*(rhatT@btil),
        // Mk = maskLI*(rhatT@ktil).
        ttggml::transpose(cb_ahatT, cb_ahat, NT);
        ttggml::transpose(cb_rhatT, cb_rhat, NT);
        gram(cb_ahatT, cb_btil, MASKSL, cb_B, nb);
        gram(cb_ahatT, cb_ktil, MASKSL, cb_Ka, nb);
        gram(cb_rhatT, cb_btil, MASKLI, cb_Mb, nb);
        gram(cb_rhatT, cb_ktil, MASKLI, cb_Mk, nb);
        cb_pop_front(cb_ahatT, NT); cb_pop_front(cb_rhatT, NT);

        // Survivors: B (-> solve), Ka (-> SA), Mb, Mk, rhat (-> Out), ahat (-> SA), btil, ktil (-> final state), v and state (all stages).
        cb_pop_front(cb_a, NT); cb_pop_front(cb_w, NT); cb_pop_front(cb_k, NT);
        cb_pop_front(cb_r, NT); cb_pop_front(cb_b, NT);

        // Triangular solve T = (I - N)^{-1}, N = B^T (strictly upper, nilpotent), by 8-token blocks:
        //   N_8 = N * maskD8: T_8 = (I+N_8)(I+N_8^2)(I+N_8^4); T_16 = T_8 (I + N_o8 T_8); T = T_16 (I + N_o16 T_16),
        //   with N_o8 = N * maskO8, N_o16 = N * maskO16.
        // Where keys correlate the powers of N grow far past T, so the products run in the Float32 CBs (operands enter
        // SrcA/SrcB as TF32, truncated); short blocks keep the powers small enough for that.
        // N and its blocks are exact in BF16 and live in the dead omega-chain CBs, pushed NT-padded because later stages read
        // those CBs NT tiles wide (a narrower push would walk past fifo_limit into the neighbouring CB). Only nb tiles are real.
        cb_wait_front(cb_B, nb);
        ttggml::transpose(cb_logw, cb_B, nb, 0, NT);                                    // N -> cb_logw
        cb_pop_front(cb_B, nb);
        auto block_of_n = [&](uint32_t dst, uint32_t mask) {   // dst = N * ident[mask]
            ttggml::gen_tiles(dst, nb, [&]{ mul_init(cb_logw, cb_ident); },
                [&](uint32_t d, uint32_t g){ mul_tiles(cb_logw, cb_ident, g, mask, d); }, 0, NT);
        };
        block_of_n(cb_cumlog, MASKO16);                                                 // N_o16 -> cb_cumlog
        block_of_n(cb_romega, MASKO8);                                                  // N_o8 -> cb_romega
        block_of_n(cb_omega, MASKD8);                                                   // N_8 -> cb_omega
        cb_pop_front(cb_logw, NT);
        pack_reconfig_data_format(cb_invM);
        ttggml::copy(cb_invM, cb_omega, nb);                                            // M = N_8
        ttggml::add_bc0(cb_invP, cb_ident, cb_omega, nb);                               // P = I + N_8
        cb_pop_front(cb_omega, NT);
        reconfig_data_format(cb_invM, cb_invM);
        // After iteration it: M = N_8^{2^{it+1}}, P = (I+N_8)...(I+N_8^{2^{it+1}}).
        for (uint32_t it = 0; it < 2; it++) {
            ttggml::copy(cb_invMsq, cb_invM, nb);   // matmul does not read one CB as both operands
            ttggml::gen_tiles(cb_invM, nb, [&]{ matmul_init(cb_invM, cb_invMsq); },
                [&](uint32_t d, uint32_t g){ matmul_tiles(cb_invM, cb_invMsq, g, g, d); }, nb);   // M^2 behind M
            cb_pop_front(cb_invMsq, nb); cb_pop_front(cb_invM, nb);
            p_times_i_plus_m(nb);
        }
        cb_pop_front(cb_invM, nb);       // N_8^4, unused
        join_blocks(cb_romega, nb);      // P = T_16
        join_blocks(cb_cumlog, nb);      // P = T
        // Back to the BF16 operands and pack of the later stages.
        reconfig_data_format(cb_ahat, cb_state);
        pack_reconfig_data_format(cb_oprev);

        // SA = (S0@Ahat + V@Ka^T) @ T: the RHS accumulates both terms in one DST pass (B-transpose for the second), then
        // mmcolt applies T (in cb_invP). A copy of SA is parked in cb_SA for the final state.
        cb_reserve_back(cb_oprev, NT);
        for (uint32_t b = 0; b < NT; b += 4) {
            uint32_t c4 = (NT - b) < 4 ? (NT - b) : 4;
            tile_regs_acquire();
            matmul_init(cb_state, cb_ahat, 0);
            for (uint32_t i = 0; i < c4; i++) { uint32_t o = b+i, g = o/St, it = o%St;
                for (uint32_t jt = 0; jt < St; jt++) matmul_tiles(cb_state, cb_ahat, g*NS+it*St+jt, g*St+jt, i); }
            matmul_init(cb_v, cb_Ka, 1);                    // V @ Ka^T (B-transpose), accumulate
            for (uint32_t i = 0; i < c4; i++) { uint32_t o = b+i, g = o/St, it = o%St;
                matmul_tiles(cb_v, cb_Ka, g*St+it, g, i); }
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t i = 0; i < c4; i++) pack_tile(i, cb_oprev, b+i);
            tile_regs_release();
        }
        cb_push_back(cb_oprev, NT); cb_wait_front(cb_oprev, NT);
        reconfig_data_format_srca(cb_invP);             // T (Float32) is in1 -> SrcA; RHS stays BF16 in SrcB
        mmcolt(cb_oprev, cb_invP, cb_rw, nb);           // SA = RHS @ T -> cb_rw (NT)
        reconfig_data_format_srca(cb_oprev);
        cb_pop_front(cb_oprev, NT);
        cb_pop_front(cb_invP, nb);                      // T consumed
        cb_pop_front(cb_Ka, nb); cb_pop_front(cb_ahat, NT);
        ttggml::copy(cb_SA, cb_rw, NT);                 // park SA for final-state

        // OUT = S0@Rhat + SA@Mb^T + V@Mk^T accumulated in one DST pass (B-transpose for the last two) into cb_romega.
        cb_reserve_back(cb_romega, NT);
        for (uint32_t b = 0; b < NT; b += 4) {
            uint32_t c4 = (NT - b) < 4 ? (NT - b) : 4;
            tile_regs_acquire();
            matmul_init(cb_state, cb_rhat, 0);             // S0R = S0 @ Rhat
            for (uint32_t i = 0; i < c4; i++) { uint32_t o = b+i, g = o/St, it = o%St;
                for (uint32_t jt = 0; jt < St; jt++) matmul_tiles(cb_state, cb_rhat, g*NS+it*St+jt, g*St+jt, i); }
            matmul_init(cb_rw, cb_Mb, 1);                  // + SA @ Mb^T
            for (uint32_t i = 0; i < c4; i++) { uint32_t o = b+i, g = o/St, it = o%St;
                matmul_tiles(cb_rw, cb_Mb, g*St+it, g, i); }
            matmul_init(cb_v, cb_Mk, 1);                   // + V @ Mk^T
            for (uint32_t i = 0; i < c4; i++) { uint32_t o = b+i, g = o/St, it = o%St;
                matmul_tiles(cb_v, cb_Mk, g*St+it, g, i); }
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t i = 0; i < c4; i++) pack_tile(i, cb_romega, b+i);
            tile_regs_release();
        }
        cb_push_back(cb_romega, NT); cb_wait_front(cb_romega, NT);
        cb_pop_front(cb_rw, NT);                        // SA done
        cb_pop_front(cb_Mb, nb); cb_pop_front(cb_Mk, nb); cb_pop_front(cb_rhat, NT);

        // Per instance: S_final = SA@bsharp^T + V@ksharp^T + S0 * omega_last, bsharp = btil * omega_last, ksharp = ktil *
        // omega_last (hardware column broadcast). The first two terms accumulate in NS DST tiles (cb_omega); S0 * omega_last
        // uses a row broadcast against omega_last transposed once per chunk into cb_cumlog.
        // cb_out always receives St + NS tiles per instance, even for non-last chunks whose S_final the host ignores, so the
        // FIFO pointer stays uniform across chunk iterations. For a non-last chunk S_final is also packed into cb_carry.
        if (!last) cb_reserve_back(cb_carry, nb * NS);   // stash Sfinal for the next chunk
        // omega_last from [S,1] to [1,S] once per chunk (cb_cumlog is free here).
        ttggml::transpose(cb_cumlog, cb_omega_last, NT);
        for (uint32_t g = 0; g < nb; g++) {
            ttggml::mul_bcast(cb_logw, cb_btil, cb_omega_last, St, g*St);   // bsharp -> cb_logw (St)
            ttggml::mul_bcast(cb_ahat, cb_ktil, cb_omega_last, St, g*St);   // ksharp -> cb_ahat (St)
            cb_reserve_back(cb_omega, NS);
            tile_regs_acquire();
            matmul_init(cb_SA, cb_logw, 1);                  // SAb = SA @ bsharp^T
            for (uint32_t o = 0; o < NS; o++) { uint32_t it = o/St, jt = o%St;
                matmul_tiles(cb_SA, cb_logw, g*St+it, jt, o); }
            matmul_init(cb_v, cb_ahat, 1);                   // + VKsh = V @ ksharp^T
            for (uint32_t o = 0; o < NS; o++) { uint32_t it = o/St, jt = o%St;
                matmul_tiles(cb_v, cb_ahat, g*St+it, jt, o); }
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t o = 0; o < NS; o++) pack_tile(o, cb_omega, o);
            tile_regs_release();
            cb_push_back(cb_omega, NS); cb_wait_front(cb_omega, NS);
            cb_pop_front(cb_logw, St); cb_pop_front(cb_ahat, St);
            ttggml::gen_tiles(cb_rhat, NS, [&]{ mul_bcast_rows_init(cb_state, cb_cumlog); },
                [&](uint32_t d, uint32_t o){ uint32_t it = o/St, jt = o%St;
                    mul_tiles_bcast_rows(cb_state, cb_cumlog, g*NS+it*St+jt, g*St+jt, d); });
            // cb_out per instance: tiles 0..St-1 are the per-token output, St..St+NS-1 the S_final state.
            cb_reserve_back(cb_out, St + NS);
            // Out from [dim,token] to [token,dim]: the writer drops tiles straight into ggml output rows.
            ttggml_compat::transpose_wh_init(cb_romega, cb_out);
            tile_regs_acquire();
            for (uint32_t it = 0; it < St; it++) transpose_tile(cb_romega, g*St+it, it);
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t it = 0; it < St; it++) pack_tile(it, cb_out, it);
            tile_regs_release();
            // S_final = (SAb + VKsh) + term1, packed into cb_out and, unless last, into cb_carry.
            add_init(cb_omega, cb_rhat);
            tile_regs_acquire();
            for (uint32_t t = 0; t < NS; t++) add_tiles(cb_omega, cb_rhat, t, t, t);
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t t = 0; t < NS; t++) pack_tile(t, cb_out, St + t);
            if (!last) { for (uint32_t t = 0; t < NS; t++) pack_tile(t, cb_carry, g * NS + t); }
            tile_regs_release();
            cb_push_back(cb_out, St + NS);
            cb_pop_front(cb_omega, NS); cb_pop_front(cb_rhat, NS);
        }
        if (!last) cb_push_back(cb_carry, nb * NS);   // visible to the next chunk
        cb_pop_front(cb_cumlog, NT);   // omega_last_row consumed
        cb_pop_front(cb_romega, NT);
        cb_pop_front(cb_SA, NT); cb_pop_front(cb_omega_last, NT);
        cb_pop_front(cb_btil, NT); cb_pop_front(cb_ktil, NT);
        cb_pop_front(cb_v, NT); cb_pop_front(cb_state, nb * NS);
        }
    }
}
