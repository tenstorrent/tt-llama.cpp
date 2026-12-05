// SPDX-License-Identifier: MIT

// Compute API of the GGUF weight decoders (ckernel_sfpu_gguf_formats.h): one GGUF weight tile decoded into a Float32
// [K][N] tile in DEST with its scales applied. Blackhole only; needs fp32_dest_acc_en.

#pragma once

#include <cstdint>
#include "api/compute/common.h"

#ifndef GGUF_SFPU_PACK
#define GGUF_SFPU_PACK 0
#endif
// GGUF_SFPU_PACK = 1: the decoders run on the pack thread (TRISC2), the matmul stays on the math thread.
#if GGUF_SFPU_PACK
#define GGUF_SFPU(...) PACK((__VA_ARGS__))
#else
#define GGUF_SFPU(...) MATH((__VA_ARGS__))
#endif

#if (defined(TRISC_MATH) || (defined(TRISC_PACK) && GGUF_SFPU_PACK)) && defined(ARCH_BLACKHOLE)
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "ckernel_sfpu_gguf_formats.h"

namespace ckernel {

// The LLK's SFPU start with the DEST base `rows` rows past tile dst_index.
inline void gguf_sfpu_start(std::uint32_t dst_index, std::uint32_t rows) {
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, (dst_index << 6) + rows + get_dest_buffer_base());
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
}

// On the pack thread, an SFPLOADMACRO body waits for the math thread's matmul of the tile before (PACK_DONE, posted
// after each matmul; gguf_linear_compute.cpp): the params overlap that matmul, the body does not.
template <int FMT>
constexpr bool gguf_body_waits_matmul =
    GGUF_SFPU_PACK && GGUF_FMT_PHASE == 0 && ckernel::sfpu::gguf_fmt::body_uses_macro<FMT>;

template <int FMT, int TI>
inline void llk_math_eltwise_unary_sfpu_gguf_fmt_decode_ti(std::uint32_t dst_index, std::uint32_t rows) {
    gguf_sfpu_start(dst_index, rows);
    if constexpr (gguf_body_waits_matmul<FMT>) {
        ckernel::sfpu::gguf_fmt::_calculate_gguf_fmt_decode_<FMT, TI, 1>();
        TTI_SEMWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, semaphore::t6_sem(semaphore::PACK_DONE),
                    p_stall::STALL_ON_ZERO);
        t6_semaphore_get<p_stall::NONE>(semaphore::PACK_DONE);
        ckernel::sfpu::gguf_fmt::_calculate_gguf_fmt_decode_<FMT, TI, 2>();
    } else {
        ckernel::sfpu::gguf_fmt::_calculate_gguf_fmt_decode_<FMT, TI>();
    }
    _llk_math_eltwise_sfpu_done_();
}

// ti = tile index inside the scale page's group; formats whose decode does not depend on it use one instantiation.
template <int FMT>
inline void llk_math_eltwise_unary_sfpu_gguf_fmt_decode(std::uint32_t dst_index, std::uint32_t ti, std::uint32_t rows) {
    using namespace ckernel::sfpu::gguf_fmt;
    if constexpr (FMT == MXFP4 || FMT == Q1_0 || FMT == Q2_0 || FMT == Q5_0 || FMT == Q5_1) {
        if (ti & 1) {
            llk_math_eltwise_unary_sfpu_gguf_fmt_decode_ti<FMT, 1>(dst_index, rows);
        } else {
            llk_math_eltwise_unary_sfpu_gguf_fmt_decode_ti<FMT, 0>(dst_index, rows);
        }
    } else if constexpr (
        FMT == Q6_K || FMT == Q4_K || FMT == Q5_K || FMT == Q3_K || FMT == Q2_K || FMT == IQ4_XS || FMT == IQ2_XS ||
        FMT == IQ1_M || FMT == TQ1_0) {
        switch (ti) {
            case 0: llk_math_eltwise_unary_sfpu_gguf_fmt_decode_ti<FMT, 0>(dst_index, rows); break;
            case 1: llk_math_eltwise_unary_sfpu_gguf_fmt_decode_ti<FMT, 1>(dst_index, rows); break;
            case 2: llk_math_eltwise_unary_sfpu_gguf_fmt_decode_ti<FMT, 2>(dst_index, rows); break;
            case 3: llk_math_eltwise_unary_sfpu_gguf_fmt_decode_ti<FMT, 3>(dst_index, rows); break;
            case 4: llk_math_eltwise_unary_sfpu_gguf_fmt_decode_ti<FMT, 4>(dst_index, rows); break;
            case 5: llk_math_eltwise_unary_sfpu_gguf_fmt_decode_ti<FMT, 5>(dst_index, rows); break;
            case 6: llk_math_eltwise_unary_sfpu_gguf_fmt_decode_ti<FMT, 6>(dst_index, rows); break;
            default: llk_math_eltwise_unary_sfpu_gguf_fmt_decode_ti<FMT, 7>(dst_index, rows); break;
        }
    } else {
        llk_math_eltwise_unary_sfpu_gguf_fmt_decode_ti<FMT, 0>(dst_index, rows);
    }
    if constexpr (two_calls<FMT>) {
        gguf_sfpu_start(dst_index, rows);
        ckernel::sfpu::gguf_fmt::_calculate_gguf_fmt_body_<FMT>();
        _llk_math_eltwise_sfpu_done_();
    }
}

// MATH: PACK_DONE starts at 1 (the first body needs no matmul before it); post it after each matmul.
template <int FMT>
inline void gguf_matmul_done_init() {
    if constexpr (gguf_body_waits_matmul<FMT>) {
        t6_semaphore_init(semaphore::PACK_DONE, 1, 2);
    }
}

template <int FMT>
inline void gguf_matmul_done() {
    if constexpr (gguf_body_waits_matmul<FMT>) {
        t6_semaphore_post<p_stall::MATH>(semaphore::PACK_DONE);
    }
}

// GGUF_K4_PIPE (Q4_K, Q5_K): the group's scales unpacked once, from the page of the set whose decoded tile is
// dst_index (sets at tiles 1 and 4: decoded tile, page, scratch), into both sets' scratch tiles.
template <int FMT>
inline void llk_math_eltwise_unary_sfpu_gguf_fmt_group(std::uint32_t dst_index) {
    gguf_sfpu_start(1, 0);
    if (dst_index == 4) {
        ckernel::sfpu::gguf_fmt::k4_group<FMT, 1>();
    } else {
        ckernel::sfpu::gguf_fmt::k4_group<FMT, 0>();
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void llk_math_eltwise_unary_sfpu_gguf_zero(std::uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::gguf_fmt::_calculate_gguf_zero_, dst_index, VectorMode::RC_custom);
}

}  // namespace ckernel
#endif

namespace ckernel {

#if defined(ARCH_BLACKHOLE)

// Initializes the SFPU for the decoders. Call once before any gguf_fmt_decode_tile.
ALWI void gguf_fmt_init() {
    static_assert(DST_ACCUM_MODE, "gguf_fmt_decode needs fp32_dest_acc_en: raw words are UInt32 in DEST");
    GGUF_SFPU(llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>());
#ifdef GGUF_FMT
    GGUF_SFPU(ckernel::sfpu::gguf_fmt::macro_init<GGUF_FMT>());
#endif
#if GGUF_SFPU_PACK
    // The math thread's MOVD2A uses ADDR_MOD_7 (no increments), which the SFPU init set up when it ran there.
    MATH((addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7)));
#endif
}

// Decodes one GGUF weight tile into a Float32 [K][N] tile in DST at idst, scales applied (equal to gguf-py's
// dequantization). The tile's page (code words, then the group's scale fields) must already be in DST tile idst + 1
// (copy_tile from a UInt32 CB); tile idst + 2 is scratch. fmt is a ckernel::sfpu::gguf_fmt format id; ti is the tile's
// index inside its group of K-tiles. rows > 0: everything `rows` DEST rows further on (a page tile holding several
// pages: the page at rows into tile idst + 1, the decoded tile over the pages before it).
template <int fmt>
ALWI void gguf_fmt_decode_tile(uint32_t idst, uint32_t ti, uint32_t rows = 0) {
    static_assert(DST_ACCUM_MODE, "gguf_fmt_decode needs fp32_dest_acc_en");
    GGUF_SFPU(llk_math_eltwise_unary_sfpu_gguf_fmt_decode<fmt>(idst, ti, rows));
}

// GGUF_K4_PIPE: before the decode of a group's first tile (or a segment's first), the group's Q4_K / Q5_K scales
// for every tile of the group; idst = 1 or 4, the two page sets of gguf_linear_compute.cpp.
template <int fmt>
ALWI void gguf_fmt_group(uint32_t idst) {
    GGUF_SFPU(llk_math_eltwise_unary_sfpu_gguf_fmt_group<fmt>(idst));
}

// Zeroes the Float32 tile at DST idst (SFPU), e.g. a matmul accumulator.
ALWI void gguf_zero_tile(uint32_t idst) { GGUF_SFPU(llk_math_eltwise_unary_sfpu_gguf_zero(idst)); }

#endif  // ARCH_BLACKHOLE

}  // namespace ckernel
