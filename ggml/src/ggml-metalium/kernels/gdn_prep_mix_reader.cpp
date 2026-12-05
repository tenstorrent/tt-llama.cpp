// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Prep reader of the chunked GDN rule over the conv output (gdn_prefill_io.cpp, gdn_prefill_fused.cpp): the stock prep
// reader (tt-metal reader_chunk_gdn_prep.cpp) with q, k and v read as column ranges of one token-major tensor `mix`
// [B, rows, C] (C = row_tiles tiles), and value head hv reading key head hv mod Hk (ggml's key-head broadcast) instead
// of hv / G. The other kernels, circular buffers and runtime args are the stock program's; the mix geometry is appended
// to the runtime args.
// Runtime args as the stock reader (q, k, v addresses are the mix's): 0-18 in the phased prep, 0-19 in the fused
// program's producers (GDN_FUSED_PRODUCER: items from the shared producer map, 19 the head offset). Then, from M = 19
// (phased) or 20 (fused):
//   M     row_tiles  tiles per mix row
//   M + 1 q_col      first tile column of q (k_col, v_col likewise)
//   M + 2 k_col
//   M + 3 v_col
//   M + 4 row0       first tile row of this call's tokens within each sequence
//   M + 5 seq_rows   tile rows per sequence of the mix

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/chunk_gdn_handoff.hpp"
#include "ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/chunk_gdn_gate_read.hpp"
#if defined(GDN_FUSED_PRODUCER)
#include "ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/chunk_gdn_fused_map.hpp"
#include "ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/chunk_gdn_fused_rt_args.hpp"
#endif

constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_g = 3, cb_beta = 4;
constexpr uint32_t cb_eye = 5, cb_tril = 6, cb_ones = 7;
constexpr uint32_t cb_mask = 17;

constexpr uint32_t kFaceWords = 256, kFaceBytes = kFaceWords * 4;
__attribute__((noinline)) static void zero_cb(const Noc& noc, const CircularBuffer& cb, uint32_t bytes) {
    noc.async_write_zeros(cb, bytes);
}
__attribute__((noinline)) static void copy_face(
    const Noc& noc, uint32_t src_addr, const CircularBuffer& cb, uint32_t offset) {
    UnicastEndpoint self;
    const auto src = noc_traits_t<UnicastEndpoint>::src_args_type{
        .noc_x = my_x[noc.get_noc_id()], .noc_y = my_y[noc.get_noc_id()], .addr = src_addr};
    noc.async_read(self, cb, kFaceBytes, src, {.offset_bytes = offset});
}
static_assert(cb_mask == gdn_handoff::kCbU, "mask CB index drifted from chunk_gdn_handoff.hpp");

void kernel_main() {
    constexpr uint32_t Ct = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Vt = get_compile_time_arg_val(2);

    constexpr auto q_a = TensorAccessorArgs<3>();
    constexpr auto k_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto v_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<v_a.next_compile_time_args_offset()>();
    constexpr auto b_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();

    const uint32_t wi_count = get_arg_val<uint32_t>(1);
    const uint32_t q_addr = get_arg_val<uint32_t>(2);
    const uint32_t k_addr = get_arg_val<uint32_t>(3);
    const uint32_t v_addr = get_arg_val<uint32_t>(4);
    const uint32_t g_addr = get_arg_val<uint32_t>(5);
    const uint32_t b_addr = get_arg_val<uint32_t>(6);
    const uint32_t NC = get_arg_val<uint32_t>(7);
    const uint32_t HV = get_arg_val<uint32_t>(8);
    const uint32_t Hk = get_arg_val<uint32_t>(9);
    const uint32_t kickoff_wait_cycles = get_arg_val<uint32_t>(11);
    const uint32_t T = get_arg_val<uint32_t>(16);
    const uint32_t g_tile_bytes = get_arg_val<uint32_t>(17);
    const uint32_t b_tile_bytes = get_arg_val<uint32_t>(18);
#if defined(GDN_FUSED_PRODUCER)
    const uint32_t p = get_arg_val<uint32_t>(0);
    const GdnFusedMap map{
        get_arg_val<uint32_t>(10),
        NC,
        get_arg_val<uint32_t>(12),
        get_arg_val<uint32_t>(13),
        get_arg_val<uint32_t>(14),
        get_arg_val<uint32_t>(15)};
    const uint32_t head_offset = get_arg_val<uint32_t>(fused_rt::kPrepReaderHeadOffsetArg);
    constexpr uint32_t M = fused_rt::kPrepReaderHeadOffsetArg + 1;
    auto item_wi = [&](uint32_t n) {
        const GdnFusedItem it = gdn_fused_item(map, p, n);
        return (head_offset + it.h) * NC + it.c;
    };
#else
    const uint32_t wi_start = get_arg_val<uint32_t>(0);
    const uint32_t wi_stride = get_arg_val<uint32_t>(10);
    constexpr uint32_t M = 19;
    auto item_wi = [&](uint32_t n) { return wi_start + n * wi_stride; };
#endif
    const uint32_t row_tiles = get_arg_val<uint32_t>(M);
    const uint32_t q_col = get_arg_val<uint32_t>(M + 1);
    const uint32_t k_col = get_arg_val<uint32_t>(M + 2);
    const uint32_t v_col = get_arg_val<uint32_t>(M + 3);
    const uint32_t row0 = get_arg_val<uint32_t>(M + 4);
    const uint32_t seq_rows = get_arg_val<uint32_t>(M + 5);

    const uint32_t tb_io = get_tile_size(cb_q);
    const uint32_t tb_f = get_tile_size(cb_g);
    const auto q_acc = TensorAccessor(q_a, q_addr, tb_io);
    const auto k_acc = TensorAccessor(k_a, k_addr, tb_io);
    const auto v_acc = TensorAccessor(v_a, v_addr, tb_io);
    const auto g_acc = TensorAccessor(g_a, g_addr, g_tile_bytes);
    const auto b_acc = TensorAccessor(b_a, b_addr, b_tile_bytes);
    const gdn_gate::Source g_src = gdn_gate::source(T, HV, g_tile_bytes);
    const gdn_gate::Source b_src = gdn_gate::source(T, HV, b_tile_bytes);

    constexpr uint32_t cc = Ct * Ct;
    constexpr uint32_t ck = Ct * Kt;
    constexpr uint32_t cv = Ct * Vt;

    Noc noc;
    auto publish = [](uint32_t cb_id, uint32_t n) { CircularBuffer(cb_id).push_back(n); };

    // Head `col` (a tile column of the mix) of work item hc's chunk: [Ct, width] tiles packed row-major into `cb`.
    auto issue_cols = [&](const auto& acc, uint32_t cb_id, uint32_t hc, uint32_t col, uint32_t width) {
        const uint32_t b = (hc / NC) / HV;
        const uint32_t c = hc % NC;
        const uint32_t base = (b * seq_rows + row0 + c * Ct) * row_tiles + col;
        CircularBuffer cb(cb_id);
        cb.reserve_back(Ct * width);
        for (uint32_t rt = 0; rt < Ct; rt++) {
            for (uint32_t t = 0; t < width; t++) {
                noc.async_read(acc, cb, tb_io, {.page_id = base + rt * row_tiles + t}, {.offset_bytes = (rt * width + t) * tb_io});
            }
        }
    };

    auto issue_item = [&](uint32_t hc) __attribute__((noinline)) {
        const uint32_t hv = (hc / NC) % HV;
        const uint32_t hk = hv % Hk;
        issue_cols(q_acc, cb_q, hc, q_col + hk * Kt, Kt);
        issue_cols(k_acc, cb_k, hc, k_col + hk * Kt, Kt);
        issue_cols(v_acc, cb_v, hc, v_col + hv * Vt, Vt);
        gdn_gate::issue(noc, g_acc, cb_g, hc / NC, hc % NC, Ct, g_src, tb_f);
        gdn_gate::issue(noc, b_acc, cb_beta, hc / NC, hc % NC, Ct, b_src, tb_f);
    };
    auto settle_item = [&](uint32_t hc) __attribute__((noinline)) {
        gdn_gate::settle(cb_g, hc / NC, hc % NC, Ct, g_src, tb_f);
        gdn_gate::settle(cb_beta, hc / NC, hc % NC, Ct, b_src, tb_f);
    };
    auto publish_item = [&]() __attribute__((noinline)) {
        publish(cb_q, ck);
        publish(cb_k, ck);
        publish(cb_v, cv);
        publish(cb_g, Ct);
        publish(cb_beta, Ct);
    };

    constexpr uint32_t kOne = 0x3F800000u;
    CircularBuffer eye(cb_eye), tril(cb_tril), ones(cb_ones), mask(cb_mask);
    auto zero_constants = [&]() {
        eye.reserve_back(cc);
        tril.reserve_back(cc);
        ones.reserve_back(cc);
        mask.reserve_back(3);
        zero_cb(noc, eye, cc * tb_f);
        zero_cb(noc, tril, cc * tb_f);
        zero_cb(noc, mask, 3 * tb_f);
        noc.write_zeros_l1_barrier();
    };
    auto fill_constants = [&]() {
        const uint32_t ones_face = ones.get_write_ptr();
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ones_face);
        for (uint32_t i = 0; i < kFaceWords; i++) {
            w[i] = kOne;
        }
        for (uint32_t t = 0; t < Ct; t++) {
            volatile tt_l1_ptr uint32_t* e =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eye.get_write_ptr() + (t * Ct + t) * tb_f);
            volatile tt_l1_ptr uint32_t* l =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tril.get_write_ptr() + (t * Ct + t) * tb_f);
            for (uint32_t f = 0; f < 4 * kFaceWords; f += 3 * kFaceWords) {
                for (uint32_t r = 0; r < 16; r++) {
                    e[f + r * 17] = kOne;
                    for (uint32_t q = 0; q <= r; q++) {
                        l[f + r * 16 + q] = kOne;
                    }
                }
            }
        }
        asm volatile("fence");
        auto copy = [&](const CircularBuffer& cb, uint32_t tile, uint32_t face) {
            copy_face(noc, ones_face, cb, tile * tb_f + face * kFaceBytes);
        };
        for (uint32_t t = 0; t < cc; t++) {
            for (uint32_t f = (t == 0) ? 1u : 0u; f < 4; f++) {
                copy(ones, t, f);
            }
        }
        for (uint32_t rt = 0; rt < Ct; rt++) {
            for (uint32_t ct = 0; ct < rt; ct++) {
                for (uint32_t f = 0; f < 4; f++) {
                    copy(tril, rt * Ct + ct, f);
                }
            }
            copy(tril, rt * Ct + rt, 2);
        }
        constexpr uint32_t kMaskFaces[3] = {0, 3, 2};
        for (uint32_t t = 0; t < 3; t++) {
            copy(mask, t, kMaskFaces[t]);
        }
    };
    auto publish_constants = [&]() {
        eye.push_back(cc);
        tril.push_back(cc);
        ones.push_back(cc);
        mask.push_back(3);
    };

    zero_constants();
    if (kickoff_wait_cycles != 0) {
        riscv_wait(kickoff_wait_cycles);
    }
    const uint32_t hc0 = wi_count > 0 ? item_wi(0) : 0;
    if (wi_count > 0) {
        issue_item(hc0);
    }
    fill_constants();
    noc.async_read_barrier();
    if (wi_count > 0) {
        settle_item(hc0);
        publish_item();
    }
    publish_constants();

    for (uint32_t i = 1; i < wi_count; i++) {
        const uint32_t hc = item_wi(i);
        issue_item(hc);
        noc.async_read_barrier();
        settle_item(hc);
        publish_item();
    }
}
