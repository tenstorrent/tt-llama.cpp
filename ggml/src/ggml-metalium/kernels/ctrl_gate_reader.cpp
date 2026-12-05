// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"

// Reader of the ctrl_gate program (ctrl_gate.cpp): the core's w tiles of a and of b (tile columns col0 ..), and w's tiles
// (n, col0 + i) of its a half and (n, w_tiles + col0 + i) of its b half (n major). The root (m 0) also zeroes rows group ..
// 31 of its gather tiles by DMA (the cores stage their partials in rows 0 .. group - 1), then, once every core has signalled
// (partial semaphore), hands the gather tiles to the compute.
// Named compile args: w_tiles, n_tiles, a_bytes, b_bytes, w_bytes, group, parts, partial_sem. Compile args: the a, b and w
// accessors. Runtime args: their addresses, col0, w, m.

namespace {

// `bytes` (a multiple of 64) of L1 at `l1` zeroed by NoC reads of the zeros region
void zero_span(uint32_t l1, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, l1 + off, bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t w_tiles = get_named_compile_time_arg_val("w_tiles");
    constexpr uint32_t n_tiles = get_named_compile_time_arg_val("n_tiles");
    constexpr uint32_t a_bytes = get_named_compile_time_arg_val("a_bytes");
    constexpr uint32_t b_bytes = get_named_compile_time_arg_val("b_bytes");
    constexpr uint32_t w_bytes = get_named_compile_time_arg_val("w_bytes");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t parts = get_named_compile_time_arg_val("parts");
    constexpr auto a_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    const auto a = TensorAccessor(a_args, get_arg_val<uint32_t>(0), a_bytes);
    const auto b = TensorAccessor(b_args, get_arg_val<uint32_t>(1), b_bytes);
    const auto wt = TensorAccessor(w_args, get_arg_val<uint32_t>(2), w_bytes);
    const uint32_t col0 = get_arg_val<uint32_t>(3), w = get_arg_val<uint32_t>(4), m = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_a = 0, cb_b = 1, cb_wa = 2, cb_wb = 3, cb_gather = 5;
    constexpr uint32_t f_words = 1024;

    DeviceZoneScopedN("CG-R-all");
    {
    DeviceZoneScopedN("CG-R-reads");
    cb_reserve_back(cb_a, w);
    cb_reserve_back(cb_b, w);
    cb_reserve_back(cb_wa, n_tiles * w);
    cb_reserve_back(cb_wb, n_tiles * w);
    for (uint32_t i = 0; i < w; ++i) {
        noc_async_read_page(col0 + i, a, get_write_ptr(cb_a) + i * a_bytes);
        noc_async_read_page(col0 + i, b, get_write_ptr(cb_b) + i * b_bytes);
        for (uint32_t n = 0; n < n_tiles; ++n) {
            noc_async_read_page(n * 2 * w_tiles + col0 + i, wt, get_write_ptr(cb_wa) + (n * w + i) * w_bytes);
            noc_async_read_page(n * 2 * w_tiles + w_tiles + col0 + i, wt, get_write_ptr(cb_wb) + (n * w + i) * w_bytes);
        }
    }
    if (m == 0) {
        // rows group .. 31 of each gather tile from the zeros region (DMA, behind the reads above): face 0 and face 1's
        // rows past group (or face 2 and 3's), and faces 2 and 3 whole where group <= 16
        DeviceZoneScopedN("CG-R-zero");
        const uint32_t g = get_write_ptr(cb_gather);
        for (uint32_t q = 0; q < parts; ++q) {
            const uint32_t tile = g + q * f_words * 4;
            if constexpr (group < 16) {
                zero_span(tile + group * 64, (16 - group) * 64);
                zero_span(tile + 1024 + group * 64, (16 - group) * 64);
                zero_span(tile + 2048, 2048);
            } else if constexpr (group < 32) {
                zero_span(tile + 2048 + (group - 16) * 64, (32 - group) * 64);
                zero_span(tile + 3072 + (group - 16) * 64, (32 - group) * 64);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_a, w);
    cb_push_back(cb_b, w);
    cb_push_back(cb_wa, n_tiles * w);
    cb_push_back(cb_wb, n_tiles * w);
    }

    if (m == 0) {
        volatile tt_l1_ptr uint32_t * partial =
            reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(get_named_compile_time_arg_val("partial_sem")));
        DeviceZoneScopedN("CG-R-sem-wait");
        noc_semaphore_wait(partial, group);
        cb_reserve_back(cb_gather, parts);
        cb_push_back(cb_gather, parts);
    }
}
