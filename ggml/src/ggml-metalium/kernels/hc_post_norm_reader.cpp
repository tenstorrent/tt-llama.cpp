// SPDX-License-Identifier: MIT

#include <cstdint>

#include "hc/hc_norm_reduce.h"

// Reader of the hc_post_norm program (hc_post_norm.cpp). The core holds tile columns [col0, col0 + w) of the one tile row.
// First the face rows of the stored rows tile that hold rows[first, first + hc) (64 bytes each), x's and the residual's w
// tiles; the gate tile (row s rows[first + s] in every column, the other rows 0) once they land; then gamma's w tiles. The root (k 0) zeroes the gather cells no core writes (core m's hc sums land in row m % 32, columns
// (m / 32) x hc on), waits until every core's sums have landed (partial semaphore), pushes the gather tile, waits for the
// compute's column sums (row 0) and multicasts their first 16 columns, then the scale semaphore, to the group's rectangle
// (itself included). Every core then lays group g's sums out as column 0 of scale tile g.
// Named compile args: hc, group, groups, first, x_tile_bytes, res_tile_bytes, rows_tile_bytes, gamma_tile_bytes,
// rows_elem_bytes, partial_sem, scale_sem. Compile args: the x, residual, rows and gamma accessors. Runtime args: their
// addresses, col0, w, k, and the rectangle's NoC corners x0, y0, x1, y1.

namespace {

using hc_norm_reduce::element;
using hc_norm_reduce::face;

// Row s of the gate tile (zeroed before) filled with rows[first + s] in every column. Chunk c of `scratch` (64 bytes) holds
// the start of the c-th face row the streams' weights span (first_chunk on).
template <typename T>
void fill_gate_rows(uint32_t to, uint32_t scratch, uint32_t first, uint32_t hc) {
    volatile tt_l1_ptr T* dst = reinterpret_cast<volatile tt_l1_ptr T*>(to);
    for (uint32_t s = 0; s < hc; ++s) {
        const uint32_t chunk = (first + s) / face - first / face;
        volatile tt_l1_ptr T* src = reinterpret_cast<volatile tt_l1_ptr T*>(scratch + chunk * 64);
        const T v = src[(first + s) % face];
        for (uint32_t c = 0; c < 2 * face; ++c) {
            dst[element(s, c)] = v;
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t hc = get_named_compile_time_arg_val("hc");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t groups = get_named_compile_time_arg_val("groups");
    constexpr uint32_t first = get_named_compile_time_arg_val("first");
    constexpr uint32_t x_tile_bytes = get_named_compile_time_arg_val("x_tile_bytes");
    constexpr uint32_t res_tile_bytes = get_named_compile_time_arg_val("res_tile_bytes");
    constexpr uint32_t rows_tile_bytes = get_named_compile_time_arg_val("rows_tile_bytes");
    constexpr uint32_t gamma_tile_bytes = get_named_compile_time_arg_val("gamma_tile_bytes");
    constexpr uint32_t rows_elem_bytes = get_named_compile_time_arg_val("rows_elem_bytes");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto res_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto rows_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_tile_bytes);
    const auto residual = TensorAccessor(res_args, get_arg_val<uint32_t>(1), res_tile_bytes);
    const auto rows = TensorAccessor(rows_args, get_arg_val<uint32_t>(2), rows_tile_bytes);
    const auto gamma = TensorAccessor(gamma_args, get_arg_val<uint32_t>(3), gamma_tile_bytes);
    const uint32_t col0 = get_arg_val<uint32_t>(4);
    const uint32_t w = get_arg_val<uint32_t>(5);
    const uint32_t k = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_x = 0, cb_res = 1, cb_gamma = 2, cb_gate = 3, cb_gather = 7, cb_root = 8, cb_q = 9, cb_scale = 10,
                       cb_scratch = 12;

    volatile tt_l1_ptr uint32_t* partial =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_named_compile_time_arg_val("partial_sem")));
    const uint32_t scale_sem_addr = get_semaphore(get_named_compile_time_arg_val("scale_sem"));
    volatile tt_l1_ptr uint32_t* scale_flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scale_sem_addr);

    if (k == 0) {
        // the gather cells past the group take no partial: zero them (no core writes there, so no race with the senders)
        volatile tt_l1_ptr uint32_t* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_gather));
        for (uint32_t m = group; m < groups * 2 * face; ++m) {
            for (uint32_t s = 0; s < hc; ++s) {
                g[element(m % (2 * face), (m / (2 * face)) * hc + s)] = 0;
            }
        }
    }

    // per face row the streams' weights span, its first 64 bytes of the stored rows tile (not the whole page: every core of
    // the group reads it, from one DRAM bank)
    const uint32_t scratch = get_write_ptr(cb_scratch);
    for (uint32_t c = first / face; c <= (first + hc - 1) / face; ++c) {
        const uint32_t offset = (c % 2) * face * face * rows_elem_bytes;   // face 0 or 1 of the tile, row 0
        noc_async_read(rows.get_noc_addr(c / 2, offset), scratch + (c - first / face) * 64, 64);
    }
    cb_reserve_back(cb_x, w);
    cb_reserve_back(cb_res, w);
    const uint32_t to_x = get_write_ptr(cb_x), to_res = get_write_ptr(cb_res);
    for (uint32_t j = 0; j < w; ++j) {
        noc_async_read_page(col0 + j, x, to_x + j * x_tile_bytes);
        noc_async_read_page(col0 + j, residual, to_res + j * res_tile_bytes);
    }
    // the gate tile's zeros written while the reads are in flight, its rows once they land
    cb_reserve_back(cb_gate, 1);
    const uint32_t gate_tile = get_write_ptr(cb_gate);
    volatile tt_l1_ptr uint32_t* gate_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gate_tile);
    for (uint32_t i = 0; i < rows_tile_bytes / 4; ++i) {
        gate_words[i] = 0;
    }
    noc_async_read_barrier();
    if constexpr (rows_elem_bytes == 4) {
        fill_gate_rows<uint32_t>(gate_tile, scratch, first, hc);
    } else {
        fill_gate_rows<uint16_t>(gate_tile, scratch, first, hc);
    }
    cb_push_back(cb_gate, 1);
    cb_push_back(cb_x, w);
    cb_push_back(cb_res, w);
    // gamma lands while the first pass runs
    cb_reserve_back(cb_gamma, w);
    const uint32_t to_gamma = get_write_ptr(cb_gamma);
    for (uint32_t j = 0; j < w; ++j) {
        noc_async_read_page(col0 + j, gamma, to_gamma + j * gamma_tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_gamma, w);

    const uint32_t q = get_write_ptr(cb_q);
    if (k == 0) {
        noc_semaphore_wait(partial, group);
        cb_reserve_back(cb_gather, 1);
        cb_push_back(cb_gather, 1);
        cb_wait_front(cb_root, 1);
        const uint32_t root_tile = get_read_ptr(cb_root);
        const uint32_t x0 = get_arg_val<uint32_t>(7), y0 = get_arg_val<uint32_t>(8);
        const uint32_t x1 = get_arg_val<uint32_t>(9), y1 = get_arg_val<uint32_t>(10);
        // row 0 of the FP32 tile, columns 0 to 15 (the groups' sums): face 0's first row
        // the flag's multicast follows the sums' on the same NoC and path (ordered, as in ttnn's multicast senders)
        noc_async_write_multicast_loopback_src(root_tile, get_noc_multicast_addr(x0, y0, x1, y1, q), face * 4, group);
        *scale_flag = 1;
        noc_semaphore_set_multicast_loopback_src(scale_sem_addr, get_noc_multicast_addr(x0, y0, x1, y1, scale_sem_addr), group);
        noc_async_write_barrier();
        cb_pop_front(cb_root, 1);
    }

    noc_semaphore_wait(scale_flag, 1);
    // group g's sums of squares as column 0 of scale tile g (rows past hc 0)
    cb_reserve_back(cb_scale, groups);
    volatile tt_l1_ptr uint32_t* sums = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(q);
    for (uint32_t g = 0; g < groups; ++g) {
        volatile tt_l1_ptr uint32_t* t =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scale) + g * hc_norm_reduce::tile_bytes_f32);
        for (uint32_t r = 0; r < 2 * face; ++r) {
            t[element(r, 0)] = r < hc ? sums[g * hc + r] : 0;
        }
    }
    cb_push_back(cb_scale, groups);
}
