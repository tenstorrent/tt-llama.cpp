// SPDX-License-Identifier: MIT

#include <cstdint>
// The one-row decode SWIGLU reader (glu_row.hpp): row 0 of this core's gate tiles (circular buffer 0) and up tiles
// (circular buffer 1), row 0 of faces 0 and 1, 32 bytes each, all issued before one barrier into pages zeroed first, so
// the rest of every tile is zero. Compile args: the TensorAccessorArgs of gate and up. Runtime args: 0 gate, 1 up
// (addresses), 2 tile_begin, 3 tile_end.

namespace {

constexpr uint32_t cb_gate = 0;
constexpr uint32_t cb_up = 1;
constexpr uint32_t TILE = 2048;      // BFLOAT16
constexpr uint32_t FACE = 512;       // 16 x 16 BFLOAT16
constexpr uint32_t ROW = 32;         // 16 BFLOAT16

inline void zero_bytes(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t offset = 0; offset < bytes; offset += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, dst + offset, bytes - offset < MEM_ZEROS_SIZE ? bytes - offset : MEM_ZEROS_SIZE);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t gate_addr = get_arg_val<uint32_t>(0);
    const uint32_t up_addr = get_arg_val<uint32_t>(1);
    const uint32_t tile_begin = get_arg_val<uint32_t>(2);
    const uint32_t tile_end = get_arg_val<uint32_t>(3);
    if (tile_begin >= tile_end) {
        return;
    }
    const uint32_t n = tile_end - tile_begin;
    constexpr auto gate_args = TensorAccessorArgs<0>();
    constexpr auto up_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    const auto gate = TensorAccessor(gate_args, gate_addr, TILE);
    const auto up = TensorAccessor(up_args, up_addr, TILE);
    cb_reserve_back(cb_gate, n);
    cb_reserve_back(cb_up, n);
    const uint32_t g = get_write_ptr(cb_gate), u = get_write_ptr(cb_up);
    zero_bytes(g, n * TILE);
    zero_bytes(u, n * TILE);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < n; i++) {
        const uint64_t gs = gate.get_noc_addr(tile_begin + i, 0), us = up.get_noc_addr(tile_begin + i, 0);
        noc_async_read(gs, g + i * TILE, ROW);
        noc_async_read(gs + FACE, g + i * TILE + FACE, ROW);
        noc_async_read(us, u + i * TILE, ROW);
        noc_async_read(us + FACE, u + i * TILE + FACE, ROW);
    }
    noc_async_read_barrier();
    cb_push_back(cb_gate, n);
    cb_push_back(cb_up, n);
}
