// SPDX-License-Identifier: MIT

// Activation reader on the collector core of the multi-row GGUF linear (ttggml::gguf_linear_rows): reads the
// activation from DRAM into the c_1 ring a chunk of CH tiles at a time (chunk c = tiles c * CH .. c * CH + CH - 1 of
// the input, PASSES times over), for the writer on the same core (gguf_linear_rows_writer.cpp) to multicast. The CB is
// the flow control: the writer frees a slot once its multicast has left.
// Runtime args: 0 = input address, 1 = row blocks. Compile args: 0 = K tiles, 1 = CH, 2 = PASSES, then the input
// TensorAccessorArgs. GGUF_ROWS_KBLK = 1 (K-blocked, gguf_linear_rows_compute.cpp): 2 = MG, 3 = MC, 4 = KB; the input
// streams once: per range of row blocks, per M chunk of it, per K block, per row block, the block's K tiles in chunks.
// GGUF_ROWS_KPAIR = 1 (K-paired): KT is this sender's half of K, 5 = the input's K tiles a row block, 6 = the half's
// first K tile.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"

#ifndef GGUF_ROWS_KBLK
#define GGUF_ROWS_KBLK 0
#endif
#ifndef GGUF_ROWS_KPAIR
#define GGUF_ROWS_KPAIR 0
#endif

void kernel_main() {
    const std::uint32_t in_addr = get_arg_val<std::uint32_t>(0);
    const std::uint32_t rows = get_arg_val<std::uint32_t>(1);
    constexpr std::uint32_t KT = get_compile_time_arg_val(0);
    constexpr std::uint32_t CH = get_compile_time_arg_val(1);
    constexpr std::uint32_t PASSES = get_compile_time_arg_val(2);
    constexpr auto in_args = TensorAccessorArgs<3>();
    constexpr std::uint32_t tile_bytes = 2048;

    Noc noc;
    CircularBuffer act(tt::CBIndex::c_1);
    const auto in = TensorAccessor(in_args, in_addr);
    auto chunk = [&](std::uint32_t first) {  // tiles first .. first + CH - 1 of the input
        act.reserve_back(CH);
        const std::uint32_t addr = act.get_write_ptr();
        for (std::uint32_t i = 0; i < CH; i++) {
            noc.async_read(in, CoreLocalMem<std::uint32_t>(addr + i * tile_bytes), tile_bytes, {.page_id = first + i}, {});
        }
        noc.async_read_barrier();
        act.push_back(CH);
    };
    if constexpr (GGUF_ROWS_KBLK) {
        const std::uint32_t mg = get_arg_val<std::uint32_t>(2), mc = get_arg_val<std::uint32_t>(3);
        const std::uint32_t kb = get_arg_val<std::uint32_t>(4);
        const std::uint32_t row = GGUF_ROWS_KPAIR ? get_arg_val<std::uint32_t>(5) : KT;
        const std::uint32_t k_lo = GGUF_ROWS_KPAIR ? get_arg_val<std::uint32_t>(6) : 0;
        for (std::uint32_t g = 0; g < mg; g++) {
            const std::uint32_t gs = g * rows / mg, ge = (g + 1) * rows / mg;
            for (std::uint32_t cs = gs; cs < ge; cs += mc) {
                const std::uint32_t ce = ge - cs < mc ? ge : cs + mc;
                for (std::uint32_t k0 = 0; k0 < KT; k0 += kb) {
                    const std::uint32_t k1 = KT - k0 < kb ? KT : k0 + kb;
                    for (std::uint32_t m = cs; m < ce; m++) {
                        for (std::uint32_t k = k0; k < k1; k += CH) {
                            chunk(m * row + k_lo + k);
                        }
                    }
                }
            }
        }
        return;
    }
    const std::uint32_t per_pass = rows * (KT / CH);
    for (std::uint32_t c = 0; c < PASSES * per_pass; c++) {
        act.reserve_back(CH);
        const std::uint32_t addr = act.get_write_ptr();
        for (std::uint32_t i = 0; i < CH; i++) {
            noc.async_read(
                in,
                CoreLocalMem<std::uint32_t>(addr + i * tile_bytes),
                tile_bytes,
                {.page_id = c % per_pass / (KT / CH) * KT + c % (KT / CH) * CH + i},
                {});
        }
        noc.async_read_barrier();
        act.push_back(CH);
    }
}
