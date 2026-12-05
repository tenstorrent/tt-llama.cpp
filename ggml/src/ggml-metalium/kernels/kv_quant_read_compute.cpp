// SPDX-License-Identifier: MIT

// Compute of the quantized KV cache dequantizer (kv_quant_read): each record page of c_0 is decoded on the SFPU into a
// Float32 [channel][token] tile (gguf_fmt_decode_tile), transposed in DEST to [token][channel] and packed BFLOAT16 to
// c_16. The item count comes from the reader in c_2. Define: GGUF_FMT.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "gguf/gguf_formats.h"

void kernel_main() {
    constexpr uint32_t cb_codes = tt::CBIndex::c_0;
    constexpr uint32_t cb_count = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup(cb_codes, cb_out);
    cb_wait_front(cb_count, 1);
    const uint32_t items = read_tile_value(cb_count, 0, 0);
    cb_pop_front(cb_count, 1);

    for (uint32_t item = 0; item < items; item++) {
        cb_wait_front(cb_codes, 1);
        copy_init(cb_codes);
        gguf_fmt_init();
        tile_regs_acquire();
        copy_tile(cb_codes, 0, 1);
        gguf_fmt_decode_tile<GGUF_FMT>(0, 0);
        transpose_dest_init<true>();
        transpose_dest<true>(0);
        tile_regs_commit();
        cb_pop_front(cb_codes, 1);
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
}
