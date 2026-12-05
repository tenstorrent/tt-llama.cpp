// SPDX-License-Identifier: MIT

// Data movement helpers of the quantized-KV decode attention's softmax statistics: one FLOAT32 row of 32 values a core
// in a [REPLICAS * rows, 32] TILE tensor (every row in each of REPLICAS copies, so the whole grid reading the
// statistics spreads over the DRAM banks), and the reduce scaler.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace kvq_rows {

constexpr uint32_t REPLICAS = 8;

// The 32 values of column 0 of a FLOAT32 tile at `tile` into a 128-byte row at `row`.
inline void column_to_row(uint32_t tile, uint32_t row) {
    auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row);
    for (uint32_t r = 0; r < 32; r++) {
        dst[r] = src[(r / 16) * 512 + (r % 16) * 16];
    }
}

inline void fill_row(uint32_t row, uint32_t bits) {
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row);
    for (uint32_t r = 0; r < 32; r++) {
        dst[r] = bits;
    }
}

// Row `r` of each copy of block `block` of a [blocks * REPLICAS * rows, 32] FLOAT32 TILE tensor from the 128-byte row
// at `row`: two 64-byte face rows a copy.
template <typename Accessor>
inline void write_row(const Accessor& out, uint32_t row, uint32_t r, uint32_t rows, uint32_t block = 0) {
    for (uint32_t copy = 0; copy < REPLICAS; copy++) {
        const uint32_t at = (r % 32 / 16) * 2048 + (r % 16) * 64, tile = ((block * REPLICAS + copy) * rows + r) / 32;
        noc_async_write(row, out.get_noc_addr(tile, at), 64);
        noc_async_write(row + 64, out.get_noc_addr(tile, at + 1024), 64);
    }
}

// The reduce scaler: a BFLOAT16 tile, row 0 of each face 1.0, the rest 0 (zeroed by local reads of the zeros region).
inline void reduce_scaler(uint32_t cb) {
    cb_reserve_back(cb, 1);
    const uint32_t at = get_write_ptr(cb);
    for (uint32_t offset = 0; offset < 2048; offset += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), at + offset, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
    for (uint32_t face = 0; face < 4; face++) {
        for (uint32_t i = 0; i < 8; i++) {
            tile[face * 128 + i] = 0x3f803f80u;
        }
    }
    cb_push_back(cb, 1);
}

}  // namespace kvq_rows
