// SPDX-License-Identifier: MIT

// The K/V writer's jobs on the five RISC-V cores of a Tensix core (kv_quant_write_io / _worker / _compute). The loader
// (RISCV_0) fills a slot with a record and up to two source tiles, lists the token rows that land in the record and
// publishes the job; every core, the loader included, quantizes its share of the rows into the record. Two slots
// alternate, so the loader reads the next record while the others work.
//
// L1 area (one circular buffer, never pushed): a go word and one done word per worker (a 16-byte line each), then the two
// slots. Slot: job words (sequence number, row count, rows), the two tiles, the record. Row word: tile << 16 |
// row in the tile << 8 | record row n. A worker takes the rows whose n (Q4_0: n / 2, the rows sharing bytes) modulo
// WORKERS is its number. Jobs are numbered from 1 in each launch; a worker takes them in order and writes the number to
// its done word when its share is in L1. The count END ends the launch. Blackhole's RISC-V L1 cache is write-through, so a
// reader drops its lines (fence) before it reads what another core or the NOC wrote.
#pragma once

#include <cstdint>

#include "kvq_block.h"

namespace kvq {

constexpr std::uint32_t WORKERS = 5;  // 0 RISCV_0 (the loader), 1 RISCV_1, 2-4 TRISC0-2
constexpr std::uint32_t JOB_ROWS = 32;
constexpr std::uint32_t GO = 0x4B565157u;
constexpr std::uint32_t END = 0xFFFFFFFFu;
constexpr std::uint32_t HEADER_BYTES = 128;
constexpr std::uint32_t JOB_BYTES = 192;

inline void drop_cache() { asm volatile("fence" ::: "memory"); }

constexpr std::uint32_t slot_bytes(std::uint32_t tile_bytes, std::uint32_t record) {
    return JOB_BYTES + 2 * tile_bytes + (record + 63) / 64 * 64;
}
constexpr std::uint32_t area_bytes(std::uint32_t tile_bytes, std::uint32_t record) {
    return HEADER_BYTES + 2 * slot_bytes(tile_bytes, record);
}

template <std::uint32_t TYPE, std::uint32_t ESIZE>
struct Jobs {
    static constexpr std::uint32_t tile_bytes = 1024 * ESIZE;
    static constexpr std::uint32_t record = record_bytes(TYPE);
    std::uint32_t base;

    volatile std::uint32_t * go() const { return reinterpret_cast<volatile std::uint32_t *>(base); }
    volatile std::uint32_t * done(std::uint32_t w) const { return reinterpret_cast<volatile std::uint32_t *>(base + 16 + 16 * w); }
    std::uint32_t slot(std::uint32_t s) const { return base + HEADER_BYTES + s * slot_bytes(tile_bytes, record); }
    volatile std::uint32_t * job(std::uint32_t s) const { return reinterpret_cast<volatile std::uint32_t *>(slot(s)); }
    std::uint32_t tile(std::uint32_t s, std::uint32_t k) const { return slot(s) + JOB_BYTES + k * tile_bytes; }
    std::uint32_t record_at(std::uint32_t s) const { return slot(s) + JOB_BYTES + 2 * tile_bytes; }

    static bool mine(std::uint32_t n, std::uint32_t w) { return (TYPE == TYPE_Q4_0 ? n / 2 : n) % WORKERS == w; }

    // Worker w's rows of the job in slot s.
    void work(std::uint32_t s, std::uint32_t w) const {
        volatile std::uint32_t * j = job(s);
        const std::uint32_t count = j[1];
        std::uint8_t * rec = reinterpret_cast<std::uint8_t *>(record_at(s));
        for (std::uint32_t e = 0; e < count; e++) {
            const std::uint32_t row = j[2 + e];
            const std::uint32_t n = row & 0xFF;
            if (!mine(n, w)) {
                continue;
            }
            // Row rr of the tile: 16 values in face 2 (rr / 16), 16 in the face after it, read a word at a time.
            const std::uint32_t rr = (row >> 8) & 0xFF;
            const std::uint32_t l1_tile = tile(s, row >> 16);
            const std::uint32_t at = (rr / 16) * 2 * 256 + (rr % 16) * 16;
            float x[32];
            for (std::uint32_t half = 0; half < 2; half++) {
                const std::uint32_t e0 = at + half * 256;
                if constexpr (ESIZE == 2) {
                    const std::uint32_t * v = reinterpret_cast<const std::uint32_t *>(l1_tile) + e0 / 2;
                    for (std::uint32_t c = 0; c < 8; c++) {
                        const std::uint32_t pair = v[c];
                        x[16 * half + 2 * c] = float_of(pair << 16);
                        x[16 * half + 2 * c + 1] = float_of(pair & 0xFFFF0000u);
                    }
                } else {
                    const std::uint32_t * v = reinterpret_cast<const std::uint32_t *>(l1_tile) + e0;
                    for (std::uint32_t c = 0; c < 16; c++) {
                        x[16 * half + c] = float_of(v[c]);
                    }
                }
            }
            std::uint16_t d;
            std::uint8_t q[32];
            if constexpr (TYPE == TYPE_Q8_0) {
                quantize_q8_0<ESIZE == 2>(x, &d, q);
                place_q8_0(rec, n, d, q);
            } else {
                quantize_q4_0<ESIZE == 2>(x, &d, q);
                place_q4_0(rec, n, d, q);
            }
        }
    }

    // A helper's loop (workers 1-4): every job of the launch, in order, until END.
    void serve(std::uint32_t w) const {
        do {
            drop_cache();
        } while (*go() != GO);
        for (std::uint32_t k = 1;; k++) {
            std::uint32_t s = 0;
            for (;;) {
                drop_cache();
                if (job(0)[0] == k) {
                    s = 0;
                    break;
                }
                if (job(1)[0] == k) {
                    s = 1;
                    break;
                }
            }
            const bool end = job(s)[1] == END;
            if (!end) {
                work(s, w);
            }
            drop_cache();
            *done(w) = k;
            if (end) {
                return;
            }
        }
    }
};

}  // namespace kvq
