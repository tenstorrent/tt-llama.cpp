// SPDX-License-Identifier: MIT

#include <cstdint>

// Phase zones for the device profiler where REL_BIAS_ZONES is defined (kernel_profiler.hpp's DeviceZoneScopedN).
#if defined(REL_BIAS_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define RB_ZONE(name) DeviceZoneScopedN(name)
#else
#define RB_ZONE(name)
#endif

// Reader of the rel_bias_mask program (rel_bias_mask.cpp). Once: the table's table_tiles tiles (rows = heads) and the
// sinks tile into scratch, held for the run, and a ROW_MAJOR ids row. Then per 32-column block b of this core's run
// [first, last): the block's mask tile (and ids tile), then G[h, c] = table[h, ids[32 b + c]], S[h, c] = sinks[h],
// M[h, c] = mask[32 b + c] for every head h, as FLOAT32 tiles (rows past the heads are not written). Pure data movement.
// In the decode form (decode_form) a -inf of the mask reads as -1e30 and the rows past the heads are zero.
// Named compile args: heads, positions, table_tiles, table_bf16, sinks_bf16, mask_bf16, ids_tiles, table_bytes,
// sinks_bytes, mask_bytes, ids_bytes, decode_form, fold, w_rows, k_width, r_bytes, r_bf16. Compile args: the table (folded:
// w), sinks, ids, mask and r accessors. Runtime args: the table's, sinks', ids' and mask's addresses, first, last, r's address.
// Folded, the scratch holds w's tiles (down its rows), r goes once to cb 8 (rows past the heads and columns past K zeroed),
// and per block column c of a cb 7 tile (rows = k) is w's row ids[c] (zero past w's rows) in place of G.

namespace {

// the element (r, c) of a 32 x 32 tile in its four 16 x 16 faces
inline uint32_t at(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
}

// FLOAT32 bits of element i of a FLOAT32 or BFLOAT16 tile
// BFLOAT16 of FLOAT32 bits, round to nearest even
inline uint16_t to_bf16(uint32_t f) {
    return static_cast<uint16_t>((f + 0x7FFFu + ((f >> 16) & 1u)) >> 16);
}

template <bool bf16>
inline uint32_t bits(uint32_t base, uint32_t i) {
    if constexpr (bf16) {
        return static_cast<uint32_t>(reinterpret_cast<volatile tt_l1_ptr uint16_t *>(base)[i]) << 16;
    } else {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t *>(base)[i];
    }
}

}  // namespace

void kernel_main() {
    RB_ZONE("RB-R-all");
    constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
    constexpr uint32_t positions = get_named_compile_time_arg_val("positions");
    constexpr uint32_t table_tiles = get_named_compile_time_arg_val("table_tiles");
    constexpr bool table_bf16 = get_named_compile_time_arg_val("table_bf16") == 1;
    constexpr bool sinks_bf16 = get_named_compile_time_arg_val("sinks_bf16") == 1;
    constexpr bool mask_bf16 = get_named_compile_time_arg_val("mask_bf16") == 1;
    constexpr bool ids_tiles = get_named_compile_time_arg_val("ids_tiles") == 1;
    constexpr uint32_t table_bytes = get_named_compile_time_arg_val("table_bytes");
    constexpr uint32_t sinks_bytes = get_named_compile_time_arg_val("sinks_bytes");
    constexpr uint32_t mask_bytes = get_named_compile_time_arg_val("mask_bytes");
    constexpr uint32_t ids_bytes = get_named_compile_time_arg_val("ids_bytes");
    constexpr bool decode_form = get_named_compile_time_arg_val("decode_form") == 1;
    constexpr bool fold = get_named_compile_time_arg_val("fold") == 1;
    constexpr uint32_t w_rows = get_named_compile_time_arg_val("w_rows");
    constexpr uint32_t k_width = get_named_compile_time_arg_val("k_width");
    constexpr uint32_t r_bytes = get_named_compile_time_arg_val("r_bytes");
    constexpr bool r_bf16 = get_named_compile_time_arg_val("r_bf16") == 1;
    constexpr auto table_args = TensorAccessorArgs<0>();
    constexpr auto sinks_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<sinks_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(0), table_bytes);
    const auto sinks = TensorAccessor(sinks_args, get_arg_val<uint32_t>(1), sinks_bytes);
    const auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(2), ids_bytes);
    const auto mask = TensorAccessor(mask_args, get_arg_val<uint32_t>(3), mask_bytes);
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t last = get_arg_val<uint32_t>(5);
    const auto rt = TensorAccessor(r_args, get_arg_val<uint32_t>(6), r_bytes);
    constexpr uint32_t cb_wg = 7, cb_r = 8, cb_r_raw = 9;
    constexpr uint32_t cb_g = 0, cb_s = 1, cb_m = 2, cb_table = 3, cb_sinks = 4, cb_ids = 5, cb_mask = 6;

    const uint32_t sinks_base = get_write_ptr(cb_sinks);
    const uint32_t ids_base = get_write_ptr(cb_ids);
    const uint32_t mask_base = get_write_ptr(cb_mask);
    constexpr bool fast = get_named_compile_time_arg_val("fast") == 1;
    if constexpr (fast) {
        // fast (folded, decode form): r^T-free product as before (in0 r, in1 the block's w^T tile, rows = k), but only w^T's
        // k_width rows written (its pages zeroed once) from the block's w rows read as 64 B windows; S = the sinks down column
        // 0 and the row mask (1 down column 0 for the heads) once; M = the block's mask in row 0 (-inf as -1e30)
        constexpr uint32_t cb_rm = 10;
        constexpr uint32_t t_elem = table_bf16 ? 2 : 4, t_face = 256 * t_elem, t_row = 16 * t_elem;
        const uint32_t windows = get_write_ptr(cb_table);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        auto zero = [&](uint32_t dst, uint32_t bytes) {
            for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
                noc_async_read(zeros, dst + off, bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE);
            }
        };
        {
        RB_ZONE("RB-R-init");
        noc_async_read_page(0, sinks, sinks_base);
        if constexpr (!ids_tiles) {
            noc_async_read_page(0, ids, ids_base);
        }
        if constexpr (r_bf16) {
            // r already BFLOAT16: read straight into its tile
            cb_reserve_back(cb_r, 1);
            noc_async_read_page(0, rt, get_write_ptr(cb_r));
        } else {
            noc_async_read_page(0, rt, get_write_ptr(cb_r_raw));
        }
        cb_reserve_back(cb_s, 1);
        cb_reserve_back(cb_rm, 1);
        zero(get_write_ptr(cb_wg), 2 * 2048);   // both w^T pages (BFLOAT16)
        zero(get_write_ptr(cb_s), 4096);
        zero(get_write_ptr(cb_rm), 4096);
        noc_async_read_barrier();
        invalidate_l1_cache();
        }
        {
        RB_ZONE("RB-R-rconv");
        volatile tt_l1_ptr uint16_t * rb = reinterpret_cast<volatile tt_l1_ptr uint16_t *>(get_write_ptr(cb_r));
        if constexpr (r_bf16) {
            // only the tile's padding (rows past the heads, columns past K) cleared: whole faces and face-row runs by reads of
            // the zeros region, a partial face row element by element
            const uint32_t r_tile = get_write_ptr(cb_r);
            for (uint32_t f = 0; f < 4; ++f) {
                const uint32_t row0 = (f >> 1) * 16, col0 = (f & 1) * 16, face = r_tile + f * 512;
                if (col0 >= k_width || row0 >= heads) {
                    zero(face, 512);
                    continue;
                }
                const uint32_t rows = heads - row0 < 16 ? heads - row0 : 16;
                if (rows < 16) {
                    zero(face + rows * 32, (16 - rows) * 32);
                }
                if (k_width - col0 < 16) {
                    for (uint32_t r = 0; r < rows; ++r) {
                        for (uint32_t c = k_width - col0; c < 16; ++c) {
                            rb[f * 256 + r * 16 + c] = 0;
                        }
                    }
                }
            }
            noc_async_read_barrier();
        } else {
            cb_reserve_back(cb_r, 1);
            const uint32_t raw = get_write_ptr(cb_r_raw);
            for (uint32_t row = 0; row < 32; ++row) {
                for (uint32_t col = 0; col < 32; ++col) {
                    const uint32_t o = at(row, col);
                    rb[o] = row < heads && col < k_width ? to_bf16(bits<r_bf16>(raw, o)) : 0;
                }
            }
        }
        cb_push_back(cb_r, 1);
        }
        volatile tt_l1_ptr uint32_t * sc = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_s));
        volatile tt_l1_ptr uint32_t * rm = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_rm));
        for (uint32_t h = 0; h < heads; ++h) {
            sc[at(h, 0)] = bits<sinks_bf16>(sinks_base, at(0, h));
            rm[at(h, 0)] = 0x3f800000u;
        }
        cb_push_back(cb_s, 1);
        cb_push_back(cb_rm, 1);
        volatile tt_l1_ptr uint32_t * id_words = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(ids_base);
        uint32_t pick[32];
        for (uint32_t b = first; b < last; ++b) {
            {
            RB_ZONE("RB-R-pick");
            noc_async_read_page(b, mask, mask_base);
            if constexpr (ids_tiles) {
                noc_async_read_page(b, ids, ids_base);
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            // w's row p, k < 16 in its left face, 16 <= k < 32 in the right: two 64 B windows a pick
            for (uint32_t c = 0; c < 32; ++c) {
                uint32_t p = ids_tiles ? id_words[at(0, c)] : id_words[b * 32 + c];
                p = p < positions ? p : positions - 1;
                pick[c] = p;
                if (p < w_rows) {
                    const uint32_t r = p & 31, off = ((r >> 4) * 2) * t_face + (r & 15) * t_row;
                    noc_async_read(table.get_noc_addr(p >> 5, off & ~63u), windows + c * 128, 64);
                    if constexpr (k_width > 16) {
                        noc_async_read(table.get_noc_addr(p >> 5, (off + t_face) & ~63u), windows + c * 128 + 64, 64);
                    }
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            }
            RB_ZONE("RB-R-wg");
            cb_reserve_back(cb_wg, 1);
            cb_reserve_back(cb_m, 1);
            volatile tt_l1_ptr uint16_t * wg = reinterpret_cast<volatile tt_l1_ptr uint16_t *>(get_write_ptr(cb_wg));
            volatile tt_l1_ptr uint32_t * m = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_m));
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t p = pick[c];
                const uint32_t r = p & 31, off = ((r >> 4) * 2) * t_face + (r & 15) * t_row;
                for (uint32_t k = 0; k < k_width; ++k) {
                    uint32_t v = 0;
                    if (p < w_rows) {
                        const uint32_t base = windows + c * 128 + (k >> 4) * 64, e = ((off + (k >> 4) * t_face) & 63u) / t_elem + (k & 15);
                        v = bits<table_bf16>(base, e);
                    }
                    wg[at(k, c)] = to_bf16(v);
                }
                uint32_t mv = bits<mask_bf16>(mask_base, at(0, c));
                m[at(0, c)] = mv == 0xFF800000u ? 0xF149F2CAu : mv;   // -inf as -1e30
            }
            cb_push_back(cb_wg, 1);
            cb_push_back(cb_m, 1);
        }
        return;
    }
    const uint32_t table_base = get_write_ptr(cb_table);
    for (uint32_t j = 0; j < table_tiles; ++j) {
        noc_async_read_page(j, table, table_base + j * table_bytes);
    }
    noc_async_read_page(0, sinks, sinks_base);
    if constexpr (!ids_tiles) {
        noc_async_read_page(0, ids, ids_base);
    }
    if constexpr (fold) {
        noc_async_read_page(0, rt, get_write_ptr(cb_r_raw));
    }
    noc_async_read_barrier();
    if constexpr (fold) {
        // r as BFLOAT16, its rows past the heads and columns past K zeroed: they meet w's zero columns and must not be NaN
        cb_reserve_back(cb_r, 1);
        volatile tt_l1_ptr uint16_t * rb = reinterpret_cast<volatile tt_l1_ptr uint16_t *>(get_write_ptr(cb_r));
        const uint32_t raw = get_write_ptr(cb_r_raw);
        for (uint32_t row = 0; row < 32; ++row) {
            for (uint32_t col = 0; col < 32; ++col) {
                const uint32_t o = at(row, col);
                rb[o] = row < heads && col < k_width ? to_bf16(bits<r_bf16>(raw, o)) : 0;
            }
        }
        cb_push_back(cb_r, 1);
    }
    uint32_t sink[32];
    for (uint32_t h = 0; h < heads; ++h) {
        sink[h] = bits<sinks_bf16>(sinks_base, at(0, h));
    }

    for (uint32_t b = first; b < last; ++b) {
        noc_async_read_page(b, mask, mask_base);
        if constexpr (ids_tiles) {
            noc_async_read_page(b, ids, ids_base);
        }
        noc_async_read_barrier();
        if constexpr (!fold) {
            cb_reserve_back(cb_g, 1);
        } else {
            cb_reserve_back(cb_wg, 1);
        }
        cb_reserve_back(cb_s, 1);
        cb_reserve_back(cb_m, 1);
        volatile tt_l1_ptr uint32_t * g = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_g));
        volatile tt_l1_ptr uint32_t * s = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_s));
        volatile tt_l1_ptr uint32_t * m = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_m));
        volatile tt_l1_ptr uint32_t * id_words = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(ids_base);
        for (uint32_t c = 0; c < 32; ++c) {
            uint32_t p = ids_tiles ? id_words[at(0, c)] : id_words[b * 32 + c];
            p = p < positions ? p : positions - 1;
            uint32_t mv = bits<mask_bf16>(mask_base, at(0, c));
            if constexpr (decode_form) {
                if (mv == 0xFF800000u) {
                    mv = 0xF149F2CAu;   // -1e30
                }
            }
            if constexpr (fold) {
                // column c of the block's w^T tile (BFLOAT16, rows = k): w's row p (zero past w's rows), rows past K zero
                volatile tt_l1_ptr uint16_t * wg = reinterpret_cast<volatile tt_l1_ptr uint16_t *>(get_write_ptr(cb_wg));
                const uint32_t src = table_base + (p >> 5) * table_bytes;
                for (uint32_t k = 0; k < 32; ++k) {
                    wg[at(k, c)] = p < w_rows && k < k_width ? to_bf16(bits<table_bf16>(src, at(p & 31, k))) : 0;
                }
            }
            const uint32_t tile = table_base + (p >> 5) * table_bytes, pc = p & 31;
            for (uint32_t h = 0; h < heads; ++h) {
                const uint32_t o = at(h, c);
                if constexpr (!fold) {
                    g[o] = bits<table_bf16>(tile, at(h, pc));
                }
                s[o] = sink[h];
                m[o] = mv;
            }
        }
        if constexpr (decode_form) {
            for (uint32_t h = heads; h < 32; ++h) {
                for (uint32_t c = 0; c < 32; ++c) {
                    const uint32_t o = at(h, c);
                    if constexpr (!fold) {
                        g[o] = 0;
                    }
                    s[o] = 0;
                    m[o] = 0;
                }
            }
        }
        if constexpr (!fold) {
            cb_push_back(cb_g, 1);
        } else {
            cb_push_back(cb_wg, 1);
        }
        cb_push_back(cb_s, 1);
        cb_push_back(cb_m, 1);
    }
}
