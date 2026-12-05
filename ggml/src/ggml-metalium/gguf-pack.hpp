// SPDX-License-Identifier: MIT

// Layout-only repack of GGUF weight blocks into the records the Blackhole GGUF decoder reads (the C++ twin of
// gguf-llk harness fmt_prepare.py parse + build): bits move, the size stays the native GGUF size.
//
// Records of an [N, K] tensor: for each N tile of 32 rows, for each group of G K-tiles: the scale page (scale_rows * 64
// bytes) then G / cpp codes pages (code_bytes each), except that a group with one codes page stores it first and the
// scale page after it. The records of rows [32 i, 32 j) sit where those rows' GGUF bytes sit, so N tiles (and
// threads) pack independently.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// fmt_prepare.FMT
struct gguf_format {
    const char * name;
    int          id;          // decoder format id (meta.txt field 1)
    int          ggml_type;
    int          blk;         // elements per GGUF block
    int          bb;          // bytes per GGUF block
    int          G;           // K tiles per group (one scale page)
    int          cpp;         // K tiles per codes page
    int          code_bytes;  // bytes per codes page
    int          scale_rows;  // 64-byte rows per scale page
    int          page_rows;   // rows of the decoder's L1 page
};

extern const gguf_format gguf_formats[25];

// nullptr: the decoder has no format for this ggml type.
const gguf_format * gguf_format_of(int ggml_type);

// The records size of an [N, K] tensor (== its GGUF bytes); 0 if the decoder cannot take that shape: N % 32 == 0,
// K % (32 G) == 0 and K % blk == 0.
size_t gguf_records_size(int ggml_type, int64_t N, int64_t K);

// The K the records of a K-wide row take: K itself when the decoder's groups tile it, else K zero-padded up to whole
// groups (the zero blocks decode to zeros); 0 when K is not whole blocks of the type or the type has no decoder format.
int64_t gguf_records_k(int ggml_type, int64_t K);

// blocks: the tensor's GGUF bytes, N rows of K / blk blocks; records: gguf_records_size bytes.
void gguf_pack(int ggml_type, const uint8_t * blocks, int64_t N, int64_t K, uint8_t * records);

// The records of groups [g0, g1) of N tile nt (rows 32 nt ..) alone, the bytes gguf_pack writes at offset
// (nt * groups + g0) * group bytes (groups = K / (32 G)); out: (g1 - g0) group bytes. Thread safe.
void gguf_pack_groups(int ggml_type, const uint8_t * blocks, int64_t N, int64_t K, int64_t nt, int64_t g0, int64_t g1,
                      uint8_t * out);

// gguf_pack's inverse: records of an [N, K] tensor back to its GGUF bytes. The packer only moves bits; a format whose
// packer does not map every bit to one place has no inverse (gguf_unpack_refusal).
void gguf_unpack(int ggml_type, const uint8_t * records, int64_t N, int64_t K, uint8_t * blocks);

// Why gguf_unpack cannot take this type; nullptr when it can.
const char * gguf_unpack_refusal(int ggml_type);

// TQ1_0 blocks -> TQ2_0 blocks of the same values: each element's trit as TQ2_0's 2-bit code, d kept, so ggml's
// dequantize_row_tq2_0 of the result is its dequantize_row_tq1_0 of the input bit for bit. count: blocks.
void gguf_tq1_0_to_tq2_0(const uint8_t * blocks, int64_t count, uint8_t * out);

// TQ2_0 blocks -> TQ1_0 blocks of the same values, as ggml's quantize_row_tq1_0_ref encodes them. The inverse of
// gguf_tq1_0_to_tq2_0 for blocks in that encoding (gguf_tq1_0_is_canonical); every code must be 0, 1 or 2.
void gguf_tq2_0_to_tq1_0(const uint8_t * blocks, int64_t count, uint8_t * out);

// Whether TQ1_0 blocks come back from gguf_tq1_0_to_tq2_0 then gguf_tq2_0_to_tq1_0 byte for byte.
bool gguf_tq1_0_is_canonical(const uint8_t * blocks, int64_t count);

// The codebook formats' level table (fmt_prepare.level_table, the bytes of table.bin): entry -> the level codes of its
// elements, element i at bits w i. Empty for formats without a grid.
std::vector<uint16_t> gguf_level_table(int ggml_type);
