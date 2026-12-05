// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// Copy logical row-major planes out of a possibly padded TT host buffer while
// converting every source element to the intermediate FP32 representation used
// by GGML quantizers. Separate outer and plane strides avoid walking through
// middle-dimension padding between outer slices.
template <typename SrcType, typename Adapter>
inline void ggml_metalium_copy_strided_blocks_to_float(
    float * dst,
    const SrcType * src,
    size_t outer_count,
    size_t plane_count,
    size_t block_size,
    size_t outer_stride,
    size_t plane_stride,
    Adapter adapt)
{
    for (size_t outer = 0; outer < outer_count; ++outer) {
        for (size_t plane = 0; plane < plane_count; ++plane) {
            const size_t dst_base = (outer * plane_count + plane) * block_size;
            const size_t src_base = outer * outer_stride + plane * plane_stride;
            for (size_t element = 0; element < block_size; ++element) {
                dst[dst_base + element] = adapt(src[src_base + element]);
            }
        }
    }
}

// Widen the n BF16 values held in the upper half of dst (bytes [2n, 4n)) to F32 across all of dst, in place. The
// forward pass never overwrites a value it has yet to read: a chunk is loaded before it is stored, and the F32 bytes
// of elements [0, k) end at 4k <= 2n + 2k, where the BF16 value k starts, for every k <= n; a chunk is copied out
// before it is widened.
inline void ggml_metalium_widen_bf16_in_place(float * dst, size_t n)
{
    // chunks through ggml's (vectorized) row conversion
    constexpr size_t CHUNK = 2048;
    const std::byte * half = reinterpret_cast<const std::byte *>(dst) + 2 * n;
    ggml_bf16_t narrow[CHUNK];
    for (size_t i = 0; i < n; i += CHUNK) {
        const size_t k = n - i < CHUNK ? n - i : CHUNK;
        memcpy(narrow, half + 2 * i, 2 * k);
        ggml_bf16_to_fp32_row(narrow, dst + i, static_cast<int64_t>(k));
    }
}

// Gather the elements of a strided GGML tensor (shape ne, byte strides nb) into logical
// row-major order. Whole rows are copied when the innermost stride is the element size, so a
// permuted or gap-padded layout becomes a plain contiguous block of ggml_nelements elements.
inline void ggml_metalium_pack_strided_elements(
    std::byte * dst,
    const std::byte * src,
    const int64_t * ne,
    const size_t * nb,
    size_t element_size)
{
    for (int64_t i3 = 0; i3 < ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < ne[1]; ++i1) {
                const std::byte * row = src + i1 * nb[1] + i2 * nb[2] + i3 * nb[3];
                if (nb[0] == element_size) {
                    memcpy(dst, row, ne[0] * element_size);
                } else {
                    for (int64_t i0 = 0; i0 < ne[0]; ++i0) {
                        memcpy(dst + i0 * element_size, row + i0 * nb[0], element_size);
                    }
                }
                dst += ne[0] * element_size;
            }
        }
    }
}

// The inverse: spread logically ordered elements back into a strided GGML layout.
inline void ggml_metalium_scatter_strided_elements(
    std::byte * dst,
    const std::byte * src,
    const int64_t * ne,
    const size_t * nb,
    size_t element_size)
{
    for (int64_t i3 = 0; i3 < ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < ne[1]; ++i1) {
                std::byte * row = dst + i1 * nb[1] + i2 * nb[2] + i3 * nb[3];
                if (nb[0] == element_size) {
                    memcpy(row, src, ne[0] * element_size);
                } else {
                    for (int64_t i0 = 0; i0 < ne[0]; ++i0) {
                        memcpy(row + i0 * nb[0], src + i0 * element_size, element_size);
                    }
                }
                src += ne[0] * element_size;
            }
        }
    }
}

// A type ggml holds encoded and converts through its to_float and its quantizer: every quantized type and the 8-bit float.
inline bool ggml_metalium_encoded_type(ggml_type type)
{
    return (int) type >= 0 && type < GGML_TYPE_COUNT && (ggml_is_quantized(type) || ggml_type_size(type) == 1) &&
        ggml_blck_size(type) > 0 && ggml_get_type_traits(type)->to_float != nullptr;
}

// Re-quantizes read-back rows with ggml's general quantizer. Uniform importance weights only where the type's
// quantizer requires an importance matrix (the device holds no importance information); every other type takes
// ggml's own weighting, as its plain row quantizer does. Returns the bytes written.
inline size_t ggml_metalium_requantize_rows(ggml_type type, const float * src, void * dst, int64_t nrows, int64_t n_per_row)
{
    GGML_ASSERT(ggml_metalium_encoded_type(type) && nrows >= 0 && n_per_row > 0 && n_per_row % ggml_blck_size(type) == 0);
    std::vector<float> uniform;
    if (ggml_quantize_requires_imatrix(type)) {
        uniform.assign((size_t) n_per_row, 1.0f);
    }
    return ggml_quantize_chunk(type, src, dst, 0, nrows, n_per_row, uniform.empty() ? nullptr : uniform.data());
}

// The element formats a plain tiled device tensor's pages hold, as the page readback unpacks them: BFLOAT16, FLOAT32,
// or a block float (BFLOAT8_B, BFLOAT4_B) unpacked to floats. Spelled out so this header needs no tt-metal.
enum class ggml_metalium_page_format { bfloat16, float32, block_float };

// How the page readback turns pages of `format` into `type`'s bytes, the conversion the whole readback makes of the
// same pair: `elements` writes ggml's elements straight (BF16 copied; F32 copied, widened from BF16 or taken from a
// block float's unpacked values, each a BF16 value as the whole readback's typecast gives it), `floats` goes through
// ggml's converter (F16 and the block types), `none` is a pair the page readback declines (BF16 of FLOAT32 or of a
// block float, an integer type): its readback recovers as every transfer does.
enum class ggml_metalium_page_conversion { none, elements, floats };

inline ggml_metalium_page_conversion ggml_metalium_page_readback_conversion(ggml_type type, ggml_metalium_page_format format)
{
    if (type == GGML_TYPE_F32 || (type == GGML_TYPE_BF16 && format == ggml_metalium_page_format::bfloat16)) {
        return ggml_metalium_page_conversion::elements;
    }
    if (type == GGML_TYPE_F16 || ggml_metalium_encoded_type(type)) {
        return ggml_metalium_page_conversion::floats;
    }
    return ggml_metalium_page_conversion::none;
}
