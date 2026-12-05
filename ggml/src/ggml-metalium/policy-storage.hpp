// SPDX-License-Identifier: MIT

#pragma once

#include "policy-switches.hpp"

// Device storage follows the type: float types as BFLOAT16 (F32 also FLOAT32 under the SWIGLU contract), I32 as UINT32,
// block-quantized types with to_float as BFLOAT8_B or BFLOAT4_B; anything else has none.
enum class ggml_metalium_storage_class {
    bfloat16,
    uint32,
    block_float,
    none,
};

inline ggml_metalium_storage_class ggml_metalium_storage_class_of(ggml_type type)
{
    if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
        return ggml_metalium_storage_class::bfloat16;
    }
    if (type == GGML_TYPE_I32) {
        return ggml_metalium_storage_class::uint32;
    }
    if (ggml_metalium_encoded_type(type)) {
        return ggml_metalium_storage_class::block_float;
    }
    return ggml_metalium_storage_class::none;
}

inline bool ggml_metalium_block_float_type(ggml_type type)
{
    return ggml_metalium_storage_class_of(type) == ggml_metalium_storage_class::block_float;
}

inline const char * ggml_metalium_storage_refusal(ggml_type type)
{
    if (ggml_metalium_storage_class_of(type) != ggml_metalium_storage_class::none) {
        return nullptr;
    }
    if ((int) type < 0 || type >= GGML_TYPE_COUNT) {
        return "not a ggml type";
    }
    if (ggml_is_quantized(type)) {
        return "ggml has no dequantize function for this type (a dot-product activation format, never a GGUF weight)";
    }
    if (ggml_blck_size(type) == 0) {
        return "removed from ggml";
    }
    switch (type) {
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I64:
            return "no device tile format for this integer width (I32 is the index type)";
        case GGML_TYPE_F64:
            return "no 64-bit float format on the device";
        default:
            return "no device format for this type";
    }
}

// ggml's type name in upper case is the enum suffix (q4_K -> Q4_K); GGML_METALIUM_<name>_STORAGE_DTYPE fixes the
// storage.
inline std::string ggml_metalium_type_name_upper(ggml_type type)
{
    std::string name(ggml_type_name(type));
    for (char & c : name) {
        c = (char) std::toupper((unsigned char) c);
    }
    return name;
}

// The device's block-float store as tt-metal packs it: the 16 values of a tile face row share the exponent of the
// largest; mantissas are shifted down by the exponent gap and rounded to nearest even to mantissa_bits (7 for
// BFLOAT8_B, 3 for BFLOAT4_B); zero or denormal packs as zero, a round-up past the field saturates.
constexpr uint32_t GGML_METALIUM_BLOCK_FLOAT_GROUP = 16;
constexpr uint32_t GGML_METALIUM_BFLOAT8_B_MANTISSA_BITS = 7;
constexpr uint32_t GGML_METALIUM_BFLOAT4_B_MANTISSA_BITS = 3;

inline uint32_t ggml_metalium_block_float_code(float value, uint32_t shared_exp, uint32_t mantissa_bits)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t exp = (bits >> 23) & 0xffu, gap = std::max(shared_exp, exp) - exp;
    const uint32_t shift = 24 - mantissa_bits, tie = 1u << (shift - 1);
    uint32_t mantissa = (1u << 23) | (bits & 0x7fffffu);
    mantissa = gap < 24 ? mantissa >> gap : 0u;
    const uint32_t round_value = mantissa & ((1u << shift) - 1);
    mantissa >>= shift;
    mantissa += (uint32_t) (round_value > tie) | ((uint32_t) (round_value == tie) & mantissa & 1u);
    mantissa = std::min(mantissa, (1u << mantissa_bits) - 1);
    return exp == 0 || mantissa == 0 ? 0u : ((bits >> 31) << mantissa_bits) | mantissa;
}

inline float ggml_metalium_block_float_store_value(float value, uint32_t shared_exp, uint32_t mantissa_bits)
{
    const uint32_t code = ggml_metalium_block_float_code(value, shared_exp, mantissa_bits);
    const uint32_t mantissa = code & ((1u << mantissa_bits) - 1);
    if (mantissa == 0) {
        return 0.0f;
    }
    const float magnitude = std::ldexp((float) mantissa, (int) shared_exp - 127 - (int) (mantissa_bits - 1));
    return (code >> mantissa_bits) != 0 ? -magnitude : magnitude;
}

inline uint32_t ggml_metalium_block_float_shared_exponent(const float * values, size_t count)
{
    uint32_t shared_exp = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &values[i], sizeof(bits));
        shared_exp = std::max(shared_exp, (bits >> 23) & 0xffu);
    }
    return shared_exp;
}

// The value class of every device activation: BFLOAT16 rounded to nearest even, denormals to zero; NaN and infinity
// pass.
inline float ggml_metalium_round_to_bfloat16(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t exp = (bits >> 23) & 0xffu;
    if (exp == 0xffu) {
        return value;
    }
    if (exp == 0) {
        return 0.0f;
    }
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    float rounded;
    std::memcpy(&rounded, &bits, sizeof(rounded));
    return rounded;
}

// Weight-leaf stores by tile size: 576 B BFLOAT4_B, 1088 B BFLOAT8_B, 2048 B BFLOAT16 (32x32 tile), spelled out so this
// header needs no tt-metal. FLOAT32 (4096 B) is the SWIGLU contract's leaf type.
enum class ggml_metalium_store {
    bfloat4_b,
    bfloat8_b,
    bfloat16,
};
constexpr uint64_t GGML_METALIUM_TILE_BYTES_BFLOAT4_B = 576;
constexpr uint64_t GGML_METALIUM_TILE_BYTES_BFLOAT8_B = 1088;
constexpr uint64_t GGML_METALIUM_TILE_BYTES_BFLOAT16 = 2048;
constexpr uint64_t GGML_METALIUM_TILE_BYTES_FLOAT32 = 4096;

inline constexpr uint64_t ggml_metalium_store_tile_bytes(ggml_metalium_store store)
{
    switch (store) {
        case ggml_metalium_store::bfloat4_b: return GGML_METALIUM_TILE_BYTES_BFLOAT4_B;
        case ggml_metalium_store::bfloat8_b: return GGML_METALIUM_TILE_BYTES_BFLOAT8_B;
        case ggml_metalium_store::bfloat16:  return GGML_METALIUM_TILE_BYTES_BFLOAT16;
    }
    return 0;
}

inline constexpr const char * ggml_metalium_store_name(ggml_metalium_store store)
{
    switch (store) {
        case ggml_metalium_store::bfloat4_b: return "BFLOAT4_B";
        case ggml_metalium_store::bfloat8_b: return "BFLOAT8_B";
        case ggml_metalium_store::bfloat16:  return "BFLOAT16";
    }
    return "";
}

inline ggml_metalium_store ggml_metalium_block_float_class_store(ggml_type type)
{
    return ggml_type_size(type) * 1024 <= GGML_METALIUM_TILE_BYTES_BFLOAT4_B * (uint64_t) ggml_blck_size(type)
        ? ggml_metalium_store::bfloat4_b : ggml_metalium_store::bfloat8_b;
}

inline float ggml_metalium_store_value(float value, uint32_t shared_exp, ggml_metalium_store store)
{
    switch (store) {
        case ggml_metalium_store::bfloat4_b:
            return ggml_metalium_block_float_store_value(value, shared_exp, GGML_METALIUM_BFLOAT4_B_MANTISSA_BITS);
        case ggml_metalium_store::bfloat8_b:
            return ggml_metalium_block_float_store_value(value, shared_exp, GGML_METALIUM_BFLOAT8_B_MANTISSA_BITS);
        case ggml_metalium_store::bfloat16:
            return ggml_metalium_round_to_bfloat16(value);
    }
    return value;
}

// A row rounded to the store's grid before upload: the device packer does not round to nearest (BFLOAT4_B truncates,
// BFLOAT8_B rounds half away from zero), so the host rounds first and the pack is exact. A trailing partial group is
// its own group (the device pads with zeros).
inline void ggml_metalium_round_row_to_store(float * row, size_t width, ggml_metalium_store store)
{
    if (store == ggml_metalium_store::bfloat16) {
        for (size_t i = 0; i < width; ++i) {
            row[i] = ggml_metalium_round_to_bfloat16(row[i]);
        }
        return;
    }
    for (size_t first = 0; first < width; first += GGML_METALIUM_BLOCK_FLOAT_GROUP) {
        const size_t count = std::min<size_t>(GGML_METALIUM_BLOCK_FLOAT_GROUP, width - first);
        const uint32_t shared_exp = ggml_metalium_block_float_shared_exponent(row + first, count);
        for (size_t i = first; i < first + count; ++i) {
            row[i] = ggml_metalium_store_value(row[i], shared_exp, store);
        }
    }
}

// A block-float store's device tiles packed on the host: tile rows [first, last) of row-major height x width matrices
// laid end to end, zero-padded to whole 32 x 32 tiles. A tile is 16 words of shared exponents, then the codes (4
// BFLOAT8_B or 8 BFLOAT4_B per word, first in the low bits) over its face rows in face order.
template <uint32_t mantissa_bits>
inline void ggml_metalium_pack_block_float_tiles_of(const float * values, size_t height, size_t width, size_t first,
                                                    size_t last, uint32_t * out)
{
    constexpr ggml_metalium_store store = mantissa_bits == GGML_METALIUM_BFLOAT4_B_MANTISSA_BITS ? ggml_metalium_store::bfloat4_b
                                                                                                 : ggml_metalium_store::bfloat8_b;
    constexpr size_t group = GGML_METALIUM_BLOCK_FLOAT_GROUP, face_rows = 64, exponent_words = face_rows / 4;
    constexpr uint32_t code_bits = mantissa_bits + 1, codes_per_word = 32 / code_bits;
    constexpr size_t tile_words = ggml_metalium_store_tile_bytes(store) / sizeof(uint32_t);
    const size_t tiles_high = (height + 31) / 32, tiles_wide = (width + 31) / 32;
    float padded[group], rounded[group];
    for (size_t t = first; t < last; ++t) {
        const float * matrix = values + t / tiles_high * height * width;
        const size_t row0 = t % tiles_high * 32;
        for (size_t tc = 0; tc < tiles_wide; ++tc) {
            const bool edge = row0 + 32 > height || tc * 32 + 32 > width;
            uint32_t * tile = out + (t * tiles_wide + tc) * tile_words;
            std::fill(tile, tile + exponent_words, 0u);
            for (size_t n = 0; n < face_rows; ++n) {
                const size_t r = row0 + n / 32 * 16 + n % 16, c0 = tc * 32 + n / 16 % 2 * 16;
                const float * src = padded;
                if (edge) {
                    for (size_t j = 0; j < group; ++j) {
                        padded[j] = r < height && c0 + j < width ? matrix[r * width + c0 + j] : 0.0f;
                    }
                } else {
                    src = matrix + r * width + c0;
                }
                uint32_t shared_exp = ggml_metalium_block_float_shared_exponent(src, group);
                if (shared_exp == 0xffu || (shared_exp != 0 && shared_exp < mantissa_bits)) {
                    std::copy_n(src, group, rounded);
                    ggml_metalium_round_row_to_store(rounded, group, store);
                    src = rounded;
                    shared_exp = ggml_metalium_block_float_shared_exponent(src, group);
                }
                tile[n / 4] |= shared_exp << (8 * (n % 4));
                uint32_t * codes = tile + exponent_words + n * (group / codes_per_word);
                for (size_t w = 0; w < group / codes_per_word; ++w) {
                    uint32_t word = 0;
                    for (uint32_t j = 0; j < codes_per_word; ++j) {
                        word |= ggml_metalium_block_float_code(src[w * codes_per_word + j], shared_exp, mantissa_bits) << (code_bits * j);
                    }
                    codes[w] = word;
                }
            }
        }
    }
}

inline void ggml_metalium_pack_block_float_tiles(const float * values, size_t height, size_t width, ggml_metalium_store store,
                                                 size_t first, size_t last, uint32_t * out)
{
    GGML_ASSERT(store != ggml_metalium_store::bfloat16 && height > 0 && width > 0);
    if (store == ggml_metalium_store::bfloat4_b) {
        ggml_metalium_pack_block_float_tiles_of<GGML_METALIUM_BFLOAT4_B_MANTISSA_BITS>(values, height, width, first, last, out);
    } else {
        ggml_metalium_pack_block_float_tiles_of<GGML_METALIUM_BFLOAT8_B_MANTISSA_BITS>(values, height, width, first, last, out);
    }
}

inline void ggml_metalium_expert_to_stack_order_unrounded(float * expert, size_t rows, size_t width, std::vector<float> & scratch,
                                                          size_t fold = 1)
{
    scratch.assign(expert, expert + rows * width);
    const size_t fold_rows = width / fold, stack_width = rows * fold;
    constexpr size_t block = 32;   // a tile edge: both sides of the transpose stay in cache
    for (size_t r0 = 0; r0 < rows; r0 += block) {
        for (size_t c0 = 0; c0 < width; c0 += block) {
            const size_t r1 = std::min(rows, r0 + block), c1 = std::min(width, c0 + block);
            for (size_t c = c0; c < c1; ++c) {
                for (size_t r = r0; r < r1; ++r) {
                    expert[(c % fold_rows) * stack_width + (c / fold_rows) * rows + r] = scratch[r * width + c];
                }
            }
        }
    }
}

inline void ggml_metalium_expert_to_stack_order(float * expert, size_t rows, size_t width, ggml_metalium_store store,
                                                std::vector<float> & scratch, size_t fold = 1)
{
    ggml_metalium_expert_to_stack_order_unrounded(expert, rows, width, scratch, fold);
    const size_t fold_rows = width / fold, stack_width = rows * fold;
    for (size_t c = 0; c < fold_rows; ++c) {
        ggml_metalium_round_row_to_store(expert + c * stack_width, stack_width, store);
    }
}

// A chip's image of each 2-D matrix of a weight (ne1 rows of ne0 values): image row j is source row rows[j] (-1: zero
// row), its columns the runs `cols` of (first, count) source columns (first -1: zeros), joined in order. A
// tensor-parallel shard is its chip's runs.
struct ggml_metalium_shard_image {
    std::vector<int64_t> rows;
    std::vector<std::pair<int64_t, int64_t>> cols;

    size_t width() const {
        size_t width = 0;
        for (const auto & run : cols) {
            width += static_cast<size_t>(run.second);
        }
        return width;
    }
};

inline ggml_metalium_shard_image ggml_metalium_whole_image(int64_t ne0, int64_t ne1)
{
    ggml_metalium_shard_image image;
    image.rows.resize(static_cast<size_t>(ne1));
    for (int64_t r = 0; r < ne1; ++r) {
        image.rows[static_cast<size_t>(r)] = r;
    }
    image.cols = { { 0, ne0 } };
    return image;
}

inline void ggml_metalium_cut_image_row(const float * source, const ggml_metalium_shard_image & image, float * out)
{
    for (const auto & [first, count] : image.cols) {
        if (source == nullptr || first < 0) {
            std::fill_n(out, count, 0.0f);
        } else {
            std::copy_n(source + first, count, out);
        }
        out += count;
    }
}

// Block-float tiles packed from quantized blocks for chips whose images take the same rows (`images`, into `outs`):
// each 32-row band is dequantized once, then each chip's columns are cut and packed, without a whole-tensor FP32 copy.
inline void ggml_metalium_pack_quantized_tiles(const void * blocks, ggml_type type, int64_t ne0, int64_t ne1,
                                               const std::vector<const ggml_metalium_shard_image *> & images,
                                               ggml_metalium_store store, size_t first, size_t last,
                                               const std::vector<uint32_t *> & outs, std::vector<float> & rows,
                                               std::vector<float> & band)
{
    const ggml_to_float_t to_float = ggml_get_type_traits(type)->to_float;
    GGML_ASSERT(to_float != nullptr && ne0 % ggml_blck_size(type) == 0 && !images.empty() && images.size() == outs.size());
    const std::vector<int64_t> & image_rows = images.front()->rows;
    const size_t row_bytes = ggml_row_size(type, ne0), height = image_rows.size(), tiles_high = (height + 31) / 32;
    rows.resize(32 * static_cast<size_t>(ne0));
    for (size_t t = first; t < last; ++t) {
        const char * matrix = static_cast<const char *>(blocks) + t / tiles_high * static_cast<size_t>(ne1) * row_bytes;
        const size_t row0 = t % tiles_high * 32, count = std::min<size_t>(32, height - row0);
        for (size_t j = 0; j < count; ++j) {
            const int64_t source = image_rows[row0 + j];
            if (source >= 0) {
                to_float(matrix + static_cast<size_t>(source) * row_bytes, rows.data() + j * ne0, ne0);
            }
        }
        for (size_t c = 0; c < images.size(); ++c) {
            const size_t width = images[c]->width();
            band.resize(count * width);
            for (size_t j = 0; j < count; ++j) {
                ggml_metalium_cut_image_row(image_rows[row0 + j] >= 0 ? rows.data() + j * ne0 : nullptr, *images[c], band.data() + j * width);
            }
            const size_t tile_row_words = (width + 31) / 32 * ggml_metalium_store_tile_bytes(store) / sizeof(uint32_t);
            ggml_metalium_pack_block_float_tiles(band.data(), count, width, store, 0, 1, outs[c] + t * tile_row_words);
        }
    }
}

inline void ggml_metalium_pack_quantized_expert_stack(const void * blocks, ggml_type type, int64_t ne0, int64_t ne1,
                                                      const std::vector<const ggml_metalium_shard_image *> & images, size_t fold,
                                                      ggml_metalium_store store, size_t first, size_t last,
                                                      const std::vector<uint32_t *> & outs, std::vector<float> & expert,
                                                      std::vector<float> & shard, std::vector<float> & scratch)
{
    const ggml_to_float_t to_float = ggml_get_type_traits(type)->to_float;
    GGML_ASSERT(to_float != nullptr && ne0 % ggml_blck_size(type) == 0 && fold > 0 && !images.empty() && images.size() == outs.size());
    const size_t expert_bytes = static_cast<size_t>(ne1) * ggml_row_size(type, ne0);
    expert.resize(static_cast<size_t>(ne1 * ne0));
    for (size_t e = first; e < last; ++e) {
        to_float(static_cast<const char *>(blocks) + e * expert_bytes, expert.data(), ne1 * ne0);
        for (size_t c = 0; c < images.size(); ++c) {
            const size_t rows = images[c]->rows.size(), width = images[c]->width();
            GGML_ASSERT(width % fold == 0);
            shard.resize(rows * width);
            for (size_t j = 0; j < rows; ++j) {
                const int64_t source = images[c]->rows[j];
                ggml_metalium_cut_image_row(source >= 0 ? expert.data() + static_cast<size_t>(source) * ne0 : nullptr, *images[c],
                                            shard.data() + j * width);
            }
            ggml_metalium_expert_to_stack_order_unrounded(shard.data(), rows, width, scratch, fold);
            const size_t height = width / fold, stack_width = rows * fold;
            const size_t expert_words = (height + 31) / 32 * ((stack_width + 31) / 32) * ggml_metalium_store_tile_bytes(store) / sizeof(uint32_t);
            ggml_metalium_pack_block_float_tiles(shard.data(), height, stack_width, store, 0, (height + 31) / 32, outs[c] + e * expert_words);
        }
    }
}

// Whether a table of `type` in `store` is the type's exact dequantization (up to BFLOAT16 rounding), probed with a
// deterministic sweep of random blocks: a value is exact only if its significant bits below the group's largest
// exponent fit the mantissa, so power-of-two block scales pass BFLOAT8_B (MXFP4 alone) and floating-point scales fail.
// Cached per type and store.
inline bool ggml_metalium_store_exact(ggml_type type, ggml_metalium_store store)
{
    switch (ggml_metalium_storage_class_of(type)) {
        case ggml_metalium_storage_class::bfloat16:
            return store == ggml_metalium_store::bfloat16;
        case ggml_metalium_storage_class::block_float:
            break;
        default:
            return false;
    }
    // 0 undecided, 1 exact, -1 not; the probe is deterministic, so a second writer stores the same value
    static std::atomic<int8_t> decided[3][GGML_TYPE_COUNT];
    std::atomic<int8_t> & slot = decided[(int) store][type];
    const int8_t known = slot.load(std::memory_order_relaxed);
    if (known != 0) {
        return known > 0;
    }
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    constexpr size_t blocks_per_row = 16;   // 16 blocks make a row a whole number of groups for any block size
    constexpr size_t rows = 128;
    const size_t row_values = (size_t) traits->blck_size * blocks_per_row;
    std::vector<uint8_t> row_bytes(traits->type_size * blocks_per_row);
    std::vector<float> values(row_values);
    uint64_t state = 0x9e3779b97f4a7c15ull ^ ((uint64_t) type << 32);
    auto next_word = [&state]() {   // splitmix64
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    };
    bool exact = true;
    size_t checked = 0;
    for (size_t row = 0; row < rows && exact; ++row) {
        for (size_t i = 0; i < row_bytes.size(); i += 8) {
            const uint64_t word = next_word();
            for (size_t b = 0; b < 8 && i + b < row_bytes.size(); ++b) {
                row_bytes[i + b] = (uint8_t) (word >> (8 * b));
            }
        }
        traits->to_float(row_bytes.data(), values.data(), (int64_t) row_values);
        bool finite = true;
        for (float v : values) {
            finite &= std::isfinite(v);
        }
        if (!finite) {
            continue;
        }
        ++checked;
        for (size_t group = 0; group < row_values && exact; group += GGML_METALIUM_BLOCK_FLOAT_GROUP) {
            const uint32_t shared_exp =
                ggml_metalium_block_float_shared_exponent(values.data() + group, GGML_METALIUM_BLOCK_FLOAT_GROUP);
            for (size_t i = group; i < group + GGML_METALIUM_BLOCK_FLOAT_GROUP; ++i) {
                if (ggml_metalium_store_value(values[i], shared_exp, store) != ggml_metalium_round_to_bfloat16(values[i])) {
                    exact = false;
                    break;
                }
            }
        }
    }
    exact = exact && checked > 0;
    slot.store(exact ? 1 : -1, std::memory_order_relaxed);
    return exact;
}

// The store of a block-float type no override names: BFLOAT4_B for a type of at most 4.5 bits per weight whose values
// BFLOAT8_B does not hold exactly, and for Q5_K; BFLOAT8_B otherwise (MXFP4 is exact in it).
inline ggml_metalium_store ggml_metalium_block_float_rule_store(ggml_type type)
{
    if (type == GGML_TYPE_Q5_K) {
        return ggml_metalium_store::bfloat4_b;
    }
    return ggml_metalium_block_float_class_store(type) == ggml_metalium_store::bfloat4_b &&
           !ggml_metalium_store_exact(type, ggml_metalium_store::bfloat8_b)
        ? ggml_metalium_store::bfloat4_b : ggml_metalium_store::bfloat8_b;
}

inline ggml_metalium_store ggml_metalium_block_float_rule_store(ggml_type type, bool dense_beside_expert_stacks)
{
    const ggml_metalium_store store = ggml_metalium_block_float_rule_store(type);
    return dense_beside_expert_stacks && store == ggml_metalium_store::bfloat4_b ? ggml_metalium_store::bfloat8_b : store;
}

inline bool ggml_metalium_admits_stored_type(ggml_type type, const ggml_metalium_admission & admission) {
    if (type == GGML_TYPE_F32 || type == GGML_TYPE_I32 || ggml_metalium_block_float_type(type)) {
        return true;
    }
    return (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) &&
        ggml_metalium_arch_admits(admission, ggml_metalium_arch_path::float16_activation);
}

inline bool ggml_metalium_kv_type_admitted(ggml_type type, bool device_resident) {
    return device_resident &&
        (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16);
}

inline bool ggml_metalium_is_view(const ggml_tensor * tensor)
{
    return tensor->view_src != nullptr || tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE ||
        tensor->op == GGML_OP_PERMUTE || tensor->op == GGML_OP_TRANSPOSE;
}

// SUM runs as ttnn::sum over every dimension of the realized operand. A view whose ne[0] is not its innermost stride (a
// PERMUTE or TRANSPOSE that moves dim 0) goes through the tiled WH transpose and sums wrong while CONT sums right, so
// every view that moves dim 0 is refused on both architectures. nullptr = admitted.
inline const char * ggml_metalium_sum_refusal(const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_SUM || tensor->src[0] == nullptr) {
        return "not a SUM node";
    }
    const ggml_tensor * source = tensor->src[0];
    if (source->nb[0] != ggml_type_size(source->type)) {
        return "a source whose ne[0] is not its innermost stride is realized through a WH transpose, whose "
               "all-dimension sum is wrong";
    }
    return nullptr;
}

// ttnn::update_cache's UPDATE program sizes its circular buffers on one core from the row width in tiles Wt (40 tiles
// per 32 columns, each priced at its operand's storage tile; the interims are Float16_b as no compute config is
// passed). A width over the L1 budget is refused because the program aborts at compile.
struct ggml_metalium_update_cache_tiles {
    uint32_t cache_tile_bytes = 0; // the destination's storage tile: the cache and output CBs
    uint32_t input_tile_bytes = 0; // the source's storage tile: the input CB
    bool fp32_dest_acc = false;    // the compute config: Float32 interims when set, Float16_b otherwise
};

inline uint64_t ggml_metalium_update_cache_cb_bytes(int64_t width, const ggml_metalium_update_cache_tiles & tiles)
{
    const uint64_t width_tiles = width <= 0 ? 1 : (static_cast<uint64_t>(width) + 31) / 32;
    constexpr uint64_t granularity = 1;      // min(2, cache batch): the predicate keeps the cache a matrix
    constexpr uint64_t input_tile_rows = 32; // B: the one-tile-row input's padded height
    const uint64_t interm_tile_bytes = tiles.fp32_dest_acc ? 4096 : 2048; // a Float32 / Float16_b tile
    return width_tiles * (2 * granularity * tiles.cache_tile_bytes + 2 * tiles.input_tile_bytes +
                          2 * (2 * granularity) * interm_tile_bytes + input_tile_rows * tiles.cache_tile_bytes);
}

// SET (src1 written into src0 at byte offset op_params[3]) runs as ttnn::update_cache with src0 as the cache: one row
// into one cache row (float tiles, batch 1, equal heads and widths). So src1 is a vector of src0's type and row width,
// src0 a stored matrix, the offset a whole row of src0, and the row program inside the L1 budget. nullptr = admitted.
inline const char * ggml_metalium_set_refusal(
        const ggml_tensor * tensor,
        uint64_t l1_budget_bytes,
        const ggml_metalium_update_cache_tiles & tiles)
{
    if (tensor == nullptr || tensor->op != GGML_OP_SET || tensor->src[0] == nullptr || tensor->src[1] == nullptr) {
        return "not a SET node";
    }
    const ggml_tensor * target = tensor->src[0];
    const ggml_tensor * source = tensor->src[1];
    std::array<int32_t, 5> params;
    std::memcpy(params.data(), tensor->op_params, sizeof(params));
    const int32_t offset = params[3];
    auto is_float = [](ggml_type type) {
        return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
    };
    if (!is_float(target->type) || !is_float(source->type)) {
        return "ttnn::update_cache writes float tiles";
    }
    if (source->type != target->type) {
        return "the source and destination must share a type (ggml copies rows of one type)";
    }
    if (ggml_n_dims(source) != 1) {
        return "the device writes one row: the source must be a vector";
    }
    if (source->ne[0] != target->ne[0]) {
        return "the source vector must span the destination's row width";
    }
    if (ggml_n_dims(target) > 2) {
        return "the destination must be a matrix (one row per write; no head or batch dimension)";
    }
    if (ggml_metalium_is_view(target)) {
        return "the destination must be a stored tensor, not a view (the write lands in its device storage)";
    }
    if (offset < 0 || static_cast<size_t>(offset) % target->nb[1] != 0) {
        return "the write must start at a row boundary of the destination (offset a multiple of its row stride)";
    }
    if (static_cast<size_t>(offset) + ggml_nbytes(source) > ggml_nbytes(target)) {
        return "the write must land inside the destination (offset plus the source's bytes within its bytes)";
    }
    if (ggml_metalium_update_cache_cb_bytes(target->ne[0], tiles) > l1_budget_bytes) {
        return "the row width's ttnn::update_cache circular buffers (2 cache, 2 input, 4 interim and 32 output tiles "
               "per 32 columns at the operands' storage tiles: the input's whole head is buffered) exceed the L1 "
               "budget";
    }
    return nullptr;
}

struct ggml_metalium_set_box {
    std::array<int64_t, GGML_MAX_DIMS> begin{};
};

// SET of a source box runs as ttnn::experimental::slice_write, which moves ROW_MAJOR rows and double-buffers a source
// row in L1 (one row must fit twice). Its reader shifts a row by the start's byte offset within the DRAM alignment with
// no room reserved, so only a single source row may shift. The in-place form needs src0 storage (not a view). F16 and
// BF16 have no CPU reference.
inline const char * ggml_metalium_set_box_refusal(
        const ggml_tensor * tensor,
        uint64_t l1_budget_bytes,
        uint32_t dram_alignment,
        uint32_t element_bytes,
        ggml_metalium_set_box * box)
{
    if (tensor == nullptr || tensor->op != GGML_OP_SET || tensor->src[0] == nullptr || tensor->src[1] == nullptr) {
        return "not a SET node";
    }
    const ggml_tensor * target = tensor->src[0];
    const ggml_tensor * source = tensor->src[1];
    auto is_float = [](ggml_type type) {
        return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
    };
    if (!is_float(target->type) || source->type != target->type) {
        return "the box write moves float rows of the destination's type";
    }
    if (ggml_nelements(source) == 0) {
        return "an empty source has no device tensor";
    }
    std::array<int32_t, 5> params;
    std::memcpy(params.data(), tensor->op_params, sizeof(params));
    const bool inplace = params[4] != 0;
    if (inplace && ggml_metalium_is_view(target)) {
        return "the in-place write lands in the destination's storage, which a view does not have";
    }
    if (!inplace && !ggml_is_contiguous(target)) {
        return "the copy form copies a contiguous destination";
    }
    const size_t element = ggml_element_size(target);
    if (params[3] < 0 || static_cast<size_t>(params[3]) % element != 0) {
        return "the offset must be a whole element of the destination";
    }
    std::array<int64_t, GGML_MAX_DIMS> begin{};
    int64_t rest = params[3] / static_cast<int64_t>(element);
    for (int dim = GGML_MAX_DIMS - 1; dim >= 0; --dim) {
        const int64_t stride = static_cast<int64_t>(target->nb[dim] / element);
        begin[dim] = rest / stride;
        rest %= stride;
        if (dim > 0 && source->ne[dim] > 1 && static_cast<size_t>(params[dim - 1]) != target->nb[dim]) {
            return "each source dimension must walk the destination's own dimension (the caller's stride is the "
                   "destination's)";
        }
        if (begin[dim] + source->ne[dim] > target->ne[dim]) {
            return "the source must fit inside the destination from the offset in every dimension (a vector does not "
                   "run on into the next row)";
        }
    }
    constexpr uint64_t max_read_bytes = 4096;
    const uint64_t row_bytes = static_cast<uint64_t>(source->ne[0]) * element_bytes;
    const uint64_t slot_bytes = (row_bytes + dram_alignment - 1) / dram_alignment * dram_alignment;
    if (2 * std::max(max_read_bytes, slot_bytes) > l1_budget_bytes) {
        return "a source row double-buffered by ttnn::experimental::slice_write exceeds the L1 budget";
    }
    if (ggml_nrows(source) > 1 &&
        static_cast<uint64_t>(begin[0]) * element_bytes % dram_alignment > slot_bytes - row_bytes) {
        return "the start's offset into the DRAM alignment exceeds a source row's padding: ttnn::experimental::slice_write "
               "shifts each row into the next row's slot";
    }
    if (box != nullptr) {
        box->begin = begin;
    }
    return nullptr;
}

// OUT_PROD runs as ttnn::outer, so only when both lengths sit in ne[0] (ne[1] would be a contraction, ne[2..3] a
// batch). A length-1 operand keeps the base rule's refusal. nullptr = admitted.
inline const char * ggml_metalium_outer_product_refusal(const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_OUT_PROD || tensor->src[0] == nullptr || tensor->src[1] == nullptr) {
        return "not an OUT_PROD node";
    }
    auto is_row_vector = [](const ggml_tensor * operand) {
        return operand->ne[0] > 1 && operand->ne[1] == 1 && operand->ne[2] == 1 && operand->ne[3] == 1;
    };
    if (!is_row_vector(tensor->src[0])) {
        return "ttnn::outer takes two vectors along ne[0]: src0 must be [m, 1, 1, 1], m > 1 (a length in ne[1] is a "
               "contraction, in ne[2] or ne[3] a batch)";
    }
    if (!is_row_vector(tensor->src[1])) {
        return "ttnn::outer takes two vectors along ne[0]: src1 must be [n, 1, 1, 1], n > 1 (a length in ne[1] is a "
               "contraction, in ne[2] or ne[3] a batch)";
    }
    return nullptr;
}

inline bool ggml_metalium_is_index_leaf_view(const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->type != GGML_TYPE_I64 || tensor->view_src == nullptr ||
        (tensor->op != GGML_OP_RESHAPE && tensor->op != GGML_OP_VIEW)) {
        return false;
    }
    const ggml_tensor * leaf = tensor->view_src;
    return leaf->op == GGML_OP_NONE && leaf->type == GGML_TYPE_I64 && tensor->view_offs == 0 &&
           ggml_nelements(tensor) == ggml_nelements(leaf) && ggml_is_contiguous(tensor) && ggml_is_contiguous(leaf);
}

// The untagged SET_ROWS runs as ttggml::scatter_tile_rows: rows converted to the storage dtype and written into the
// destination's tiles at the device-resident ids (I32 or I64, held narrowed to 32 bits). An id past the destination's
// rows writes nothing (the kernel reads ids unsigned). A write into an adopted KV root is the K/V writer's.
inline const char * ggml_metalium_row_scatter_refusal(const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_SET_ROWS || tensor->src[0] == nullptr || tensor->src[1] == nullptr ||
        tensor->src[2] == nullptr) {
        return "not a SET_ROWS node";
    }
    const ggml_tensor * rows = tensor->src[0];
    const ggml_tensor * ids = tensor->src[1];
    const ggml_tensor * destination = tensor->src[2];
    const ggml_tensor * storage = destination->view_src != nullptr ? destination->view_src : destination;
    if (rows->type != GGML_TYPE_F32 && rows->type != GGML_TYPE_F16 && rows->type != GGML_TYPE_BF16) {
        return "the rows must be F32, F16 or BF16";
    }
    if (ids->type != GGML_TYPE_I32 && ids->type != GGML_TYPE_I64) {
        return "the row ids must be I32 or I64";
    }
    if (ggml_metalium_block_float_type(destination->type)) {
        return "a block-float destination: a face row's 16 values share one exponent";
    }
    if (destination->type == GGML_TYPE_I32) {
        return "an I32 destination is held ROW_MAJOR as an index, not in the tiles the row scatter writes";
    }
    if (const char * refusal = ggml_metalium_storage_refusal(destination->type)) {
        return refusal;
    }
    if (ggml_nelements(storage) > (int64_t) UINT32_MAX || ggml_nelements(rows) > (int64_t) UINT32_MAX) {
        return "the destination's storage or the rows hold more than 2^32 values: the row scatter addresses them in "
               "32-bit element offsets";
    }
    if (destination->ne[1] > (int64_t) 1 << 31) {
        return "more than 2^31 destination rows: a negative I32 id, read unsigned, would name one";
    }
    return nullptr;
}

// The in-place write of `node` (CPY, or in-place SCALE or ROPE) into the persistent leaf behind its view, as
// ttggml::scatter_tile_rows writes it: values land at storage elements view_offs + i1 nb[1] + i2 nb[2] + i3 nb[3] in
// rows of ne[0]; a dim of one is dropped and a dim continuing the one before it joins it. Up to two strided dims past
// the row are the scatter's planes; with three the first is rows named by ids 0 .. rows - 1.
struct ggml_metalium_view_write {
    const char * refusal = nullptr;
    uint32_t width = 0;     // values per written row
    uint32_t rows = 0;      // ids of the index, 0 .. rows - 1
    uint32_t planes2 = 0;
    uint32_t planes3 = 0;
    uint32_t offset = 0;    // storage elements before row 0
    uint32_t stride1 = 0;   // storage elements between rows, planes2 and planes3
    uint32_t stride2 = 0;
    uint32_t stride3 = 0;
};

inline ggml_metalium_view_write ggml_metalium_view_write_of(const ggml_tensor * node)
{
    ggml_metalium_view_write write;
    const ggml_tensor * storage = node != nullptr ? node->view_src : nullptr;
    if (storage == nullptr || ggml_nelements(node) == 0) {
        write.refusal = "not a write of values into a view";
        return write;
    }
    if (storage->type != node->type ||
        (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_F16 && node->type != GGML_TYPE_BF16)) {
        write.refusal = "the row scatter writes F32, F16 or BF16 storage through a view of its type";
        return write;
    }
    const uint64_t element = ggml_type_size(node->type);
    if (!ggml_is_contiguous(storage) || ggml_nelements(storage) > (int64_t) UINT32_MAX ||
        ggml_nelements(node) > (int64_t) UINT32_MAX) {
        write.refusal = "the storage is not one contiguous run of at most 2^32 values";
        return write;
    }
    if (node->nb[0] != element || node->view_offs % element != 0) {
        write.refusal = "the view's rows are not contiguous runs of elements";
        return write;
    }
    std::array<uint64_t, GGML_MAX_DIMS> extent{};
    std::array<uint64_t, GGML_MAX_DIMS> stride{};
    int dims = 0;
    uint64_t end = node->view_offs / element + 1;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (node->nb[d] % element != 0) {
            write.refusal = "a stride of the view splits an element";
            return write;
        }
        const uint64_t ne = static_cast<uint64_t>(node->ne[d]);
        const uint64_t s = node->nb[d] / element;
        end += (ne - 1) * s;
        if (d > 0 && ne == 1) {
            continue;
        }
        if (dims > 0 && s == extent[dims - 1] * stride[dims - 1]) {
            extent[dims - 1] *= ne;
            continue;
        }
        extent[dims] = ne;
        stride[dims] = s;
        ++dims;
    }
    if (end > static_cast<uint64_t>(ggml_nelements(storage))) {
        write.refusal = "the view ends past its storage";
        return write;
    }
    write.width = static_cast<uint32_t>(extent[0]);
    write.offset = static_cast<uint32_t>(node->view_offs / element);
    write.rows = 1;
    write.planes2 = 1;
    write.planes3 = 1;
    if (dims == 4) {
        write.rows = static_cast<uint32_t>(extent[1]);
        write.stride1 = static_cast<uint32_t>(stride[1]);
    }
    const int plane = dims == 4 ? 2 : 1;
    if (dims > plane) {
        write.planes2 = static_cast<uint32_t>(extent[plane]);
        write.stride2 = static_cast<uint32_t>(stride[plane]);
    }
    if (dims > plane + 1) {
        write.planes3 = static_cast<uint32_t>(extent[plane + 1]);
        write.stride3 = static_cast<uint32_t>(stride[plane + 1]);
    }
    return write;
}

inline bool ggml_metalium_admits_view_realization(MetaliumViewRealization realization)
{
    return realization == MetaliumViewRealization::realizable ||
        realization == MetaliumViewRealization::packed_frame;
}

inline bool ggml_metalium_admits_scale(const ggml_tensor * tensor)
{
    return tensor != nullptr && tensor->op == GGML_OP_SCALE && tensor->type == GGML_TYPE_F32 &&
        tensor->src[0] != nullptr && tensor->src[0]->type == GGML_TYPE_F32;
}

// DSV4_HC_PRE runs as a multiply and a reduction over the streams; DSV4_HC_POST with the identity comb as a broadcast
// multiply and an add. A mixing comb stays on the CPU.
inline bool ggml_metalium_admits_dsv4_hc(const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->type != GGML_TYPE_F32) {
        return false;
    }
    return tensor->op == GGML_OP_DSV4_HC_PRE || (tensor->op == GGML_OP_DSV4_HC_POST && tensor->src[3] == nullptr);
}

// Whether a DSV4_HC node works on token rows [n_tokens, hc x n_embd]: the stream axis (hc < 32) on the tile rows pads
// every token to a 32-row tile, so prefill intermediates grow 32 / hc times; one token keeps the stream form.
inline bool ggml_metalium_dsv4_hc_token_rows(int64_t n_tokens, int64_t hc, int64_t n_embd)
{
    return n_tokens >= 32 && hc > 0 && hc < 32 && n_embd % 32 == 0;
}

inline bool ggml_metalium_hc_streams_shape(int64_t n_tokens, int64_t hc, int64_t n_embd)
{
    return ggml_metalium_dsv4_hc_token_rows(n_tokens, hc, n_embd) && hc >= 2 && n_tokens % 32 == 0;
}

// Why a recurrent store (a [row_width, row_count] leaf read by an I32-id gather or an SSM_SCAN) is not held as its row
// fold [1, rows, row_width / 32, 32]; nullptr for float rows of a tile-aligned width.
inline const char * ggml_metalium_rs_store_refusal(ggml_type type, uint32_t row_width, uint32_t row_count)
{
    if ((type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) || row_width == 0 || row_width % 32 != 0 ||
        row_count == 0) {
        return "the store must hold float rows of a width that is a multiple of 32";
    }
    return nullptr;
}

struct ggml_metalium_fold_rows {
    const ggml_tensor * storage = nullptr;
    uint64_t first = 0;
    uint64_t count = 0;
};

inline ggml_metalium_fold_rows ggml_metalium_fold_rows_of(const ggml_tensor * view)
{
    const ggml_tensor * storage = view != nullptr && view->op == GGML_OP_VIEW ? view->view_src : nullptr;
    if (storage == nullptr || storage->view_src != nullptr || storage->ne[2] != 1 || storage->ne[3] != 1 ||
        !ggml_is_contiguous(storage) || !ggml_is_contiguous(view) || storage->nb[1] == 0) {
        return {};
    }
    const uint64_t row = storage->nb[1];
    const uint64_t bytes = ggml_nbytes(view);
    if (bytes == 0 || bytes % row != 0 || view->view_offs % row != 0 ||
        view->view_offs / row + bytes / row > static_cast<uint64_t>(storage->ne[1])) {
        return {};
    }
    return {storage, view->view_offs / row, bytes / row};
}

// GGML_METALIUM_MOE_COMPUTE_EXPERTS_BF4 (default on; 0 turns it off): a Q6_K expert stack, which the storage rule holds
// BFLOAT8_B, is held BFLOAT4_B, the store moe_compute packs, so its layer takes moe_compute instead of the per-op path
// (Q4_K_M keeps ffn_down_exps Q6_K in a quarter to a half of the layers). Only where moe_compute can run: on Blackhole,
// with GGML_METALIUM_MOE_COMPUTE not switched off; never for a Q6_K store named by an override or held as GGUF records.
// Other expert types and every dense weight keep their store.
// The narrower expert store trades accuracy for decode speed.
inline bool ggml_metalium_expert_stack_bf4_requant(bool switch_on, ggml_metalium_arch_switch moe_compute_switch, bool blackhole,
                                                   ggml_type type, bool expert_stack, bool store_named)
{
    return switch_on && moe_compute_switch != ggml_metalium_arch_switch::off && blackhole && type == GGML_TYPE_Q6_K &&
           expert_stack && !store_named;
}
