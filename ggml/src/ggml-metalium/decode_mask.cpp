// SPDX-License-Identifier: MIT

#include <cstdlib>
#include "decode_mask.hpp"

#include <algorithm>
#include <cmath>

const char * ggml_metalium_decode_mask_reject_name(ggml_metalium_decode_mask_reject reject) {
    switch (reject) {
        case ggml_metalium_decode_mask_reject::NONE:         return "none";
        case ggml_metalium_decode_mask_reject::QUERY_LENGTH: return "query_length";
        case ggml_metalium_decode_mask_reject::HEAD_DIM:     return "head_dim";
        case ggml_metalium_decode_mask_reject::HEAD_RATIO:   return "head_ratio";
        case ggml_metalium_decode_mask_reject::SEQUENCE:     return "sequence";
        case ggml_metalium_decode_mask_reject::SUBBLOCK:     return "subblock";
    }
    return "unknown";
}

// Whether a matmul's subblocks cover `pnht` query-head tiles by `width` output tiles (tt-metal's sdpa_decode factory).
static bool sdpa_decode_subblocks_cover(uint32_t pnht, uint32_t width, uint32_t dst) {
    if (pnht == 0 || width == 0) {
        return false;
    }
    const uint32_t w = std::min(width, dst);
    const uint32_t h = w == width ? std::min(pnht, dst / w) : 1;
    return width % w == 0 && pnht % h == 0;
}

bool ggml_metalium_sdpa_decode_output_splits(uint32_t query_heads, uint32_t head_dim_v, uint32_t dst_tiles) {
    return sdpa_decode_subblocks_cover((query_heads + 31) / 32, head_dim_v / 32, dst_tiles);
}

bool ggml_metalium_sdpa_decode_k_chunk_splits(uint32_t query_heads, uint32_t k_chunk_rows, uint32_t dst_tiles) {
    const uint32_t pnht = (query_heads + 31) / 32;
    const uint32_t sk = k_chunk_rows / 32;
    auto power_of_two = [](uint32_t value) { return value != 0 && (value & (value - 1)) == 0; };
    // A power-of-two Sk makes the SUB_EXP and STATS granularities, min(Sk, dst), powers of two too.
    return k_chunk_rows % 32 == 0 && power_of_two(sk) && sdpa_decode_subblocks_cover(pnht, sk, dst_tiles) &&
        power_of_two(std::min(pnht * sk, dst_tiles));
}

// Rules follow tt-metal's ttnn sdpa_decode validator. The mask-side rules are enforced by the lowering:
//   an explicit mask only with is_causal=false
//   mask padded and logical head extent must equal Q's
//   unpaged: mask sequence extent must equal K's
//   k_chunk_size > 0 and mask sequence % k_chunk_size == 0
//   mask dtype BFLOAT16, BFLOAT8_B or BFLOAT4_B
ggml_metalium_decode_mask_reject ggml_metalium_explicit_decode_geometry_reject(
        int64_t head_dim,
        int64_t query_heads,
        int64_t kv_heads,
        int64_t query_length,
        int64_t sequence_length) {
    // decode Q is [1, B, NH, D]; Sq is the leading 1.
    if (query_length != 1) {
        return ggml_metalium_decode_mask_reject::QUERY_LENGTH;
    }
    // DHt = DH / TILE_WIDTH: a non-tile head dim would silently truncate. K/V head dim == Q's.
    if (head_dim <= 0 || head_dim % 32 != 0) {
        return ggml_metalium_decode_mask_reject::HEAD_DIM;
    }
    // K heads == V heads; GQA needs Q heads % KV heads == 0 (and BF16 Q, which realize_ggml_view provides).
    if (kv_heads <= 0 || query_heads <= 0 || query_heads % kv_heads != 0) {
        return ggml_metalium_decode_mask_reject::HEAD_RATIO;
    }
    // K/V batch must equal Q batch: each call presents one stream's chunks with that stream's query, one user.
    // k_chunk_size > 0, % 32 == 0 and K rows % k_chunk_size == 0; a user chunk must also be a power of two.
    static_assert(GGML_METALIUM_SDPA_DECODE_K_CHUNK % 32 == 0 &&
        (GGML_METALIUM_SDPA_DECODE_K_CHUNK & (GGML_METALIUM_SDPA_DECODE_K_CHUNK - 1)) == 0,
        "k-chunk must be a power of two multiple of the tile height");
    if (sequence_length <= 0 || sequence_length % GGML_METALIUM_SDPA_DECODE_K_CHUNK != 0) {
        return ggml_metalium_decode_mask_reject::SEQUENCE;
    }
    // tt-metal's sdpa_decode program factory constraints at the 32-row chunk.
    if (!ggml_metalium_sdpa_decode_output_splits(static_cast<uint32_t>(query_heads), static_cast<uint32_t>(head_dim)) ||
            !ggml_metalium_sdpa_decode_k_chunk_splits(static_cast<uint32_t>(query_heads), GGML_METALIUM_SDPA_DECODE_K_CHUNK)) {
        return ggml_metalium_decode_mask_reject::SUBBLOCK;
    }
    return ggml_metalium_decode_mask_reject::NONE;
}

std::optional<ggml_metalium_explicit_decode_mask_summary>
ggml_metalium_analyze_explicit_decode_mask(
        const std::vector<float> & values,
        const int64_t ne[GGML_MAX_DIMS],
        const char ** reason) {
    const char * refusal = nullptr;
    ggml_metalium_explicit_decode_mask_summary summary{0, 0, 0};
    if (ne[0] <= 0 || ne[1] != 1 || ne[2] != 1 || ne[3] != 1 ||
            values.size() != static_cast<size_t>(ne[0])) {
        refusal = "the mask is not one row of n_kv columns";
    }
    for (uint32_t i = 0; refusal == nullptr && i < static_cast<uint32_t>(values.size()); ++i) {
        const float value = values[i];
        if (value == 0.0f) {
            if (summary.visible_count == 0) {
                summary.first_visible = i;
            }
            summary.last_visible = i;
            ++summary.visible_count;
        } else if (!(std::isinf(value) && std::signbit(value))) {
            refusal = "the mask holds a value that is neither 0 nor -inf";
        }
    }
    if (refusal == nullptr && summary.visible_count == 0) {
        refusal = "the mask hides every row";
    }
    if (reason != nullptr) {
        *reason = refusal;
    }
    if (refusal != nullptr) {
        return std::nullopt;
    }
    return summary;
}

// sdpa_decode kernel facts: non-causal decode visits every chunk; each core owns a contiguous block of chunks; a core's
// first chunk seeds cur_max, so an all -inf chunk gives exp((-inf) - (-inf)) = NaN; later chunks rescale by
// exp(prev_max - cur_max) = 0, and NaN * 0 stays NaN.
// TTNN's own causal and sliding-window modes never visit a fully masked chunk;
// this plan restores that property for an explicit mask by presenting only the
// chunks that hold a visible row.
ggml_metalium_explicit_decode_row_plan ggml_metalium_plan_explicit_decode_rows(
        const std::vector<float> & values) {
    constexpr uint32_t chunk = GGML_METALIUM_SDPA_DECODE_K_CHUNK;
    const uint32_t rows = static_cast<uint32_t>(values.size());
    GGML_ASSERT(rows > 0 && rows % chunk == 0);
    const uint32_t chunks = rows / chunk;

    // Runs of consecutive chunks holding a visible row, in cache order.
    std::vector<ggml_metalium_explicit_decode_row_range> runs;
    for (uint32_t c = 0; c < chunks; ++c) {
        bool visible = false;
        for (uint32_t row = c * chunk; row < (c + 1) * chunk; ++row) {
            visible = visible || values[row] == 0.0f;
        }
        if (!visible) {
            continue;
        }
        if (!runs.empty() && runs.back().end == c * chunk) {
            runs.back().end += chunk;
        } else {
            runs.push_back({c * chunk, (c + 1) * chunk});
        }
    }
    GGML_ASSERT(!runs.empty());

    // Start after the longest gap; the gap across the end takes ties.
    size_t first = 0;
    uint32_t largest_gap = rows - runs.back().end + runs.front().begin;
    for (size_t i = 0; i + 1 < runs.size(); ++i) {
        const uint32_t gap = runs[i + 1].begin - runs[i].end;
        if (gap > largest_gap) {
            largest_gap = gap;
            first = i + 1;
        }
    }
    ggml_metalium_explicit_decode_row_plan plan;
    for (size_t i = 0; i < runs.size(); ++i) {
        const ggml_metalium_explicit_decode_row_range & range = runs[(first + i) % runs.size()];
        plan.ranges.push_back(range);
        plan.total_rows += range.end - range.begin;
    }
    return plan;
}

// Tile counts follow the factory's names: PNHt query-head tiles, DHt and vDHt head-dim
// tiles of K and V, Sk_chunk_t chunk tiles. A causal call with at most 16 query heads
// uses 16x32 tiles for Q, the mask, the scalars, the intermediates and the statistics
// K, V, the output and the column identity are always 32x32.
uint32_t ggml_metalium_sdpa_decode_cb_bytes(
        uint32_t head_dim,
        uint32_t head_dim_v,
        uint32_t query_heads,
        uint32_t k_chunk_rows,
        uint32_t cores_per_head,
        uint32_t batch,
        bool causal,
        bool window) {
    constexpr uint32_t full_tile = 32 * 32 * 2;
    constexpr uint32_t half_tile = 16 * 32 * 2;
    // c_8 and c_15: the INT32 position tensor's page, one entry per user, DRAM aligned.
    const uint32_t position_stick = std::max<uint32_t>(64, (4 * batch + 63) / 64 * 64);
    const uint32_t small_tile = causal && query_heads <= 16 ? half_tile : full_tile;
    const uint32_t dht = head_dim / 32;
    const uint32_t vdht = head_dim_v / 32;
    const uint32_t pnht = (query_heads + 31) / 32;
    const uint32_t sk_chunk_t = k_chunk_rows / 32;
    const uint32_t q_tiles = pnht * dht;
    const uint32_t k_tiles = sk_chunk_t * dht * 2;   // double buffered
    const uint32_t v_tiles = sk_chunk_t * vdht * 2;  // double buffered
    const uint32_t qk_tiles = pnht * sk_chunk_t;
    const uint32_t out_tiles = pnht * vdht;
    const uint32_t intermed_tiles = (out_tiles + 2 * pnht) * (cores_per_head - 1);
    return 2 * q_tiles * small_tile           // c_0 Q, c_10 tilized Q
        + (k_tiles + v_tiles) * full_tile     // c_1 K, c_2 V
        + 2 * qk_tiles * small_tile           // c_3 mask, c_24 QK^T
        + (2 + 11 * pnht) * small_tile        // c_5, c_12 scale; c_6, c_7, c_17, c_18, c_21, c_22, c_27..c_31 statistics
        + full_tile                           // c_11 column identity
        + 4 * out_tiles * small_tile          // c_23, c_25, c_26 intermediates, c_16 output statistics
        + out_tiles * full_tile               // c_20 output
        + intermed_tiles * small_tile         // c_19 cross-core reduction
        + (causal ? 2 * position_stick : 0)   // c_8, c_15 cur_pos
        + (window ? qk_tiles * small_tile : 0);  // c_13 sliding window mask (:584-586)
}

// Heads per core (several KV heads of one user on a core once the split falls below one) sizes no buffer.
uint32_t ggml_metalium_sdpa_decode_cores_per_head(uint32_t grid_cores, uint32_t kv_heads, uint32_t cap, uint32_t batch) {
    GGML_ASSERT(kv_heads > 0 && batch > 0);
    return std::max<uint32_t>(1, std::min(grid_cores, cap * batch * kv_heads) / batch / kv_heads);
}

// The wrapper's own chunk.
static uint32_t sdpa_decode_wrapper_k_chunk(uint32_t capacity) {
    return std::min<uint32_t>(512, capacity & (~capacity + 1));
}

uint32_t ggml_metalium_sdpa_decode_subblock_k_chunk(uint32_t head_dim_v, uint32_t query_heads, uint32_t capacity) {
    if (!ggml_metalium_sdpa_decode_output_splits(query_heads, head_dim_v)) {
        return 0;
    }
    const uint32_t largest = sdpa_decode_wrapper_k_chunk(capacity);
    for (uint32_t chunk = GGML_METALIUM_SDPA_DECODE_K_CHUNK; chunk <= largest; chunk *= 2) {
        if (ggml_metalium_sdpa_decode_k_chunk_splits(query_heads, chunk)) {
            return chunk;
        }
    }
    return 0;
}

std::optional<uint32_t> ggml_metalium_causal_decode_k_chunk(
        uint32_t head_dim,
        uint32_t head_dim_v,
        uint32_t query_heads,
        uint32_t kv_heads,
        uint32_t batch,
        uint32_t grid_cores,
        uint32_t capacity,
        uint32_t l1_budget,
        bool window) {
    if (l1_budget == 0 || grid_cores == 0 || kv_heads == 0 || capacity == 0) {
        return 0;
    }
    const uint32_t cores_per_head =
        ggml_metalium_sdpa_decode_cores_per_head(grid_cores, kv_heads, GGML_METALIUM_SDPA_DECODE_MAX_CORES_PER_HEAD, batch);
    const uint32_t wrapper_chunk = sdpa_decode_wrapper_k_chunk(capacity);
    if (ggml_metalium_sdpa_decode_output_splits(query_heads, head_dim_v) &&
            ggml_metalium_sdpa_decode_k_chunk_splits(query_heads, wrapper_chunk) &&
            ggml_metalium_sdpa_decode_cb_bytes(head_dim, head_dim_v, query_heads, wrapper_chunk, cores_per_head, batch, true,
                window) <= l1_budget) {
        return 0;
    }
    const uint32_t chunk = ggml_metalium_sdpa_decode_subblock_k_chunk(head_dim_v, query_heads, capacity);
    if (chunk != 0 &&
            ggml_metalium_sdpa_decode_cb_bytes(head_dim, head_dim_v, query_heads, chunk, cores_per_head, batch, true, window) <=
            l1_budget) {
        return chunk;
    }
    return std::nullopt;
}

std::optional<ggml_metalium_causal_decode_program> ggml_metalium_causal_decode_program_for(
        uint32_t head_dim,
        uint32_t head_dim_v,
        uint32_t query_heads,
        uint32_t kv_heads,
        uint32_t batch,
        uint32_t grid_cores,
        uint32_t capacity,
        uint32_t l1_budget,
        bool window) {
    if (l1_budget == 0) {
        return std::nullopt;
    }
    const std::optional<uint32_t> admitted = ggml_metalium_causal_decode_k_chunk(
        head_dim, head_dim_v, query_heads, kv_heads, batch, grid_cores, capacity, l1_budget, window);
    if (admitted.has_value()) {
        return ggml_metalium_causal_decode_program{*admitted, GGML_METALIUM_SDPA_DECODE_MAX_CORES_PER_HEAD};
    }
    // The fallback's k chunk on an MLA latent head: 128 rows where it splits the query heads and some cores-per-head cap fits L1 (GLM-4.7-Flash's MLA
    // decode: 40.3 -> 34.2 µs a call at 447 tokens of context, 86.0 -> 64.1 at 3959; 11.6 -> 19.8 at the first tokens: the
    // program is one per cache capacity, read over [0, P] with P on the device, so the chunk cannot follow the position);
    // else the smallest chunk that splits. GGML_METALIUM_CAUSAL_DECODE_K_CHUNK (32, 64, 128 or 256) overrides the 128.
    static const uint32_t chunk_set = [] {
        const char * v = std::getenv("GGML_METALIUM_CAUSAL_DECODE_K_CHUNK");
        const int n = v != nullptr ? std::atoi(v) : 128;
        return (n == 32 || n == 64 || n == 128 || n == 256) ? static_cast<uint32_t>(n) : 128u;
    }();
    // measured on GLM-4.7-Flash's MLA latent head only (one KV head, K 576 with V its 512 prefix): any other shape keeps the
    // smallest chunk that splits
    const bool mla_latent = kv_heads == 1 && head_dim == 576 && head_dim_v == 512;
    if (mla_latent && chunk_set > GGML_METALIUM_SDPA_DECODE_K_CHUNK && chunk_set <= capacity && capacity % chunk_set == 0 &&
            ggml_metalium_sdpa_decode_output_splits(query_heads, head_dim_v) &&
            ggml_metalium_sdpa_decode_k_chunk_splits(query_heads, chunk_set)) {
        for (uint32_t cap = GGML_METALIUM_SDPA_DECODE_MAX_CORES_PER_HEAD / 2; cap >= 1; cap /= 2) {
            if (ggml_metalium_sdpa_decode_cb_bytes(head_dim, head_dim_v, query_heads, chunk_set,
                    ggml_metalium_sdpa_decode_cores_per_head(grid_cores, kv_heads, cap, batch), batch, true, window) <= l1_budget) {
                return ggml_metalium_causal_decode_program{chunk_set, cap};
            }
        }
    }
    const uint32_t chunk = ggml_metalium_sdpa_decode_subblock_k_chunk(head_dim_v, query_heads, capacity);
    for (uint32_t cap = GGML_METALIUM_SDPA_DECODE_MAX_CORES_PER_HEAD / 2; chunk != 0 && cap >= 1; cap /= 2) {
        if (ggml_metalium_sdpa_decode_cb_bytes(head_dim, head_dim_v, query_heads, chunk,
                ggml_metalium_sdpa_decode_cores_per_head(grid_cores, kv_heads, cap, batch), batch, true, window) <= l1_budget) {
            return ggml_metalium_causal_decode_program{chunk, cap};
        }
    }
    return std::nullopt;
}

bool ggml_metalium_explicit_decode_mask_rows_valid(
        const std::vector<float> & values,
        const std::vector<bool> & key_rows,
        const std::vector<bool> & value_rows,
        size_t first_row) {
    if (key_rows.size() < first_row + values.size() || value_rows.size() < first_row + values.size()) {
        return false;
    }
    for (size_t i = 0; i < values.size(); ++i) {
        const bool visible = !(std::isinf(values[i]) && std::signbit(values[i]));
        if (visible && (!key_rows[first_row + i] || !value_rows[first_row + i])) {
            return false;
        }
    }
    return true;
}

namespace {

constexpr int decode_mask_chain_depth = 16;

bool decode_mask_moves_values(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_GET_ROWS:
            return true;
        default:
            return false;
    }
}

bool decode_mask_leaves(const ggml_tensor * t, std::vector<const ggml_tensor *> & leaves, int depth) {
    if (t == nullptr || depth > decode_mask_chain_depth) {
        return false;
    }
    if (t->op == GGML_OP_NONE) {
        if (std::find(leaves.begin(), leaves.end(), t) == leaves.end()) {
            leaves.push_back(t);
        }
        return true;
    }
    if (!decode_mask_moves_values(t)) {
        return false;
    }
    if (t->op == GGML_OP_GET_ROWS && !decode_mask_leaves(t->src[1], leaves, depth + 1)) {
        return false;
    }
    return decode_mask_leaves(t->src[0], leaves, depth + 1);
}

float decode_mask_round(float value, ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:  return ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));
        case GGML_TYPE_BF16: return ggml_bf16_to_fp32(ggml_fp32_to_bf16(value));
        default:             return value;
    }
}

bool decode_mask_follow(const ggml_tensor * t,
        const std::function<bool(const ggml_tensor *, std::vector<float> &)> & leaf_values,
        std::vector<float> & out, int depth) {
    if (t == nullptr || depth > decode_mask_chain_depth) {
        return false;
    }
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    if (t->op == GGML_OP_NONE) {
        return leaf_values(t, out) && out.size() == n;
    }
    switch (t->op) {
        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY: {
            // Row-major over the source's ne into row-major over the result's, rounded to the result's type.
            if (!decode_mask_follow(t->src[0], leaf_values, out, depth + 1) || out.size() != n) {
                return false;
            }
            for (float & v : out) {
                v = decode_mask_round(v, t->type);
            }
            return true;
        }
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE: {
            // A view reads its storage root through its own strides and offset.
            const ggml_tensor * root = t->view_src;
            if (root == nullptr || root->type != t->type || ggml_blck_size(t->type) != 1 || !ggml_is_contiguous(root)) {
                return false;
            }
            std::vector<float> base;
            if (!decode_mask_follow(root, leaf_values, base, depth + 1)) {
                return false;
            }
            const size_t esize = ggml_type_size(t->type);
            out.resize(n);
            size_t k = 0;
            for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                            const size_t byte = t->view_offs + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                            if (byte % esize != 0 || byte / esize >= base.size()) {
                                return false;
                            }
                            out[k++] = base[byte / esize];
                        }
                    }
                }
            }
            return true;
        }
        case GGML_OP_GET_ROWS: {
            // dst[i0, i10, i11, i12] = src0[i0, ids[i10, i11, i12], i11, i12]. Over one source row every valid id is 0.
            const ggml_tensor * src = t->src[0];
            const ggml_tensor * ids = t->src[1];
            std::vector<float> rows;
            std::vector<float> id_values;
            if (src == nullptr || ids == nullptr || !decode_mask_follow(src, leaf_values, rows, depth + 1)) {
                return false;
            }
            const bool one_row = src->ne[1] == 1;
            if (!decode_mask_follow(ids, leaf_values, id_values, depth + 1)) {
                if (!one_row) {
                    return false;
                }
                id_values.assign(static_cast<size_t>(ggml_nelements(ids)), 0.0f);
            }
            const int64_t ne00 = src->ne[0], ne01 = src->ne[1], ne02 = src->ne[2];
            if (t->ne[0] != ne00 || t->ne[1] != ids->ne[0] || t->ne[2] != ids->ne[1] || t->ne[3] != ids->ne[2]) {
                return false;
            }
            out.resize(n);
            size_t k = 0;
            for (int64_t i12 = 0; i12 < ids->ne[2]; ++i12) {
                for (int64_t i11 = 0; i11 < ids->ne[1]; ++i11) {
                    for (int64_t i10 = 0; i10 < ids->ne[0]; ++i10) {
                        const float id = id_values[i10 + ids->ne[0] * (i11 + ids->ne[1] * i12)];
                        if (!(id >= 0.0f) || id >= static_cast<float>(ne01) || id != std::floor(id)) {
                            return false;
                        }
                        const size_t row = static_cast<size_t>(ne00) * (static_cast<size_t>(id) + ne01 * (i11 + ne02 * i12));
                        for (int64_t i0 = 0; i0 < ne00; ++i0) {
                            out[k++] = decode_mask_round(rows[row + i0], t->type);
                        }
                    }
                }
            }
            return true;
        }
        default:
            return false;
    }
}

} // namespace

bool ggml_metalium_decode_mask_leaves(const ggml_tensor * mask, std::vector<const ggml_tensor *> & leaves) {
    leaves.clear();
    return decode_mask_leaves(mask, leaves, 0);
}

bool ggml_metalium_follow_decode_mask(
        const ggml_tensor * mask,
        const std::function<bool(const ggml_tensor * leaf, std::vector<float> & values)> & leaf_values,
        std::vector<float> & values) {
    values.clear();
    return decode_mask_follow(mask, leaf_values, values, 0);
}

std::optional<uint32_t> ggml_metalium_rows_run_start(const int32_t * rows, uint32_t n_rows) {
    if (n_rows == 0 || rows[0] < 0) {
        return std::nullopt;
    }
    uint32_t i = 1;
    while (i < n_rows && rows[i] >= 0) {
        if (rows[i] != rows[0] + static_cast<int32_t>(i)) {
            return std::nullopt;
        }
        ++i;
    }
    for (; i < n_rows; ++i) {
        if (rows[i] >= 0) {
            return std::nullopt;
        }
    }
    return static_cast<uint32_t>(rows[0]);
}

std::optional<ggml_metalium_rows_pages> ggml_metalium_rows_pages_for(
        const int32_t * rows,
        const float * mask,
        uint32_t n_rows,
        uint32_t slices,
        uint32_t kv_heads,
        uint32_t head_pages,
        float scale,
        const char ** reason) {
    const auto refuse = [&](const char * why) -> std::optional<ggml_metalium_rows_pages> {
        if (reason != nullptr) {
            *reason = why;
        }
        return std::nullopt;
    };
    if (slices == 0 || kv_heads == 0 || head_pages == 0 || !(scale > 0.0f)) {
        return refuse("no slices, KV heads, pages or positive scale");
    }
    constexpr uint32_t page_rows = GGML_METALIUM_ROWS_PAGE_ROWS;
    std::vector<std::vector<uint32_t>> slice_pages(slices);
    for (uint32_t s = 0; s < slices; ++s) {
        const int32_t * list = rows + static_cast<size_t>(s) * n_rows;
        const float * values = mask + static_cast<size_t>(s) * n_rows;
        bool shown = false;
        std::vector<uint32_t> & pages = slice_pages[s];
        for (uint32_t i = 0; i < n_rows; ++i) {
            const float value = values[i];
            if (std::isnan(value)) {
                return refuse("the mask holds a NaN");
            }
            const bool hidden = std::isinf(value) && value < 0.0f;
            if (list[i] < 0) {
                if (!hidden) {
                    return refuse("the mask shows a padding entry of the list");
                }
                continue;
            }
            if (static_cast<uint32_t>(list[i]) >= head_pages * page_rows) {
                return refuse("a list names a row past the cache");
            }
            shown = shown || !hidden;
            pages.push_back(static_cast<uint32_t>(list[i]) / page_rows);
        }
        if (!shown) {
            return refuse("a slice shows no row");
        }
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    }
    size_t longest = 0;
    for (const std::vector<uint32_t> & pages : slice_pages) {
        longest = std::max(longest, pages.size());
    }
    ggml_metalium_rows_pages plan;
    plan.pages = static_cast<uint32_t>((longest + GGML_METALIUM_ROWS_PAGE_GRANULE - 1) / GGML_METALIUM_ROWS_PAGE_GRANULE *
        GGML_METALIUM_ROWS_PAGE_GRANULE);
    const size_t width = static_cast<size_t>(plan.pages) * page_rows;
    plan.page_table.assign(static_cast<size_t>(slices) * kv_heads * plan.pages, 0);
    plan.mask.assign(static_cast<size_t>(slices) * width, GGML_METALIUM_DECODE_STATIC_MASK_FLOOR);
    std::vector<int32_t> slot(head_pages, -1);   // page -> its index in the slice's pages
    for (uint32_t s = 0; s < slices; ++s) {
        const std::vector<uint32_t> & pages = slice_pages[s];
        for (uint32_t j = 0; j < pages.size(); ++j) {
            slot[pages[j]] = static_cast<int32_t>(j);
        }
        const int32_t * list = rows + static_cast<size_t>(s) * n_rows;
        const float * values = mask + static_cast<size_t>(s) * n_rows;
        float * row = plan.mask.data() + static_cast<size_t>(s) * width;
        for (uint32_t i = 0; i < n_rows; ++i) {
            if (list[i] < 0 || (std::isinf(values[i]) && values[i] < 0.0f)) {
                continue;
            }
            const uint32_t cell = static_cast<uint32_t>(list[i]);
            float & entry = row[static_cast<size_t>(slot[cell / page_rows]) * page_rows + cell % page_rows];
            if (entry != GGML_METALIUM_DECODE_STATIC_MASK_FLOOR) {
                return refuse("a list names a row twice");
            }
            entry = values[i] / scale;
        }
        for (uint32_t h = 0; h < kv_heads; ++h) {
            int32_t * table = plan.page_table.data() + (static_cast<size_t>(s) * kv_heads + h) * plan.pages;
            for (uint32_t j = 0; j < plan.pages; ++j) {
                table[j] = static_cast<int32_t>(h * head_pages + pages[j < pages.size() ? j : 0]);
            }
        }
        for (const uint32_t page : pages) {
            slot[page] = -1;
        }
    }
    return plan;
}

ggml_metalium_rows_decode_program ggml_metalium_rows_decode_program_for(
        uint32_t head_dim,
        uint32_t head_dim_v,
        uint32_t group_heads,
        uint32_t users,
        uint32_t grid_cores,
        uint32_t pages,
        uint32_t l1_budget) {
    if (users == 0 || !ggml_metalium_sdpa_decode_output_splits(group_heads, head_dim_v, GGML_METALIUM_ROWS_DECODE_DST_TILES)) {
        return {};
    }
    // The page table's stick of one user's pages in L1 (the factory's c_9), DRAM aligned.
    const uint32_t page_stick = std::max<uint32_t>(64, (4 * pages + 63) / 64 * 64);
    // The most cores a user up to the call's cap whose cross-core reduction buffers still fit, then the largest chunk: a
    // few users (one slice of a node with few KV heads) would otherwise spread each over so many cores that no chunk fits.
    for (uint32_t cap = GGML_METALIUM_ROWS_DECODE_MAX_CORES_PER_HEAD; cap >= 1; cap /= 2) {
        const uint32_t cores_per_head = grid_cores == 0 ? 1 : ggml_metalium_sdpa_decode_cores_per_head(grid_cores, 1, cap, users);
        for (const uint32_t k_chunk : {256u, 128u, 64u, 32u}) {
            if (!ggml_metalium_sdpa_decode_k_chunk_splits(group_heads, k_chunk, GGML_METALIUM_ROWS_DECODE_DST_TILES)) {
                continue;
            }
            if (l1_budget == 0 || ggml_metalium_sdpa_decode_cb_bytes(head_dim, head_dim_v, group_heads, k_chunk, cores_per_head,
                    users, /*causal=*/false, /*window=*/false) + page_stick <= l1_budget) {
                return {k_chunk, cap};
            }
        }
    }
    return {};
}

uint32_t ggml_metalium_rows_decode_k_chunk(
        uint32_t head_dim,
        uint32_t head_dim_v,
        uint32_t group_heads,
        uint32_t users,
        uint32_t grid_cores,
        uint32_t pages,
        uint32_t l1_budget) {
    return ggml_metalium_rows_decode_program_for(head_dim, head_dim_v, group_heads, users, grid_cores, pages, l1_budget).k_chunk;
}

std::optional<std::vector<float>> ggml_metalium_rows_dense_mask(
        const int32_t * rows,
        const float * mask,
        uint32_t n_rows,
        uint32_t tokens,
        uint32_t slices,
        uint32_t kv_len) {
    std::vector<float> dense(static_cast<size_t>(slices) * tokens * kv_len, -INFINITY);
    for (uint32_t s = 0; s < slices; ++s) {
        const int32_t * list = rows + static_cast<size_t>(s) * n_rows;
        for (uint32_t i = 0; i < n_rows; ++i) {
            if (list[i] < 0) {
                continue;
            }
            if (static_cast<uint32_t>(list[i]) >= kv_len) {
                return std::nullopt;
            }
            for (uint32_t t = 0; t < tokens; ++t) {
                dense[(static_cast<size_t>(s) * tokens + t) * kv_len + list[i]] =
                    mask[(static_cast<size_t>(s) * tokens + t) * n_rows + i];
            }
        }
    }
    return dense;
}
