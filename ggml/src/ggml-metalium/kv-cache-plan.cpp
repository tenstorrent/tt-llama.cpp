// SPDX-License-Identifier: MIT

#include "kv-cache-plan.hpp"

#include "compute-policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

namespace {

bool checked_mul_u64(uint64_t lhs, uint64_t rhs, uint64_t * result) {
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    *result = lhs * rhs;
    return true;
}

bool tensor_has_shape(const ggml_tensor * tensor, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    return tensor != nullptr && tensor->ne[0] == ne0 && tensor->ne[1] == ne1 && tensor->ne[2] == ne2 && tensor->ne[3] == ne3;
}

bool is_view_op(ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_TRANSPOSE || op == GGML_OP_PERMUTE;
}

bool is_row_alias(const ggml_tensor * tensor) {
    return tensor != nullptr && (tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE);
}

bool same_geometry(const ggml_metalium_kv_root_geometry & a, const ggml_metalium_kv_root_geometry & b) {
    return a.layout == b.layout && a.head_dim == b.head_dim && a.head_count == b.head_count && a.capacity == b.capacity &&
        a.stream_count == b.stream_count;
}

// The root a leaf is in heads of head_dim; false when its counts do not fit the geometry.
bool root_geometry_of(const ggml_tensor * leaf, ggml_metalium_kv_layout layout, int64_t head_dim,
        ggml_metalium_kv_root_geometry * geometry) {
    constexpr int64_t max = std::numeric_limits<uint32_t>::max();
    // A cache holds F32, F16, BF16 or block-quantized values, never integers (a write's ids, a gather's).
    const bool values = leaf->type == GGML_TYPE_F32 || leaf->type == GGML_TYPE_F16 || leaf->type == GGML_TYPE_BF16 ||
        ggml_is_quantized(leaf->type);
    if (!values || head_dim <= 0 || leaf->ne[0] % head_dim != 0 || leaf->ne[0] > max || leaf->ne[1] <= 0 || leaf->ne[1] > max ||
            leaf->ne[2] <= 0 || leaf->ne[2] > max || leaf->ne[3] != 1) {
        return false;
    }
    *geometry = {layout, static_cast<uint32_t>(head_dim), static_cast<uint32_t>(leaf->ne[0] / head_dim),
        static_cast<uint32_t>(leaf->ne[1]), static_cast<uint32_t>(leaf->ne[2])};
    return true;
}

// The leaf a SET_ROWS writes through a contiguous alias of all of it, with F32, F16 or BF16 rows and I32 or I64 ids.
ggml_metalium_kv_result written_leaf(const ggml_tensor * set_rows, const ggml_tensor ** leaf) {
    if (set_rows == nullptr || set_rows->op != GGML_OP_SET_ROWS ||
        set_rows->src[0] == nullptr || set_rows->src[1] == nullptr || set_rows->src[2] == nullptr) {
        return ggml_metalium_kv_result::invalid_operation;
    }
    const ggml_tensor * source = set_rows->src[0];
    const ggml_tensor * target = set_rows->src[2];
    if ((source->type != GGML_TYPE_F32 && source->type != GGML_TYPE_F16 && source->type != GGML_TYPE_BF16) ||
        (set_rows->src[1]->type != GGML_TYPE_I32 && set_rows->src[1]->type != GGML_TYPE_I64) ||
        set_rows->type != target->type) {
        return ggml_metalium_kv_result::invalid_type;
    }
    *leaf = ggml_metalium_storage_leaf(target);
    if (*leaf == nullptr || (*leaf)->type != target->type || (*leaf)->ne[3] != 1 || target->view_offs != 0 ||
        ggml_nelements(target) != ggml_nelements(*leaf) || !ggml_is_contiguous(target)) {
        return ggml_metalium_kv_result::invalid_shape;
    }
    return ggml_metalium_kv_result::valid;
}

// The geometry a KV write shows: the destination's form gives the layout, its head tensor the heads.
ggml_metalium_kv_result written_root(const ggml_tensor * set_rows, ggml_metalium_kv_root_geometry * geometry) {
    const ggml_tensor * leaf = nullptr;
    const ggml_metalium_kv_result checked = written_leaf(set_rows, &leaf);
    if (checked != ggml_metalium_kv_result::valid) {
        return checked;
    }
    const ggml_tensor * heads = ggml_metalium_kv_write_heads(set_rows);
    if (heads == nullptr) {
        return ggml_metalium_kv_result::no_head_tensor;
    }
    const ggml_metalium_kv_layout layout = set_rows->src[2]->ne[0] == leaf->ne[0]
        ? ggml_metalium_kv_layout::token_major : ggml_metalium_kv_layout::transposed_value;
    if (!root_geometry_of(leaf, layout, heads->ne[0], geometry)) {
        return ggml_metalium_kv_result::arithmetic_overflow;
    }
    return ggml_metalium_kv_update_of(set_rows, *geometry, nullptr);
}

// The roots a view of whole heads can show, from its strides alone: a VIEW of the leaf behind any PERMUTE or TRANSPOSE,
// every head of each token or channel it takes, at most the capacity's tokens, with head dim and token (or channel) dim
// as dims 1 and 2 in either order. Token-major (a reader's K or V, the K-shift's window): a head_dim stride between
// heads, the leaf's row between tokens. Transposed V: tokens contiguous, the capacity between channels. Where both forms
// fit every distinct root is returned, except to a `reader` FLASH_ATTN_EXT, which takes K and V token-major.
struct read_roots {
    ggml_metalium_kv_root_geometry roots[4];
    size_t count = 0;
};

read_roots roots_read(const ggml_tensor * view, const ggml_tensor * leaf, const ggml_tensor * reader) {
    read_roots result;
    while (view != nullptr && (view->op == GGML_OP_PERMUTE || view->op == GGML_OP_TRANSPOSE)) {
        view = view->src[0];
    }
    if (view == nullptr || view->op != GGML_OP_VIEW || ggml_metalium_storage_leaf(view) != leaf || leaf->type != view->type ||
            leaf->ne[3] != 1 || ggml_nelements(view) == 0) {
        return result;
    }
    // Byte strides and offsets in elements; a block type's views take whole blocks, token-major.
    const size_t type_size = ggml_type_size(leaf->type), block = ggml_blck_size(leaf->type);
    const auto elements = [&](size_t bytes) { return bytes / type_size * block; };
    size_t last = view->view_offs;
    for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
        last += (view->ne[dim] - 1) * view->nb[dim];
    }
    if (view->nb[0] != type_size || view->view_offs % type_size != 0 || view->ne[0] % block != 0 ||
            last + ggml_row_size(leaf->type, view->ne[0]) > ggml_nbytes(leaf) ||
            (view->ne[3] != 1 && view->nb[3] != leaf->nb[2])) {
        return result;
    }
    const auto add = [&](ggml_metalium_kv_layout layout, int64_t head_dim) {
        ggml_metalium_kv_root_geometry geometry;
        if (!root_geometry_of(leaf, layout, head_dim, &geometry)) {
            return;
        }
        for (size_t i = 0; i < result.count; ++i) {
            if (same_geometry(result.roots[i], geometry)) {
                return;
            }
        }
        result.roots[result.count++] = geometry;
    };
    const size_t channel = type_size * static_cast<size_t>(leaf->ne[1]);
    for (const int heads : {1, 2}) {
        const int across = 3 - heads;   // the token dim of a token-major root, the channel dim of a transposed V
        const int64_t token_head = static_cast<int64_t>(elements(view->nb[heads]));
        if (view->nb[across] == leaf->nb[1] && view->nb[heads] % type_size == 0 && token_head > 0 && leaf->ne[0] % token_head == 0 &&
                view->ne[heads] == leaf->ne[0] / token_head &&
                static_cast<int64_t>(elements(view->view_offs % leaf->nb[1])) + view->ne[0] <= token_head) {
            add(ggml_metalium_kv_layout::token_major, token_head);
        }
        const int64_t channel_head = static_cast<int64_t>(view->nb[heads] / channel);
        if (block == 1 && reader->op != GGML_OP_FLASH_ATTN_EXT && view->nb[across] == channel && view->nb[heads] % channel == 0 && channel_head > 0 &&
                view->ne[across] == channel_head && leaf->ne[0] % channel_head == 0 && view->ne[heads] == leaf->ne[0] / channel_head && view->ne[0] <= leaf->ne[1] &&
                view->view_offs % leaf->nb[2] == 0) {
            add(ggml_metalium_kv_layout::transposed_value, channel_head);
        }
    }
    return result;
}

template <typename RawType>
ggml_metalium_kv_result decode_positions(
        const ggml_metalium_kv_update & update,
        const RawType * raw_positions,
        size_t raw_position_count,
        ggml_metalium_kv_decoded_positions * decoded) {
    const ggml_metalium_kv_root_geometry & root = update.root;
    if (root.head_dim == 0 || root.head_count == 0 || root.capacity == 0 || root.stream_count == 0 || update.tokens == 0) {
        return ggml_metalium_kv_result::invalid_shape;
    }
    const bool direct = root.layout == ggml_metalium_kv_layout::token_major;
    const uint64_t width = static_cast<uint64_t>(root.head_dim) * root.head_count;
    const uint64_t expected_count = direct ? update.tokens : update.tokens * width;
    if (expected_count != raw_position_count || raw_positions == nullptr) {
        return ggml_metalium_kv_result::invalid_position_count;
    }
    const uint64_t stream_span = static_cast<uint64_t>(root.capacity) * width;

    ggml_metalium_kv_decoded_positions result;
    result.positions.reserve(update.tokens);
    result.streams.reserve(update.tokens);
    // The tokens of the first stream, known when the stream first changes; every later run must be as long.
    uint64_t run_length = 0;
    std::vector<uint32_t> selected_streams;
    for (uint64_t token = 0; token < update.tokens; ++token) {
        const uint64_t raw_index = direct ? token : token * width;
        if (raw_positions[raw_index] < 0) {
            return ggml_metalium_kv_result::invalid_position_value;
        }
        const uint64_t first = static_cast<uint64_t>(raw_positions[raw_index]);
        uint64_t stream = 0;
        uint64_t position = 0;
        if (direct) {
            stream = first / root.capacity;
            position = first % root.capacity;
        } else {
            stream = first / stream_span;
            position = first % stream_span;
            uint64_t stream_base = 0;
            if (position >= root.capacity || !checked_mul_u64(stream, stream_span, &stream_base)) {
                return ggml_metalium_kv_result::invalid_position_value;
            }
            for (uint64_t scalar = 0; scalar < width; ++scalar) {
                const RawType observed = raw_positions[raw_index + scalar];
                if (observed < 0 || static_cast<uint64_t>(observed) != stream_base + scalar * root.capacity + position) {
                    return ggml_metalium_kv_result::invalid_position_value;
                }
            }
        }
        if (stream >= root.stream_count || position > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            return ggml_metalium_kv_result::invalid_position_value;
        }
        const uint32_t stream_u32 = static_cast<uint32_t>(stream);
        if (token == 0) {
            selected_streams.push_back(stream_u32);
        } else if (stream_u32 != selected_streams.back()) {
            if (run_length == 0) {
                run_length = token;
            }
            if (token % run_length != 0 ||
                std::find(selected_streams.begin(), selected_streams.end(), stream_u32) != selected_streams.end()) {
                return ggml_metalium_kv_result::invalid_position_value;
            }
            selected_streams.push_back(stream_u32);
        } else if (run_length != 0 && token % run_length == 0) {
            return ggml_metalium_kv_result::invalid_position_value;
        }
        result.positions.push_back(static_cast<int32_t>(position));
        result.streams.push_back(stream_u32);
    }
    if (run_length != 0 && update.tokens % run_length != 0) {
        return ggml_metalium_kv_result::invalid_position_value;
    }
    result.stream_count = static_cast<uint32_t>(selected_streams.size());
    *decoded = std::move(result);
    return ggml_metalium_kv_result::valid;
}

} // namespace

const char * ggml_metalium_kv_result_name(ggml_metalium_kv_result result) {
    switch (result) {
        case ggml_metalium_kv_result::valid:                  return "valid";
        case ggml_metalium_kv_result::invalid_operation:      return "invalid_operation";
        case ggml_metalium_kv_result::invalid_type:           return "invalid_type";
        case ggml_metalium_kv_result::invalid_shape:          return "invalid_shape";
        case ggml_metalium_kv_result::no_head_tensor:         return "no_head_tensor";
        case ggml_metalium_kv_result::arithmetic_overflow:    return "arithmetic_overflow";
        case ggml_metalium_kv_result::invalid_position_count: return "invalid_position_count";
        case ggml_metalium_kv_result::invalid_position_value: return "invalid_position_value";
        case ggml_metalium_kv_result::invalid_view_stride:    return "invalid_view_stride";
        case ggml_metalium_kv_result::invalid_view_offset:    return "invalid_view_offset";
    }
    return "unknown";
}

const ggml_tensor * ggml_metalium_storage_leaf(const ggml_tensor * tensor) {
    const ggml_tensor * base = tensor;
    while (base != nullptr && base->view_src != nullptr) {
        base = base->view_src;
    }
    return base != nullptr && base->op == GGML_OP_NONE ? base : nullptr;
}

const ggml_tensor * ggml_metalium_kv_quantized_root(const ggml_tensor * set_rows) {
    const ggml_tensor * leaf = nullptr;
    ggml_metalium_kv_root_geometry geometry;
    if (written_leaf(set_rows, &leaf) != ggml_metalium_kv_result::valid || !ggml_is_quantized(leaf->type) ||
            written_root(set_rows, &geometry) != ggml_metalium_kv_result::valid) {
        return nullptr;
    }
    return leaf;
}

ggml_metalium_leaf_form ggml_metalium_leaf_form_of(const ggml_tensor * leaf, const ggml_tensor * const * nodes, size_t n_nodes) {
    const ggml_metalium_leaf_form plain{};
    if (leaf == nullptr || leaf->op != GGML_OP_NONE || leaf->view_src != nullptr) {
        return plain;
    }
    // The roots every use that shows one fits: the first use's, narrowed by each later one.
    std::vector<ggml_metalium_kv_root_geometry> candidates;
    bool shown = false;
    bool store = false;
    bool other_write = false;
    std::vector<const ggml_tensor *> row_writes;
    std::vector<const ggml_tensor *> reads;
    std::vector<const ggml_tensor *> shifts;
    const auto show = [&](const ggml_metalium_kv_root_geometry * roots, size_t count) {
        if (count == 0) {
            return;
        }
        if (!shown) {
            candidates.assign(roots, roots + count);
            shown = true;
            return;
        }
        std::erase_if(candidates, [&](const ggml_metalium_kv_root_geometry & candidate) {
            return std::none_of(roots, roots + count, [&](const ggml_metalium_kv_root_geometry & root) { return same_geometry(candidate, root); });
        });
    };
    for (size_t i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = nodes[i];
        if (node == nullptr || node->op == GGML_OP_NONE || is_view_op(node->op)) {
            continue;
        }
        // The operand a write writes through: SET_ROWS's destination, CPY's, an in-place op's source.
        const int written = ggml_metalium_storage_leaf(node->view_src) != leaf ? -1
            : node->op == GGML_OP_SET_ROWS ? 2 : node->op == GGML_OP_CPY ? 1 : 0;
        if (written >= 0) {
            if (node->op == GGML_OP_SET_ROWS) {
                row_writes.push_back(node);
                ggml_metalium_kv_root_geometry geometry;
                if (written_root(node, &geometry) == ggml_metalium_kv_result::valid) {
                    show(&geometry, 1);
                }
            } else if (const read_roots rotated = node->op == GGML_OP_ROPE ? roots_read(node->src[0], leaf, node) : read_roots{};
                       rotated.count > 0) {
                shifts.push_back(node);
                show(rotated.roots, rotated.count);
            } else {
                other_write = true;
            }
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * source = node->src[s];
            if (s == written || ggml_metalium_storage_leaf(source) != leaf) {
                continue;
            }
            // A state gather takes whole rows of the leaf by I32 ids; a reshape that cuts the rows is a read of a table, not of a store.
            const bool gathered = node->op == GGML_OP_GET_ROWS && node->src[1] != nullptr && node->src[1]->type == GGML_TYPE_I32 &&
                source->ne[0] == leaf->ne[0];
            if (s == 0 && source->op == GGML_OP_RESHAPE && (gathered || node->op == GGML_OP_SSM_SCAN)) {
                store = true;
                continue;
            }
            const read_roots read = roots_read(source, leaf, node);
            show(read.roots, read.count);
            reads.push_back(source);
        }
    }
    if (store) {
        const bool rows = leaf->ne[2] == 1 && leaf->ne[3] == 1 && leaf->ne[0] <= std::numeric_limits<uint32_t>::max() &&
            leaf->ne[1] <= std::numeric_limits<uint32_t>::max();
        return rows && !shown ? ggml_metalium_leaf_form{ggml_metalium_leaf_kind::store, {}} : plain;
    }
    if (other_write) {
        return plain;
    }
    // The one root that serves every use; none, or several the uses cannot tell apart, leave the leaf plain.
    std::erase_if(candidates, [&](const ggml_metalium_kv_root_geometry & root) {
        return std::any_of(row_writes.begin(), row_writes.end(), [&](const ggml_tensor * write) {
                   return ggml_metalium_kv_update_of(write, root, nullptr) != ggml_metalium_kv_result::valid ||
                       ggml_metalium_storage_leaf(write->src[1]) == nullptr;
               }) ||
            std::any_of(reads.begin(), reads.end(), [&](const ggml_tensor * read) { return ggml_metalium_kv_reader_refusal(read, root) != nullptr; }) ||
            std::any_of(shifts.begin(), shifts.end(), [&](const ggml_tensor * shift) {
                return ggml_metalium_kv_shift_refusal(shift->src[0], root) != nullptr;
            });
    });
    return candidates.size() == 1 ? ggml_metalium_leaf_form{ggml_metalium_leaf_kind::kv, candidates.front()} : plain;
}

const ggml_tensor * ggml_metalium_kv_write_heads(const ggml_tensor * set_rows) {
    const ggml_tensor * leaf = nullptr;
    if (written_leaf(set_rows, &leaf) != ggml_metalium_kv_result::valid) {
        return nullptr;
    }
    const ggml_tensor * source = set_rows->src[0];
    const ggml_tensor * target = set_rows->src[2];
    const int64_t width = leaf->ne[0];
    int64_t tokens = set_rows->src[1]->ne[0];
    const ggml_tensor * heads = nullptr;
    if (target->ne[0] == width) {
        heads = is_row_alias(source) ? source->src[0] : nullptr;
    } else if (target->ne[0] == 1 && tokens % width == 0) {
        tokens /= width;
        const ggml_tensor * rows = is_row_alias(source) ? source->src[0] : nullptr;
        heads = tensor_has_shape(rows, width, tokens, 1, 1) && (is_row_alias(rows) || rows->op == GGML_OP_CONT)
            ? rows->src[0] : nullptr;
    }
    return heads != nullptr && tokens > 0 && heads->ne[2] == tokens && heads->ne[3] == 1 && heads->ne[0] > 0 &&
            heads->ne[1] > 0 && heads->ne[0] * heads->ne[1] == width
        ? heads : nullptr;
}

ggml_metalium_kv_result ggml_metalium_kv_update_of(
        const ggml_tensor * set_rows,
        const ggml_metalium_kv_root_geometry & root,
        ggml_metalium_kv_update * update) {
    const ggml_tensor * leaf = nullptr;
    const ggml_metalium_kv_result checked = written_leaf(set_rows, &leaf);
    if (checked != ggml_metalium_kv_result::valid) {
        return checked;
    }
    const ggml_tensor * source = set_rows->src[0];
    const ggml_tensor * indices = set_rows->src[1];
    const ggml_tensor * target = set_rows->src[2];
    const int64_t width = static_cast<int64_t>(root.head_dim) * root.head_count;
    const int64_t cache_rows = static_cast<int64_t>(root.capacity) * root.stream_count;
    const bool direct = root.layout == ggml_metalium_kv_layout::token_major;
    const int64_t ids = indices->ne[0];
    if (!tensor_has_shape(leaf, width, root.capacity, root.stream_count, 1) || !tensor_has_shape(indices, ids, 1, 1, 1) ||
        ids <= 0 || (!direct && ids % width != 0) || !ggml_is_contiguous_rows(source)) {
        return ggml_metalium_kv_result::invalid_shape;
    }
    const int64_t tokens = direct ? ids : ids / width;
    const bool shapes = direct
        ? tensor_has_shape(source, width, tokens, 1, 1) && tensor_has_shape(target, width, cache_rows, 1, 1)
        : tensor_has_shape(source, 1, ids, 1, 1) && tensor_has_shape(target, 1, width * cache_rows, 1, 1);
    if (!shapes) {
        return ggml_metalium_kv_result::invalid_shape;
    }
    if (tokens > std::numeric_limits<uint32_t>::max()) {
        return ggml_metalium_kv_result::arithmetic_overflow;
    }
    if (update != nullptr) {
        *update = {root, static_cast<uint32_t>(tokens)};
    }
    return ggml_metalium_kv_result::valid;
}

ggml_metalium_kv_result ggml_metalium_kv_decode_positions(
        const ggml_metalium_kv_update & update,
        ggml_type type,
        const void * ids,
        size_t bytes,
        ggml_metalium_kv_decoded_positions * decoded) {
    if (type == GGML_TYPE_I64 && bytes % sizeof(int64_t) == 0) {
        return decode_positions(update, static_cast<const int64_t *>(ids), bytes / sizeof(int64_t), decoded);
    }
    if (type == GGML_TYPE_I32 && bytes % sizeof(int32_t) == 0) {
        return decode_positions(update, static_cast<const int32_t *>(ids), bytes / sizeof(int32_t), decoded);
    }
    return ggml_metalium_kv_result::invalid_type;
}

ggml_metalium_kv_writer_plan ggml_metalium_kv_plan_writer(
        const ggml_metalium_kv_update & update,
        const ggml_metalium_kv_decoded_positions & decoded) {
    const ggml_metalium_kv_root_geometry & root = update.root;
    const ggml_metalium_kv_writer_geometry geometry =
        ggml_metalium_kv_writer_geometry_for(root.head_dim, root.head_count, root.stream_count);
    GGML_ASSERT(decoded.stream_count != 0 && decoded.positions.size() == update.tokens && decoded.streams.size() == update.tokens);
    ggml_metalium_kv_writer_plan plan;
    plan.steps = update.tokens / decoded.stream_count;
    plan.users = geometry.users;
    plan.head_groups = geometry.head_groups;
    plan.group_of_stream.assign(root.stream_count, -1);
    plan.index.assign(static_cast<size_t>(plan.steps) * plan.users, -1);
    for (uint32_t group = 0; group < decoded.stream_count; ++group) {
        const uint32_t stream = decoded.streams[static_cast<size_t>(group) * plan.steps];
        plan.group_of_stream[stream] = static_cast<int32_t>(group);
        for (uint32_t step = 0; step < plan.steps; ++step) {
            const int32_t position = decoded.positions[static_cast<size_t>(group) * plan.steps + step];
            for (uint32_t head_group = 0; head_group < plan.head_groups; ++head_group) {
                plan.index[static_cast<size_t>(step) * plan.users + stream * plan.head_groups + head_group] = position;
            }
        }
    }
    return plan;
}

ggml_metalium_kv_view_plan ggml_metalium_kv_plan_view(const ggml_tensor * view, const ggml_metalium_kv_root_geometry & root) {
    ggml_metalium_kv_view_plan plan;
    if (root.head_dim == 0 || root.head_count == 0 || root.capacity == 0 || root.stream_count == 0) {
        plan.reason = ggml_metalium_kv_result::invalid_shape;
        return plan;
    }
    if (view == nullptr) {
        return plan;
    }
    // A block type's view is planned in elements of whole blocks: dim 0 runs inside rows, a token-major root's heads.
    const uint64_t block = ggml_blck_size(view->type);
    if (block != 1 && (root.layout != ggml_metalium_kv_layout::token_major || root.head_dim % block != 0 ||
                       view->ne[0] % block != 0 || view->nb[0] != ggml_type_size(view->type))) {
        plan.reason = ggml_metalium_kv_result::invalid_type;
        return plan;
    }

    const bool token_major = root.layout == ggml_metalium_kv_layout::token_major;
    const uint64_t width = static_cast<uint64_t>(root.head_dim) * root.head_count;
    const uint64_t root_elements = width * root.capacity * root.stream_count;
    const std::array<uint64_t, 4> extent = {root.stream_count, root.head_count, root.capacity, root.head_dim};
    // Element strides of the root per canonical axis [stream, head, token, dim].
    const std::array<uint64_t, 4> stride = token_major
        ? std::array<uint64_t, 4>{width * root.capacity, root.head_dim, width, 1}
        : std::array<uint64_t, 4>{width * root.capacity, static_cast<uint64_t>(root.capacity) * root.head_dim, 1, root.capacity};
    const uint64_t type_size = ggml_type_size(view->type);
    if (view->view_offs % type_size != 0 || view->view_offs / type_size * block >= root_elements) {
        plan.reason = ggml_metalium_kv_result::invalid_view_offset;
        return plan;
    }
    const uint64_t offset = view->view_offs / type_size * block;
    plan.flat = offset == 0 && ggml_is_contiguous(view) && static_cast<uint64_t>(ggml_nelements(view)) == root_elements;

    // Each ggml dim with ne > 1 claims the one axis whose stride it walks; an axis of extent 1 never matches.
    int axis_of_ggml_dim[4] = {-1, -1, -1, -1};
    uint32_t length[4] = {1, 1, 1, 1};
    ggml_metalium_kv_result reason = ggml_metalium_kv_result::valid;
    for (int dim = 0; dim < GGML_MAX_DIMS && reason == ggml_metalium_kv_result::valid; ++dim) {
        if (view->ne[dim] <= 0) {
            reason = ggml_metalium_kv_result::invalid_shape;
        } else if (view->ne[dim] > 1) {
            int axis = -1;
            for (int candidate = 0; candidate < 4; ++candidate) {
                const bool walks = dim == 0 && block != 1
                    ? stride[candidate] == 1
                    : stride[candidate] % block == 0 && view->nb[dim] == stride[candidate] / block * type_size;
                if (extent[candidate] > 1 && walks) {
                    axis = candidate;
                }
            }
            const bool claimed = axis >= 0 &&
                std::find(std::begin(axis_of_ggml_dim), std::end(axis_of_ggml_dim), axis) != std::end(axis_of_ggml_dim);
            if (axis < 0 || claimed || static_cast<uint64_t>(view->ne[dim]) > extent[axis]) {
                reason = ggml_metalium_kv_result::invalid_view_stride;
            } else {
                axis_of_ggml_dim[dim] = axis;
                length[axis] = static_cast<uint32_t>(view->ne[dim]);
            }
        }
    }

    uint32_t start[4] = {};
    if (reason == ggml_metalium_kv_result::valid) {
        // Mixed radix from the slowest axis; the fastest stride is 1, so nothing is left over.
        const std::array<int, 4> slow_to_fast = token_major
            ? std::array<int, 4>{GGML_METALIUM_KV_AXIS_STREAM, GGML_METALIUM_KV_AXIS_TOKEN, GGML_METALIUM_KV_AXIS_HEAD, GGML_METALIUM_KV_AXIS_DIM}
            : std::array<int, 4>{GGML_METALIUM_KV_AXIS_STREAM, GGML_METALIUM_KV_AXIS_HEAD, GGML_METALIUM_KV_AXIS_DIM, GGML_METALIUM_KV_AXIS_TOKEN};
        uint64_t remainder = offset;
        for (int axis : slow_to_fast) {
            start[axis] = static_cast<uint32_t>(remainder / stride[axis]);
            remainder %= stride[axis];
        }
        for (int axis = 0; axis < 4; ++axis) {
            if (static_cast<uint64_t>(start[axis]) + length[axis] > extent[axis]) {
                reason = ggml_metalium_kv_result::invalid_view_offset;
            }
        }
        // The token axis is tiled on the device and realized as a prefix.
        if (start[GGML_METALIUM_KV_AXIS_TOKEN] != 0) {
            reason = ggml_metalium_kv_result::invalid_view_offset;
        }
    }

    if (reason == ggml_metalium_kv_result::valid) {
        plan.ok = true;
        plan.reason = reason;
        plan.whole = root.stream_count == 1;
        for (int axis = 0; axis < 4; ++axis) {
            plan.start[axis] = start[axis];
            plan.length[axis] = length[axis];
            plan.axis_of_ggml_dim[axis] = axis_of_ggml_dim[axis];
            plan.whole = plan.whole && start[axis] == 0 && length[axis] == extent[axis];
        }
        return plan;
    }
    if (!plan.flat) {
        plan.reason = reason;
        return plan;
    }
    // A flat alias merges axes into one ggml dim; it is realized through the flat root paths.
    plan.ok = true;
    plan.reason = ggml_metalium_kv_result::valid;
    for (int axis = 0; axis < 4; ++axis) {
        plan.length[axis] = static_cast<uint32_t>(extent[axis]);
    }
    return plan;
}

const char * ggml_metalium_kv_reader_refusal(const ggml_tensor * view, const ggml_metalium_kv_root_geometry & root) {
    const ggml_metalium_kv_view_plan plan = ggml_metalium_kv_plan_view(view, root);
    if (!plan.ok) {
        return ggml_metalium_kv_result_name(plan.reason);
    }
    return plan.start[GGML_METALIUM_KV_AXIS_DIM] != 0 ? "a head_dim window is rotated in place by the K-shift, not read" : nullptr;
}

const char * ggml_metalium_kv_shift_refusal(const ggml_tensor * view, const ggml_metalium_kv_root_geometry & root) {
    const ggml_metalium_kv_root_geometry shift = ggml_metalium_kv_shift_geometry(root);
    const ggml_metalium_kv_view_plan plan = ggml_metalium_kv_plan_view(view, shift);
    if (!plan.ok) {
        return ggml_metalium_kv_result_name(plan.reason);
    }
    const int * axis = plan.axis_of_ggml_dim;
    const bool every_head_and_token = axis[0] == GGML_METALIUM_KV_AXIS_DIM &&
        plan.start[GGML_METALIUM_KV_AXIS_HEAD] == 0 && plan.length[GGML_METALIUM_KV_AXIS_HEAD] == shift.head_count &&
        plan.start[GGML_METALIUM_KV_AXIS_TOKEN] == 0 && plan.length[GGML_METALIUM_KV_AXIS_TOKEN] == shift.capacity &&
        (axis[1] == GGML_METALIUM_KV_AXIS_HEAD || shift.head_count == 1) &&
        (axis[2] == GGML_METALIUM_KV_AXIS_TOKEN || shift.capacity == 1);
    return every_head_and_token ? nullptr : "the K-shift RoPE rotates a head_dim window of every head and token of the cache";
}

ggml_metalium_kv_row_range ggml_metalium_kv_plan_rows(
        const ggml_tensor * alias,
        const ggml_metalium_kv_root_geometry & root,
        size_t offset,
        size_t size) {
    ggml_metalium_kv_row_range rows;
    if (root.layout != ggml_metalium_kv_layout::token_major) {
        rows.reason = "the transposed V cache is not row addressable";
        return rows;
    }
    const uint64_t row_bytes = static_cast<uint64_t>(root.head_dim) * root.head_count * ggml_type_size(alias->type);
    const uint64_t row_count = static_cast<uint64_t>(root.capacity) * root.stream_count;
    const uint64_t first_byte = static_cast<uint64_t>(alias->view_offs) + offset;
    const uint64_t end_byte = first_byte + size;
    if (end_byte < first_byte || end_byte > row_count * row_bytes) {
        rows.reason = "the byte range ends past the last token row";
        return rows;
    }
    rows.ok = true;
    rows.first = static_cast<uint32_t>(first_byte / row_bytes);
    rows.count = size == 0 ? 0 : static_cast<uint32_t>((end_byte - 1) / row_bytes + 1 - rows.first);
    rows.skip = first_byte % row_bytes;
    return rows;
}

ggml_metalium_kv_element_range ggml_metalium_kv_plan_elements(
        const ggml_tensor * alias,
        const ggml_metalium_kv_root_geometry & root,
        size_t offset,
        size_t size) {
    ggml_metalium_kv_element_range elements;
    const uint64_t type_size = ggml_type_size(alias->type);
    const uint64_t image_bytes =
        static_cast<uint64_t>(root.stream_count) * root.capacity * root.head_count * root.head_dim * type_size;
    const uint64_t first_byte = static_cast<uint64_t>(alias->view_offs) + offset;
    const uint64_t end_byte = first_byte + size;
    if (end_byte < first_byte || end_byte > image_bytes) {
        elements.reason = "the byte range ends past the cache image";
        return elements;
    }
    elements.ok = true;
    elements.first = first_byte / type_size;
    elements.count = size == 0 ? 0 : (end_byte + type_size - 1) / type_size - elements.first;
    elements.skip = first_byte % type_size;
    return elements;
}

uint64_t ggml_metalium_kv_token_major_index(const ggml_metalium_kv_root_geometry & root, uint64_t index) {
    if (root.layout == ggml_metalium_kv_layout::token_major) {
        return index;
    }
    const uint64_t width = static_cast<uint64_t>(root.head_count) * root.head_dim;
    const uint64_t stream = index / (width * root.capacity);
    const uint64_t column = index % (width * root.capacity) / root.capacity;
    const uint64_t token = index % root.capacity;
    return (stream * root.capacity + token) * width + column;
}

ggml_metalium_rs_row_plan ggml_metalium_rs_plan_rows(const ggml_tensor * view, const ggml_tensor * store) {
    ggml_metalium_rs_row_plan plan;
    if (view == nullptr || store == nullptr || store->ne[0] <= 0 || store->ne[1] <= 0 || ggml_blck_size(view->type) != 1) {
        plan.reason = "not a recurrent store view";
        return plan;
    }
    const uint64_t row_width = static_cast<uint64_t>(store->ne[0]);
    const uint64_t row_count = static_cast<uint64_t>(store->ne[1]);
    plan.width = static_cast<uint32_t>(row_width);
    if (ggml_nelements(view) == 0) {
        plan.ok = true;
        plan.count = 0;
        return plan;
    }
    if (view->ne[3] != 1 || view->ne[0] <= 0 || view->ne[1] <= 0 || view->ne[2] <= 0) {
        plan.reason = "the view has a fourth dimension";
        return plan;
    }
    const uint64_t type_size = ggml_type_size(view->type);
    const uint64_t row_bytes = row_width * type_size;
    const uint64_t offset_bytes = view->view_offs % row_bytes;
    const uint64_t ne0 = static_cast<uint64_t>(view->ne[0]);
    uint64_t count = 0;
    uint64_t groups = 1;
    uint64_t group_stride = 0;
    uint64_t width = row_width;
    if (offset_bytes == 0 && view->ne[1] == 1 && view->ne[2] == 1 && ne0 % row_width == 0) {
        // A flat view spans whole rows.
        count = ne0 / row_width;
    } else if (offset_bytes == 0 && ne0 == row_width && view->nb[1] == row_bytes) {
        count = static_cast<uint64_t>(view->ne[1]);
        groups = static_cast<uint64_t>(view->ne[2]);
        if (groups > 1) {
            if (view->nb[2] % row_bytes != 0) {
                plan.reason = "the row groups are not whole rows apart";
                return plan;
            }
            group_stride = view->nb[2] / row_bytes;
            if (group_stride < count) {
                plan.reason = "the row groups overlap";
                return plan;
            }
        }
    } else {
        // A segment of each row.
        if (offset_bytes % type_size != 0 || view->nb[0] != type_size ||
                (view->ne[1] > 1 && view->nb[1] != ne0 * type_size)) {
            plan.reason = "the view rows are not the store rows";
            return plan;
        }
        width = ne0 * static_cast<uint64_t>(view->ne[1]);
        if (offset_bytes / type_size + width > row_width) {
            plan.reason = "the view crosses a row boundary";
            return plan;
        }
        if (view->ne[2] > 1 && view->nb[2] != row_bytes) {
            plan.reason = "the segment rows are not consecutive store rows";
            return plan;
        }
        count = static_cast<uint64_t>(view->ne[2]);
    }
    const uint64_t first = view->view_offs / row_bytes;
    if (first + (groups - 1) * group_stride + count > row_count) {
        plan.reason = "the rows exceed the store";
        return plan;
    }
    plan.ok = true;
    plan.first = static_cast<uint32_t>(first);
    plan.count = static_cast<uint32_t>(count);
    plan.groups = static_cast<uint32_t>(groups);
    plan.group_stride = static_cast<uint32_t>(group_stride);
    plan.offset = static_cast<uint32_t>(offset_bytes / type_size);
    plan.width = static_cast<uint32_t>(width);
    return plan;
}

std::optional<ggml_metalium_decode_run> ggml_metalium_decode_mask_run(const float * row, int64_t n_kv) {
    if (row == nullptr || n_kv <= 0) {
        return std::nullopt;
    }
    // The run starts at the one zero whose cyclic predecessor is -inf (at column 0 when every column is a zero). NaN
    // compares unequal to everything, so it fails here with +inf and a finite bias.
    int64_t zeros = 0;
    int64_t first = -1;
    for (int64_t i = 0; i < n_kv; ++i) {
        if (row[i] == 0.0f) {
            ++zeros;
            if (row[(i + n_kv - 1) % n_kv] == -INFINITY) {
                if (first >= 0) {
                    return std::nullopt;
                }
                first = i;
            }
        } else if (row[i] != -INFINITY) {
            return std::nullopt;
        }
    }
    if (zeros == 0) {
        return std::nullopt;
    }
    first = std::max<int64_t>(first, 0);
    return ggml_metalium_decode_run{first, (first + zeros - 1) % n_kv};
}

std::optional<ggml_metalium_decode_run> ggml_metalium_decode_run_ending(const std::optional<ggml_metalium_decode_run> & run,
                                                                         int64_t written, int64_t n_kv) {
    if (!run.has_value()) {
        return std::nullopt;
    }
    if (run->last == written) {
        return run;
    }
    if (run->first == 0 && run->last == n_kv - 1 && written >= 0 && written < n_kv - 1) {
        return ggml_metalium_decode_run{written + 1, written};
    }
    return std::nullopt;
}

std::optional<uint32_t> ggml_metalium_decode_window_of(const std::vector<ggml_metalium_decode_run> & runs, int64_t n_kv) {
    int64_t window = 0;
    int64_t longest_prefix = 0;
    for (const ggml_metalium_decode_run & run : runs) {
        const int64_t span = run.first <= run.last ? run.last + 1 - run.first : n_kv - run.first + run.last + 1;
        if (run.first == 0) {
            longest_prefix = std::max(longest_prefix, span);
        } else if (window == 0) {
            window = span;
        } else if (span != window) {
            return std::nullopt;
        }
    }
    if (window > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) || (window != 0 && longest_prefix > window)) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(window);
}
