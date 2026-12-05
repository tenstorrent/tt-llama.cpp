// SPDX-License-Identifier: MIT

#pragma once

// What a graph shows a persistent leaf to be, and how a KV root's or a recurrent store's views, rows and write
// payloads map onto the device layout. Pure functions of ggml tensors and host values: no device, no backend state.

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

enum class ggml_metalium_kv_result {
    valid,
    invalid_operation,
    invalid_type,
    invalid_shape,
    no_head_tensor,
    arithmetic_overflow,
    invalid_position_count,
    invalid_position_value,
    invalid_view_stride,
    invalid_view_offset,
};

const char * ggml_metalium_kv_result_name(ggml_metalium_kv_result result);

// How a KV root lays out its [width, capacity, streams] bytes: token rows of `width` values, or per stream one run of
// `capacity` values for each of the `width` channels (a transposed V). The values are the KV trace line's `layout=`.
enum class ggml_metalium_kv_layout : uint32_t {
    token_major      = 1,
    transposed_value = 2,
};

// A KV root: a [head_dim x head_count, capacity, stream_count] leaf in heads of head_dim.
struct ggml_metalium_kv_root_geometry {
    ggml_metalium_kv_layout layout = ggml_metalium_kv_layout::token_major;
    uint32_t head_dim = 0;
    uint32_t head_count = 0;
    uint32_t capacity = 0;
    uint32_t stream_count = 0;
};

// One SET_ROWS into a root: the tokens it writes.
struct ggml_metalium_kv_update {
    ggml_metalium_kv_root_geometry root{};
    uint32_t tokens = 0;
};

// What a persistent leaf (OP_NONE, no view_src, outside the compute and weight buffers) is held as.
enum class ggml_metalium_leaf_kind : uint8_t {
    plain,
    kv,
    store,
};

struct ggml_metalium_leaf_form {
    ggml_metalium_leaf_kind kind = ggml_metalium_leaf_kind::plain;
    ggml_metalium_kv_root_geometry kv{};   // kind == kv
};

// The OP_NONE leaf whose bytes a tensor is or aliases (ggml keeps a view's view_src at the base); nullptr otherwise.
const ggml_tensor * ggml_metalium_storage_leaf(const ggml_tensor * tensor);

// The form the uses of `leaf` by `nodes` show. Evidence:
//  - a KV root: a SET_ROWS whose rows view a [head_dim, heads, T] head tensor (ggml_metalium_kv_write_heads), a read
//    through a view of whole heads (token-major, or a transposed V's channels, its head dim before or after its token or
//    channel dim), an in-place RoPE over a view of a head_dim window of every head and token; a view's strides fit two
//    roots where head_dim, the head count and the capacity coincide;
//  - a recurrent store: a GET_ROWS by I32 ids or an SSM_SCAN over a reshape of a 2-D leaf.
// The root is the one every use's evidence fits that serves every use: a SET_ROWS of its form whose ids are a leaf
// (decoded on the host), a read its view plan maps, the in-place RoPE over every head and token; any other write leaves
// the leaf plain. No such root, or two the uses do not tell apart, leaves it plain, as do a root's and a store's evidence
// together and no evidence.
ggml_metalium_leaf_form ggml_metalium_leaf_form_of(const ggml_tensor * leaf, const ggml_tensor * const * nodes, size_t n_nodes);

// The block-quantized leaf a SET_ROWS writes as a KV root (a K or V write of the form above into a q8_0, q4_0, ...
// cache), nullptr for any other node. The device holds a Q8_0 or Q4_0 root as decoder records (kv_quant.hpp); the row
// scatter takes no block-quantized destination.
const ggml_tensor * ggml_metalium_kv_quantized_root(const ggml_tensor * set_rows);

// The [head_dim, heads, T] tensor a KV write's rows come from: the token rows' [width, T] view or reshape of it, or
// under a transposed V's [1, width x T] scalar rows the [width, T] reshape or copy of it. nullptr: no head tensor (a
// padded V's PAD, a source that computes).
const ggml_tensor * ggml_metalium_kv_write_heads(const ggml_tensor * set_rows);

// The update a SET_ROWS writes into a root of `root`'s geometry in one of the two forms above, whatever its source.
ggml_metalium_kv_result ggml_metalium_kv_update_of(
    const ggml_tensor * set_rows,
    const ggml_metalium_kv_root_geometry & root,
    ggml_metalium_kv_update * update);

// One cache position and stream per token, the tokens of one stream consecutive.
struct ggml_metalium_kv_decoded_positions {
    std::vector<int32_t> positions;
    std::vector<uint32_t> streams;
    uint32_t stream_count = 0;   // the runs of tokens, one per selected stream
};

// Decode an update's I32 or I64 ids: stream x capacity + position per token, and for a transposed V
// stream x capacity x width + channel x capacity + position per channel of each token. Every stream contributes one
// run of equal length.
ggml_metalium_kv_result ggml_metalium_kv_decode_positions(
    const ggml_metalium_kv_update & update,
    ggml_type type,
    const void * ids,
    size_t bytes,
    ggml_metalium_kv_decoded_positions * decoded);

// The rows an update writes, one user per (stream, head group), one index page per step:
// index[step * users + stream * head_groups + group] is the stream's position at the step, -1 for a stream the update
// does not select. group_of_stream[stream] is the update group writing the stream, -1 for none.
struct ggml_metalium_kv_writer_plan {
    uint32_t steps = 0;
    uint32_t users = 0;
    uint32_t head_groups = 0;
    std::vector<int32_t> group_of_stream;
    std::vector<int32_t> index;
};

ggml_metalium_kv_writer_plan ggml_metalium_kv_plan_writer(
    const ggml_metalium_kv_update & update,
    const ggml_metalium_kv_decoded_positions & decoded);

inline uint32_t ggml_metalium_kv_row(uint32_t stream, uint32_t position, uint32_t capacity) {
    return stream * capacity + position;
}

// Canonical device axes of a KV cache; the plan arrays are indexed by them.
enum ggml_metalium_kv_axis {
    GGML_METALIUM_KV_AXIS_STREAM = 0,
    GGML_METALIUM_KV_AXIS_HEAD   = 1,
    GGML_METALIUM_KV_AXIS_TOKEN  = 2,
    GGML_METALIUM_KV_AXIS_DIM    = 3,
};

struct ggml_metalium_kv_view_plan {
    bool ok = false;
    // A contiguous alias of the whole root from offset 0 (the root, a one-stream stream view, a SET_ROWS target).
    bool flat = false;
    // Every axis of a one-stream root at full extent from 0.
    bool whole = false;
    // start[DIM] > 0 is a head_dim window, which only the in-place RoPE takes.
    uint32_t start[4] = {};
    uint32_t length[4] = {};
    int axis_of_ggml_dim[4] = {-1, -1, -1, -1};   // -1 for size-1 dims and flat aliases
    ggml_metalium_kv_result reason = ggml_metalium_kv_result::invalid_operation;
};

// A view of a root onto the canonical axes, from its strides and offset alone: each ggml dim with ne > 1 carries one
// axis, the token axis starts at 0.
ggml_metalium_kv_view_plan ggml_metalium_kv_plan_view(const ggml_tensor * view, const ggml_metalium_kv_root_geometry & root);

// Why a read of a root through `view` has no device plan, nullptr when it has one.
const char * ggml_metalium_kv_reader_refusal(const ggml_tensor * view, const ggml_metalium_kv_root_geometry & root);

// The geometry a K-shift view is planned against: a token-major root's streams as one run of streams x capacity rows.
inline ggml_metalium_kv_root_geometry ggml_metalium_kv_shift_geometry(ggml_metalium_kv_root_geometry root) {
    if (root.layout == ggml_metalium_kv_layout::token_major) {
        root.capacity *= root.stream_count;
        root.stream_count = 1;
    }
    return root;
}

// Why an in-place RoPE over `view` is not a rotation of a head_dim window of every head and token of the root,
// nullptr when it is.
const char * ggml_metalium_kv_shift_refusal(const ggml_tensor * view, const ggml_metalium_kv_root_geometry & root);

// Token rows [first, first + count) of a token-major root covering a byte range of an alias; rows count across
// streams. `skip` is the range's start inside row `first`.
struct ggml_metalium_kv_row_range {
    bool ok = false;
    uint32_t first = 0;
    uint32_t count = 0;
    uint64_t skip = 0;
    const char * reason = nullptr;
};

ggml_metalium_kv_row_range ggml_metalium_kv_plan_rows(
    const ggml_tensor * alias,
    const ggml_metalium_kv_root_geometry & root,
    size_t offset,
    size_t size);

// A byte range of an alias as the elements [first, first + count) of the root's own image that cover it
// ([stream][token][head][dim] or [stream][head][dim][token]); `skip` is the range's start inside element `first`.
struct ggml_metalium_kv_element_range {
    bool ok = false;
    uint64_t first = 0;
    uint64_t count = 0;
    uint64_t skip = 0;
    const char * reason = nullptr;
};

ggml_metalium_kv_element_range ggml_metalium_kv_plan_elements(
    const ggml_tensor * alias,
    const ggml_metalium_kv_root_geometry & root,
    size_t offset,
    size_t size);

// The token-major position of element `index` of the root's own image.
uint64_t ggml_metalium_kv_token_major_index(const ggml_metalium_kv_root_geometry & root, uint64_t index);

// The token-major image of a root's own image: the one host order of the cache readback and upload.
template <typename Element>
std::vector<Element> ggml_metalium_kv_token_major_image(const ggml_metalium_kv_root_geometry & root, std::vector<Element> image) {
    if (root.layout == ggml_metalium_kv_layout::token_major) {
        return image;
    }
    std::vector<Element> result(image.size());
    for (uint64_t index = 0; index < image.size(); ++index) {
        result[ggml_metalium_kv_token_major_index(root, index)] = image[index];
    }
    return result;
}

// Rows of a recurrent store addressed by a view: elements [offset, offset + width) of rows
// [first + g * group_stride, + count) for every group g.
struct ggml_metalium_rs_row_plan {
    bool ok = false;
    uint32_t first = 0;
    uint32_t count = 0;
    uint32_t groups = 1;
    uint32_t group_stride = 0;
    uint32_t offset = 0;
    uint32_t width = 0;
    const char * reason = nullptr;
};

// A view of the [row_width, row_count] store leaf as rows: dim 0 one row (or a flat 1-D view of whole rows), dim 1
// consecutive rows, dim 2 row groups at a stride of whole rows; or a segment inside each row of consecutive rows.
ggml_metalium_rs_row_plan ggml_metalium_rs_plan_rows(const ggml_tensor * view, const ggml_tensor * store);

// The visible run of a decode mask row of n_kv columns: zeros on one cyclic interval [first, last] and -inf on every
// other column; first > last when the run wraps past the last column to column 0 (a window over a bounded cache once it
// has wrapped). nullopt for any other row (no zero, zeros in two runs, a finite bias, NaN or +inf).
struct ggml_metalium_decode_run {
    int64_t first;
    int64_t last;
};
std::optional<ggml_metalium_decode_run> ggml_metalium_decode_mask_run(const float * row, int64_t n_kv);

// The run of a mask row as it ends on the row P its writers fill: the run itself when it ends on P; a row visible on every
// column with P before the last one as the run wrapping at P (a window restored from a saved state is packed from row 0,
// so its rows keep no ring phase); nullopt otherwise.
std::optional<ggml_metalium_decode_run> ggml_metalium_decode_run_ending(const std::optional<ggml_metalium_decode_run> & run,
                                                                         int64_t written, int64_t n_kv);

// The sliding window W the visible runs of a node's mask rows show, each ending on its stream's written row P, over
// n_kv columns: 0 when every run starts at row 0 (plain causal); W when every run that starts past row 0 or wraps spans
// W rows and every run from row 0 spans at most W; nullopt when the runs show no one window. Runs that do not wrap are
// the rows [max(0, P + 1 - W), P] the causal decode kernel attends from the row P it reads.
std::optional<uint32_t> ggml_metalium_decode_window_of(const std::vector<ggml_metalium_decode_run> & runs, int64_t n_kv);
