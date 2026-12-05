// SPDX-License-Identifier: MIT

#pragma once

// The tensor-parallel placement of a graph over one mesh axis, by op structure and shapes, never a tensor or model
// name. The weights are placed at upload by their role names (weight-placement.hpp); a forward walk then gives each
// tensor its split by per-op rules (ggml_metalium_tp_rule): a column-split matmul splits its output's row, a row-split
// one reading a split row leaves a partial sum (reduce_scatter, or all_reduce where the row is not whole tiles per
// chip); views, reshapes and permutes move a split axis; elementwise ops, norms, rope and attention keep it; a binary
// op reads a replicated operand as its own chip's slice (ttnn::mesh_partition). A KV root takes the split of what its
// writer stores (one chip's KV heads), recorded with the root's storage for every later graph that reads it. A tensor a
// reader cannot take split, a graph output, or one read outside this graph is gathered (all_gather) after it. A view of
// a split weight or cache that only readers outside this graph read is read as placed. A weight or cache read whole any
// other way, or a split no gather can join, is the plan's mismatch, and the graph does not run. The walk repeats while
// it adds a gather or places a KV root. The shadow graph is the graph one chip runs under a plan, on local shapes.
// ggml and the policy headers only, so the no-device test builds the graphs it plans.

#include "ggml-impl.h"
#include "compute-policy.hpp"
#include "ggml-cpp.h"
#include "weight-placement.hpp"
#include "moe-decode-bias.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Readers of a tensor in the whole graph (the compiler's use counts): a split graph's own readers are fewer when a
// tensor is also read outside it.
using ggml_metalium_tp_readers = std::function<int(const ggml_tensor *)>;
// A weight leaf's placement at upload given its layer's heads, nullptr when not known (the backend's:
// ggml_metalium_tp_upload_placement of its name on the mesh).
using ggml_metalium_tp_uploads = std::function<ggml_metalium_tp_upload(const ggml_tensor *, const ggml_metalium_tp_heads *)>;
// A persistent leaf's placement as a split root, as recorded with its storage by the plan of a graph that writes it;
// nullopt when none is.
using ggml_metalium_tp_held = std::function<std::optional<ggml_metalium_tp_root>(const ggml_tensor *)>;

// A collective on `tensor`'s result before any reader reads it: a partial sum's reduce_scatter (or all_reduce), then
// an all_gather when its readers need it whole.
struct ggml_metalium_tp_ccl {
    const ggml_tensor * tensor;
    ggml_metalium_ccl_call call;
};

// `reader`'s source `src`, replicated, read as its own chip's slice of ttnn dim `dim`, of every piece of it when
// `pieces` (equal extents along that dim; empty: one piece), or as a padded split's `share` of it (the source
// zero-padded to every chip's share).
struct ggml_metalium_tp_partition {
    const ggml_tensor * reader;
    int src;
    int32_t dim;
    std::vector<int64_t> pieces = {};
    int64_t share = 0;
    // made before the node of the reader's source 0, not before the reader: a bias the matmul that makes source 0 adds
    // inside itself reads it there
    bool early = false;
};

// Why the plan splits nothing (`tensor` null: the whole graph).
struct ggml_metalium_tp_refusal {
    const ggml_tensor * tensor;
    const char * reason;
};

// A weight or cache read in a way its split does not allow: the graph does not run.
struct ggml_metalium_tp_mismatch {
    const ggml_tensor * weight;
    std::string reason;
};

// A split leaf (a KV root by head, a weight as uploaded) a reader outside this graph reads through `view`: the host
// read joins the chips' slices each time.
struct ggml_metalium_tp_host_read {
    const ggml_tensor * leaf;
    const ggml_tensor * view;
};

struct ggml_metalium_tp_plan {
    ggml_metalium_mesh_shape mesh = { 1, 1 };
    uint32_t axis  = 1;
    uint32_t chips = 1;
    ggml_metalium_partial_sum partial_sum = ggml_metalium_partial_sum::bf16;
    std::unordered_map<const ggml_tensor *, ggml_metalium_split_state> placement;   // as computed; absent: replicated
    std::vector<ggml_metalium_tp_ccl> ccls;                                         // by tensor, in the order they run
    std::vector<ggml_metalium_tp_partition> partitions;
    std::vector<ggml_metalium_tp_refusal> refusals;
    std::optional<ggml_metalium_tp_mismatch> mismatch;   // the first
    std::vector<const ggml_tensor *> sums;       // the row-split matmuls, in node order
    // moe_decode_bias: the one-token bias ADD_IDs a row-split MUL_MAT_ID's partial sum is carried into (the bias on one
    // chip) and reduced at, in node order
    std::vector<const ggml_tensor *> bias_carries;
    std::vector<const ggml_tensor *> kv_roots;   // the KV roots split by head
    std::vector<const ggml_tensor *> store_roots;   // the recurrent stores split by head, each row its chip's heads
    std::vector<ggml_metalium_tp_host_read> host_reads;   // each split leaf read outside this graph, once
    // the views of a split root made outside this graph that it reads, each after its source
    std::vector<const ggml_tensor *> outer_views;
    // a split in pieces along its axis (a fused projection's result): each chip holds its slice of every piece, joined
    // in piece order, so no all_gather joins it and only a view inside one piece reads it as one split
    std::unordered_map<const ggml_tensor *, std::vector<int64_t>> pieces;
    // split_gates: the gate-chain ops split though their sources are replicated
    size_t split_gate_ops = 0;
};

// `tensor` as its readers see it: its placement, then each of its collectives.
inline ggml_metalium_split_state ggml_metalium_tp_visible(const ggml_metalium_tp_plan & plan, const ggml_tensor * tensor)
{
    const auto it = plan.placement.find(tensor);
    ggml_metalium_split_state state = it == plan.placement.end() ? ggml_metalium_split_state{} : it->second;
    for (const ggml_metalium_tp_ccl & ccl : plan.ccls) {
        if (ccl.tensor == tensor) {
            state = ggml_metalium_ccl_result(ccl.call, state);
        }
    }
    return state;
}

// `tensor`'s ne on one chip under `state`: each split dim (ttnn order, ggml axis 3 - dim) cut into its axis's chips /
// replicas slices, or a padded split's share.
inline std::array<int64_t, GGML_MAX_DIMS> ggml_metalium_tp_local_ne(
        const ggml_tensor * tensor, const ggml_metalium_split_state & state, ggml_metalium_mesh_shape mesh)
{
    std::array<int64_t, GGML_MAX_DIMS> ne = { tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3] };
    for (uint32_t axis = 0; axis < 2; ++axis) {
        if (state[axis].kind == ggml_metalium_axis_split_kind::split) {
            ne[3 - state[axis].dim] = state[axis].share > 0 ? state[axis].share
                                    : ne[3 - state[axis].dim] / ((axis == 0 ? mesh.rows : mesh.cols) / state[axis].replicas);
        }
    }
    return ne;
}

// --- Host transfer of a placed tensor -----------------------------------------------------------------------------
// A host image is the whole tensor in ggml's order. Each chip holds its shard; a replicated tensor's every chip the
// whole. A 2-D image (ne1 rows of ne0 values: a weight leaf, a KV root's token-major rows) maps to its shards by
// ggml_metalium_tp_runs_of; a read takes one chip per distinct slice, a write sends each chip its own.

// Why no host read or write can take a tensor placed as `state`; nullptr when one can.
inline const char * ggml_metalium_tp_host_refusal(const ggml_metalium_split_state & state)
{
    for (const ggml_metalium_axis_split & s : state) {
        if (s.kind == ggml_metalium_axis_split_kind::partial) {
            return "a partial sum is one addend per chip until its collective runs, never a host value";
        }
    }
    return nullptr;
}

// The mesh coordinates (row, col) a host read of a tensor placed as `state` on `mesh` takes one shard from: (0, 0) when
// every chip holds it whole, else the first chip of each distinct slice of the split axis, in slice order (a split's
// slices repeat over `replicas` consecutive chips). Empty under a refusal (ggml_metalium_tp_host_refusal).
inline std::vector<std::array<uint32_t, 2>> ggml_metalium_tp_host_reads(
        const ggml_metalium_split_state & state, ggml_metalium_mesh_shape mesh)
{
    if (ggml_metalium_tp_host_refusal(state) != nullptr) {
        return {};
    }
    for (uint32_t axis = 0; axis < 2; ++axis) {
        if (state[axis].kind != ggml_metalium_axis_split_kind::split) {
            continue;
        }
        GGML_ASSERT(state[1 - axis].kind == ggml_metalium_axis_split_kind::replicated && state[axis].replicas > 0);
        std::vector<std::array<uint32_t, 2>> reads;
        for (uint32_t chip = 0; chip < (axis == 0 ? mesh.rows : mesh.cols); chip += state[axis].replicas) {
            std::array<uint32_t, 2> coord = { 0, 0 };
            coord[axis] = chip;
            reads.push_back(coord);
        }
        return reads;
    }
    return { { 0, 0 } };
}

// The runs of a 2-D image of ne1 rows of ne0 values, placed as `upload`, that the chip at `coord` (row, col) holds, as
// (first, count) of rows and of columns, in its own row-major order: along the split dim (ttnn dim 2, rows; dim 3,
// columns) its slice (coordinate / replicas) of every piece, joined in piece order; the other dim whole. A padded
// split's slice of a piece is its share of the piece's tiles, the last chips' cut short and followed by a run of zeros
// (first -1) to the share. Joined on the split dim in coordinate order, the shards of a one-piece split without
// replicas are the whole image, the order ttnn's mesh mapper shards in.
struct ggml_metalium_tp_runs {
    std::vector<std::pair<int64_t, int64_t>> rows, cols;
};

inline ggml_metalium_tp_runs ggml_metalium_tp_runs_of(
        int64_t ne0, int64_t ne1, const ggml_metalium_tp_upload & upload, ggml_metalium_mesh_shape mesh,
        std::array<uint32_t, 2> coord)
{
    ggml_metalium_tp_runs runs = { { { 0, ne1 } }, { { 0, ne0 } } };
    for (uint32_t axis = 0; axis < 2; ++axis) {
        if (upload.state[axis].kind != ggml_metalium_axis_split_kind::split) {
            continue;
        }
        const int32_t dim = upload.state[axis].dim;
        GGML_ASSERT((dim == 2 || dim == 3) && upload.state[1 - axis].kind == ggml_metalium_axis_split_kind::replicated);
        const int64_t replicas = upload.state[axis].replicas;
        const int64_t shards = (axis == 0 ? mesh.rows : mesh.cols) / replicas;
        std::vector<std::pair<int64_t, int64_t>> & ranges = dim == 3 ? runs.cols : runs.rows;
        ranges.clear();
        int64_t first = 0;
        GGML_ASSERT(!upload.segments.empty() && upload.state[axis].share % static_cast<int64_t>(upload.segments.size()) == 0);
        const int64_t share = upload.state[axis].share / static_cast<int64_t>(upload.segments.size());
        for (int64_t piece : upload.segments) {
            if (share > 0) {
                const int64_t begin = std::min(piece, coord[axis] / replicas * share), end = std::min(piece, begin + share);
                ranges.push_back({ first + begin, end - begin });
                if (end - begin < share) {
                    ranges.push_back({ -1, share - (end - begin) });
                }
            } else {
                ranges.push_back({ first + coord[axis] / replicas * (piece / shards), piece / shards });
            }
            first += piece;
        }
        GGML_ASSERT(first == (dim == 3 ? ne0 : ne1));
    }
    return runs;
}

// The values the chip at `coord` holds of a 2-D image placed as `upload`, in its own row-major order. A whole-tile
// column split never cuts a block-float group of 16, so each shard's own pre-round (ggml_metalium_round_row_to_store)
// is the whole row's.
template <typename T>
inline std::vector<T> ggml_metalium_tp_shard_2d(
        const T * values, int64_t ne0, int64_t ne1, const ggml_metalium_tp_upload & upload,
        ggml_metalium_mesh_shape mesh, std::array<uint32_t, 2> coord)
{
    const ggml_metalium_tp_runs runs = ggml_metalium_tp_runs_of(ne0, ne1, upload, mesh, coord);
    std::vector<T> shard;
    int64_t width_held = 0;
    for (const auto & run : runs.cols) {
        width_held += run.second;
    }
    for (const auto & [row0, count] : runs.rows) {
        if (row0 < 0) {
            shard.insert(shard.end(), static_cast<size_t>(count * width_held), T(0.0f));
            continue;
        }
        for (int64_t r = row0; r < row0 + count; ++r) {
            for (const auto & [col0, width] : runs.cols) {
                if (col0 < 0) {
                    shard.insert(shard.end(), static_cast<size_t>(width), T(0.0f));
                } else {
                    shard.insert(shard.end(), values + r * ne0 + col0, values + r * ne0 + col0 + width);
                }
            }
        }
    }
    return shard;
}

// The values the chip at `coord` holds of a stack of `ne2` 2-D images placed as `upload`: its whole experts on the
// expert axis (ttnn dim 1), else (an expert stack split inside every expert) each image's shard, in stack order.
template <typename T>
inline std::vector<T> ggml_metalium_tp_shard_stack(
        const T * values, int64_t ne0, int64_t ne1, int64_t ne2, const ggml_metalium_tp_upload & upload,
        ggml_metalium_mesh_shape mesh, std::array<uint32_t, 2> coord)
{
    for (uint32_t axis = 0; axis < 2; ++axis) {
        if (upload.state[axis].kind == ggml_metalium_axis_split_kind::split && upload.state[axis].dim == 1) {
            const int64_t shards = (axis == 0 ? mesh.rows : mesh.cols) / upload.state[axis].replicas;
            const int64_t experts = ne2 / shards, first = coord[axis] / upload.state[axis].replicas * experts;
            return std::vector<T>(values + first * ne0 * ne1, values + (first + experts) * ne0 * ne1);
        }
    }
    std::vector<T> shard;
    for (int64_t i = 0; i < ne2; ++i) {
        const std::vector<T> image = ggml_metalium_tp_shard_2d(values + i * ne0 * ne1, ne0, ne1, upload, mesh, coord);
        shard.insert(shard.end(), image.begin(), image.end());
    }
    return shard;
}

// Whether some chip's column runs of an image of ne1 rows of ne0 values placed as `upload` start or end inside a block
// of `block` values (a quantized type's block: a K cut of its rows, or a padded split's zeros, that is not whole blocks).
inline bool ggml_metalium_tp_cuts_blocks(int64_t ne0, int64_t ne1, const ggml_metalium_tp_upload & upload,
                                         ggml_metalium_mesh_shape mesh, int64_t block)
{
    for (uint32_t axis = 0; axis < 2; ++axis) {
        if (upload.state[axis].kind != ggml_metalium_axis_split_kind::split || upload.state[axis].dim != 3) {
            continue;
        }
        for (uint32_t chip = 0; chip < (axis == 0 ? mesh.rows : mesh.cols); ++chip) {
            std::array<uint32_t, 2> coord = { 0, 0 };
            coord[axis] = chip;
            for (const auto & [col0, width] : ggml_metalium_tp_runs_of(ne0, ne1, upload, mesh, coord).cols) {
                if ((col0 >= 0 && col0 % block != 0) || width % block != 0) {
                    return true;
                }
            }
        }
    }
    return false;
}

// The bytes the chip at `coord` holds of a stack of `ne2` images of ne1 rows of ne0 values in a block type (`block`
// values in `block_bytes` bytes, ggml's row layout) placed as `upload`: whole experts on the expert axis (ttnn dim 1),
// else each image's runs (ggml_metalium_tp_shard_stack) in whole blocks (ggml_metalium_tp_cuts_blocks is false), a padded
// split's pad as zero blocks (each decodes to zeros).
inline std::vector<uint8_t> ggml_metalium_tp_shard_blocks(
        const uint8_t * bytes, int64_t ne0, int64_t ne1, int64_t ne2, int64_t block, size_t block_bytes,
        const ggml_metalium_tp_upload & upload, ggml_metalium_mesh_shape mesh, std::array<uint32_t, 2> coord)
{
    const size_t row_bytes = static_cast<size_t>(ne0 / block) * block_bytes, image_bytes = row_bytes * ne1;
    for (uint32_t axis = 0; axis < 2; ++axis) {
        if (upload.state[axis].kind == ggml_metalium_axis_split_kind::split && upload.state[axis].dim == 1) {
            const int64_t shards = (axis == 0 ? mesh.rows : mesh.cols) / upload.state[axis].replicas;
            const int64_t experts = ne2 / shards, first = coord[axis] / upload.state[axis].replicas * experts;
            return std::vector<uint8_t>(bytes + first * image_bytes, bytes + (first + experts) * image_bytes);
        }
    }
    const ggml_metalium_tp_runs runs = ggml_metalium_tp_runs_of(ne0, ne1, upload, mesh, coord);
    int64_t width_held = 0;
    for (const auto & run : runs.cols) {
        width_held += run.second;
    }
    const size_t held_row_bytes = static_cast<size_t>(width_held / block) * block_bytes;
    std::vector<uint8_t> shard;
    for (int64_t i = 0; i < ne2; ++i) {
        for (const auto & [row0, count] : runs.rows) {
            if (row0 < 0) {
                shard.insert(shard.end(), static_cast<size_t>(count) * held_row_bytes, uint8_t(0));
                continue;
            }
            for (int64_t r = row0; r < row0 + count; ++r) {
                const uint8_t * row = bytes + i * image_bytes + r * row_bytes;
                for (const auto & [col0, width] : runs.cols) {
                    GGML_ASSERT((col0 < 0 || col0 % block == 0) && width % block == 0);
                    if (col0 < 0) {
                        shard.insert(shard.end(), static_cast<size_t>(width / block) * block_bytes, uint8_t(0));
                    } else {
                        shard.insert(shard.end(), row + col0 / block * block_bytes, row + (col0 + width) / block * block_bytes);
                    }
                }
            }
        }
    }
    return shard;
}

// The bytes of the stack ggml_metalium_tp_shard_blocks placed as `upload`, from the shards of the chips
// ggml_metalium_tp_host_reads names (`shards`, in its order): its inverse, a padded split's zero blocks dropped.
inline std::vector<uint8_t> ggml_metalium_tp_unshard_blocks(
        const std::vector<const uint8_t *> & shards, int64_t ne0, int64_t ne1, int64_t ne2, int64_t block, size_t block_bytes,
        const ggml_metalium_tp_upload & upload, ggml_metalium_mesh_shape mesh)
{
    const std::vector<std::array<uint32_t, 2>> reads = ggml_metalium_tp_host_reads(upload.state, mesh);
    GGML_ASSERT(shards.size() == reads.size());
    const size_t row_bytes = static_cast<size_t>(ne0 / block) * block_bytes, image_bytes = row_bytes * ne1;
    std::vector<uint8_t> bytes(image_bytes * ne2);
    for (uint32_t axis = 0; axis < 2; ++axis) {
        if (upload.state[axis].kind == ggml_metalium_axis_split_kind::split && upload.state[axis].dim == 1) {
            const int64_t experts = ne2 / static_cast<int64_t>(reads.size());
            for (size_t i = 0; i < reads.size(); ++i) {
                std::copy_n(shards[i], experts * image_bytes, bytes.data() + i * experts * image_bytes);
            }
            return bytes;
        }
    }
    for (size_t c = 0; c < reads.size(); ++c) {
        const ggml_metalium_tp_runs runs = ggml_metalium_tp_runs_of(ne0, ne1, upload, mesh, reads[c]);
        int64_t width_held = 0;
        for (const auto & run : runs.cols) {
            width_held += run.second;
        }
        const size_t held_row_bytes = static_cast<size_t>(width_held / block) * block_bytes;
        const uint8_t * in = shards[c];
        for (int64_t i = 0; i < ne2; ++i) {
            for (const auto & [row0, count] : runs.rows) {
                if (row0 < 0) {
                    in += static_cast<size_t>(count) * held_row_bytes;
                    continue;
                }
                for (int64_t r = row0; r < row0 + count; ++r) {
                    uint8_t * row = bytes.data() + i * image_bytes + r * row_bytes;
                    for (const auto & [col0, width] : runs.cols) {
                        const size_t n = static_cast<size_t>(width / block) * block_bytes;
                        if (col0 >= 0) {
                            std::copy_n(in, n, row + col0 / block * block_bytes);
                        }
                        in += n;
                    }
                }
            }
        }
    }
    return bytes;
}

// The 2-D image placed as `upload` from the shards of the chips ggml_metalium_tp_host_reads names (`shards`, in its
// order, each in its chip's own row-major order): ggml_metalium_tp_shard_2d's inverse.
template <typename T>
inline std::vector<T> ggml_metalium_tp_unshard_2d(
        const std::vector<const T *> & shards, int64_t ne0, int64_t ne1, const ggml_metalium_tp_upload & upload,
        ggml_metalium_mesh_shape mesh)
{
    const std::vector<std::array<uint32_t, 2>> reads = ggml_metalium_tp_host_reads(upload.state, mesh);
    GGML_ASSERT(shards.size() == reads.size());
    std::vector<T> image(static_cast<size_t>(ne0 * ne1));
    for (size_t i = 0; i < reads.size(); ++i) {
        const ggml_metalium_tp_runs runs = ggml_metalium_tp_runs_of(ne0, ne1, upload, mesh, reads[i]);
        const T * in = shards[i];
        int64_t width_held = 0;
        for (const auto & run : runs.cols) {
            width_held += run.second;
        }
        for (const auto & [row0, count] : runs.rows) {
            if (row0 < 0) {
                in += count * width_held;
                continue;
            }
            for (int64_t r = row0; r < row0 + count; ++r) {
                for (const auto & [col0, width] : runs.cols) {
                    if (col0 >= 0) {
                        std::copy_n(in, width, image.data() + r * ne0 + col0);
                    }
                    in += width;
                }
            }
        }
    }
    return image;
}


// How a KV root placed as `state` lays its token-major host image ([rows][heads x head_dim], `width` wide) over the
// chips: a split root's chips hold whole KV heads, so the image splits by columns as its heads split (the same
// replicas), in one piece.
inline ggml_metalium_tp_upload ggml_metalium_tp_kv_image_split(const ggml_metalium_split_state & state, int64_t width)
{
    ggml_metalium_tp_upload image;
    image.state = state;
    for (ggml_metalium_axis_split & s : image.state) {
        if (s.kind == ggml_metalium_axis_split_kind::split) {
            s.dim = 3;
            image.segments = { width };
        }
    }
    return image;
}

// --- The per-op rules ----------------------------------------------------------------------------------------------
// One tensor's split on the plan's axis, in ggml's axis order: none (replicated), a row-split partial sum, or `axis`
// cut into `shards` slices each `replicas` chips hold.
struct ggml_metalium_tp_cut {
    enum kind_t : uint8_t { none, split, partial } kind = none;
    int axis = -1;
    uint32_t replicas = 1;
    std::vector<int64_t> pieces;   // the extents along `axis` a split is cut in piece by piece; empty: one piece
    int64_t share = 0;             // a padded split's extent a chip (ggml_metalium_axis_split::share)
    bool operator==(const ggml_metalium_tp_cut & other) const {
        return kind == other.kind && axis == other.axis && replicas == other.replicas && pieces == other.pieces &&
               share == other.share;
    }
};

inline ggml_metalium_tp_cut ggml_metalium_tp_cut_of(const ggml_metalium_split_state & state, uint32_t axis)
{
    const ggml_metalium_axis_split & s = state[axis];
    return s.kind == ggml_metalium_axis_split_kind::split   ? ggml_metalium_tp_cut{ ggml_metalium_tp_cut::split, 3 - s.dim, s.replicas, {}, s.share }
         : s.kind == ggml_metalium_axis_split_kind::partial ? ggml_metalium_tp_cut{ ggml_metalium_tp_cut::partial, -1, 1, {} }
                                                            : ggml_metalium_tp_cut{};
}

inline ggml_metalium_split_state ggml_metalium_tp_state_of(const ggml_metalium_tp_cut & cut, uint32_t axis)
{
    ggml_metalium_split_state state{};
    if (cut.kind == ggml_metalium_tp_cut::split) {
        state[axis] = { ggml_metalium_axis_split_kind::split, 3 - cut.axis, cut.replicas, cut.share };
    } else if (cut.kind == ggml_metalium_tp_cut::partial) {
        state[axis].kind = ggml_metalium_axis_split_kind::partial;
    }
    return state;
}

// A node's split from its sources' (`cuts`, as each reader sees them), or why it cannot take them; `partition` lists
// the replicated sources it reads as its own slice.
struct ggml_metalium_tp_verdict {
    ggml_metalium_tp_cut cut;
    const char * refusal = nullptr;
    std::vector<int> partition;
    // the partitions' split when it is not the result's: an axis of the sources and its pieces
    int partition_axis = -1;
    std::vector<int64_t> partition_pieces;
    int64_t partition_share = 0;   // a padded split's extent a chip, for the partitions
    bool partition_early = false;  // the partitions made before the node of source 0 (ggml_metalium_tp_partition::early)
    // with a refusal: the source a recurrent store reads whole that the rule would read split as `want`
    int want_src = -1;
    ggml_metalium_tp_cut want;
};

inline ggml_metalium_tp_verdict ggml_metalium_tp_refuse(const char * reason)
{
    ggml_metalium_tp_verdict verdict;
    verdict.refusal = reason;
    return verdict;
}

// The output axis a reshape (or a contiguous view) of `src`, split on `axis` into `shards` slices, moves the split to:
// the one whose outer axes hold the same count as the source's outer axes and whose extent the slices divide, so each
// chip's slice stays one block of it (a [heads x head_dim] row split by whole heads becomes the heads axis); -1 none.
inline int ggml_metalium_tp_reshaped_axis(const ggml_tensor * node, const ggml_tensor * src, int axis, int64_t shards)
{
    int64_t outer = 1;
    for (int i = axis + 1; i < GGML_MAX_DIMS; ++i) {
        outer *= src->ne[i];
    }
    int64_t above = 1;
    for (int b = GGML_MAX_DIMS - 1; b >= 0; above *= node->ne[b--]) {
        if (above == outer && node->ne[b] > 1 && node->ne[b] % shards == 0) {
            return b;
        }
        if (above > outer) {
            break;
        }
    }
    return -1;
}

// `a`, the cut of `src`, on `node`'s shape when `node` holds `src`'s elements in their logical order (a reshape, a
// contiguous view, a copy): `src`'s own on the same shape, else the reshaped axis with each piece scaled by the axes
// inside it; nullopt when no axis keeps every piece whole slices.
inline std::optional<ggml_metalium_tp_cut> ggml_metalium_tp_reshaped(const ggml_tensor * node, const ggml_tensor * src,
                                                                    const ggml_metalium_tp_cut & a, int64_t shards)
{
    if (a.kind != ggml_metalium_tp_cut::split || ggml_are_same_shape(node, src)) {
        return a;
    }
    ggml_metalium_tp_cut cut = a;
    cut.axis = ggml_metalium_tp_reshaped_axis(node, src, a.axis, shards);
    if (cut.axis < 0) {
        return std::nullopt;
    }
    int64_t inner_src = 1, inner_dst = 1;
    for (int i = 0; i < a.axis; ++i) {
        inner_src *= src->ne[i];
    }
    for (int i = 0; i < cut.axis; ++i) {
        inner_dst *= node->ne[i];
    }
    for (int64_t & piece : cut.pieces) {
        if ((piece * inner_src) % (inner_dst * shards) != 0) {
            return std::nullopt;
        }
        piece = piece * inner_src / inner_dst;
    }
    return cut;
}

// A strided view of the contiguous `src` split on `axis` (in `pieces` along it; empty: one): the view axis that steps
// through the split axis outermost, spanning one piece whole or a run of whole pieces from a piece's start, carries the
// split; the view may start inside its first step (a gate at head_dim in each [q_h g_h] block, a conv window at its
// last taps) when each step's reads stay inside that step. -1 when none does. `start` takes the first piece's first
// index along `axis`; `spanned` the run's pieces in steps of the carrier (empty: one piece).
inline int ggml_metalium_tp_viewed_axis(const ggml_tensor * view, const ggml_tensor * src, int axis, int64_t shards,
                                        const std::vector<int64_t> & pieces = {}, int64_t * start = nullptr,
                                        std::vector<int64_t> * spanned = nullptr)
{
    const size_t offset = view->view_offs;
    const size_t inner = src->nb[axis], span = src->nb[axis] * static_cast<size_t>(src->ne[axis]);
    const int64_t at = static_cast<int64_t>((offset % span) / inner);
    int64_t first = 0, extent = src->ne[axis];
    for (int64_t piece : pieces) {
        if (at < first + piece) {
            extent = piece;
            break;
        }
        first += piece;
    }
    if (!ggml_is_contiguous(src) || at >= first + extent) {
        return -1;
    }
    if (start != nullptr) {
        *start = first;
    }
    if (spanned != nullptr) {
        spanned->clear();
    }
    int carrier = -1;
    for (int j = 0; j < GGML_MAX_DIMS; ++j) {
        if (view->ne[j] > 1 && view->nb[j] >= span && view->nb[j] % span != 0) {
            return -1;
        }
        if (view->ne[j] > 1 && view->nb[j] >= inner && view->nb[j] < span &&
            (carrier < 0 || view->nb[j] > view->nb[carrier])) {
            carrier = j;
        }
    }
    if (carrier < 0 || view->nb[carrier] % inner != 0) {
        return -1;
    }
    const int64_t step = static_cast<int64_t>(view->nb[carrier] / inner);
    const int64_t covered = step * view->ne[carrier];
    if (covered != extent) {
        // a run of whole pieces from the start of the first
        int64_t run = 0;
        std::vector<int64_t> steps;
        for (size_t p = 0, sum = 0; p < pieces.size() && run < covered; sum += pieces[p++]) {
            if (static_cast<int64_t>(sum) < first) {
                continue;
            }
            if (pieces[p] % step != 0 || (pieces[p] / step) % shards != 0) {
                return -1;
            }
            run += pieces[p];
            steps.push_back(pieces[p] / step);
        }
        if (at != first || run != covered || steps.size() < 2) {
            return -1;
        }
        if (spanned != nullptr) {
            *spanned = std::move(steps);
        }
    } else if (view->ne[carrier] % shards != 0) {
        return -1;
    }
    // what one carrier step reads stays inside that step from its offset in the piece
    size_t reach = ggml_type_size(view->type);
    for (int j = 0; j < GGML_MAX_DIMS; ++j) {
        if (j != carrier && view->ne[j] > 1 && view->nb[j] < view->nb[carrier]) {
            reach += static_cast<size_t>(view->ne[j] - 1) * view->nb[j];
        }
    }
    if (static_cast<size_t>(at - first) * inner + offset % inner + reach > view->nb[carrier]) {
        return -1;
    }
    return carrier;
}

// Whether `view`, at the start of the strided `src`, merges runs of its dense axes and nothing else (cpy_v's rows of a
// fused QKV's V): a reshape of `src`. `first` takes each view axis's first source axis (-1 for an extent of one).
inline bool ggml_metalium_tp_merges(const ggml_tensor * view, const ggml_tensor * src,
                                    std::array<int, GGML_MAX_DIMS> * first = nullptr)
{
    if (view->op != GGML_OP_VIEW || view->view_offs != (src->view_src != nullptr ? src->view_offs : 0) ||
        ggml_nelements(view) != ggml_nelements(src)) {
        return false;
    }
    std::array<int, GGML_MAX_DIMS> runs;
    runs.fill(-1);
    int j = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (view->ne[i] == 1) {
            continue;
        }
        while (j < GGML_MAX_DIMS && src->ne[j] == 1) {
            ++j;
        }
        if (j == GGML_MAX_DIMS || view->nb[i] != src->nb[j]) {
            return false;
        }
        runs[i] = j;
        int64_t n = src->ne[j];
        while (n < view->ne[i] && j + 1 < GGML_MAX_DIMS && src->nb[j + 1] == src->nb[j] * static_cast<size_t>(src->ne[j])) {
            n *= src->ne[++j];
        }
        if (n != view->ne[i]) {
            return false;
        }
        ++j;
    }
    if (first != nullptr) {
        *first = runs;
    }
    return true;
}

// Whether `view` is the final-state view of the GATED_DELTA_NET result `gdn` (the rows past its T x B output rows,
// [S_v, S_v, H, B] contiguous, one snapshot): its heads are the result row's, the state of each chip's heads flat
// after its own output rows.
inline bool ggml_metalium_tp_gdn_state_view(const ggml_tensor * view, const ggml_tensor * gdn)
{
    if (view->op != GGML_OP_VIEW || gdn->op != GGML_OP_GATED_DELTA_NET || gdn->src[2] == nullptr) {
        return false;
    }
    const ggml_tensor * v = gdn->src[2];
    const int64_t S = v->ne[0], H = v->ne[1];
    return view->view_offs == gdn->nb[1] * static_cast<size_t>(v->ne[2] * v->ne[3]) && ggml_is_contiguous(view) &&
           view->ne[0] == S && view->ne[1] == S && view->ne[2] == H && view->ne[3] == v->ne[3];
}

// The rule of `node` given its sources' cuts (all of one plan's axis over `chips`).
inline ggml_metalium_tp_verdict ggml_metalium_tp_rule(
        const ggml_tensor * node, const std::array<ggml_metalium_tp_cut, GGML_MAX_SRC> & cuts, int64_t chips)
{
    using cut_t = ggml_metalium_tp_cut;
    const auto split = [](int axis, uint32_t replicas = 1) { return cut_t{ cut_t::split, axis, replicas, {} }; };
    const auto shards = [chips](const cut_t & c) { return chips / c.replicas; };
    const auto local = [&](const ggml_tensor * t, const cut_t & c) { return t->ne[c.axis] / shards(c); };
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (cuts[i].kind == cut_t::partial) {
            return ggml_metalium_tp_refuse("a partial sum is read before its reduction");
        }
    }
    const cut_t & a = cuts[0];
    const cut_t & b = cuts[1];
    const bool elementwise = node->op == GGML_OP_ADD || node->op == GGML_OP_SUB || node->op == GGML_OP_MUL ||
                             node->op == GGML_OP_DIV || node->op == GGML_OP_SCALE || node->op == GGML_OP_UNARY ||
                             node->op == GGML_OP_DUP || node->op == GGML_OP_CLAMP;
    // the ops that keep a split in pieces: those that leave its axis whole, move it, or read each piece alike
    const bool keeps_pieces = elementwise || node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID ||
        node->op == GGML_OP_ADD_ID || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_CONT ||
        node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_RMS_NORM ||
        node->op == GGML_OP_NORM || node->op == GGML_OP_L2_NORM || node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_CPY ||
        node->op == GGML_OP_CONCAT || node->op == GGML_OP_SSM_CONV || node->op == GGML_OP_GATED_DELTA_NET;
    if (std::any_of(cuts.begin(), cuts.end(), [](const cut_t & c) { return !c.pieces.empty(); }) && !keeps_pieces) {
        return ggml_metalium_tp_refuse("a split in pieces is read by an op that does not keep them");
    }
    // a padded split passes the ops that keep its padding finite for a row-split matmul's zero rows or a gather's slice:
    // the elementwise ops but a division by it, the matmuls, a bias by expert id, a GLU of two operands, a view of a piece
    if (std::any_of(cuts.begin(), cuts.end(), [](const cut_t & c) { return c.share > 0; }) &&
        ((!elementwise && node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID && node->op != GGML_OP_ADD_ID &&
          node->op != GGML_OP_VIEW && (node->op != GGML_OP_GLU || node->src[1] == nullptr)) ||
         (node->op == GGML_OP_DIV && cuts[1].share > 0))) {
        return ggml_metalium_tp_refuse("a padded split is read by an op that does not keep its padding");
    }
    ggml_metalium_tp_verdict verdict;
    switch (node->op) {
        case GGML_OP_MUL_MAT: {
            const bool matrix = node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1;
            if (a.kind == cut_t::split && a.axis == 1 && b.kind == cut_t::none && matrix) {
                verdict.cut = split(0, a.replicas);   // a column-split weight: its output's row, in its pieces
                verdict.cut.pieces = a.pieces;
                verdict.cut.share = a.share;
            } else if (a.kind == cut_t::split && a.axis == 0 && a.replicas == 1 && b == a) {
                verdict.cut.kind = cut_t::partial;    // a row-split weight on a split row, piece by piece alike
            } else if (a.kind == cut_t::split && a.axis == 0 && a.replicas == 1 && a.pieces.empty() && b.kind == cut_t::none &&
                       matrix && (a.share > 0 || node->src[1]->ne[0] % (chips * ggml_metalium_tile_side) == 0)) {
                verdict.cut.kind = cut_t::partial;    // a row-split weight on a whole row: each chip reads its slice of it
                verdict.partition.push_back(1);
                verdict.partition_share = a.share;
            } else if (a.kind == cut_t::split && a.axis >= 2 && b.kind == cut_t::split && b.axis == a.axis && b.replicas == 1 &&
                       local(node->src[1], b) % local(node->src[0], a) == 0) {
                verdict.cut = split(a.axis);          // batched over split heads; a's local heads broadcast as globally
            } else if (a.kind == cut_t::none && !matrix && b.kind == cut_t::split && b.axis >= 2 && b.replicas == 1 &&
                       node->src[0]->ne[b.axis] % chips == 0 && local(node->src[1], b) % local(node->src[0], b) == 0) {
                verdict.cut = b;                      // a whole batched operand read as its chip's slice of b's split heads
                verdict.partition.push_back(0);
            } else if (a.kind == cut_t::none && matrix && b.kind == cut_t::split && b.axis >= 1) {
                verdict.cut = b;
            } else {
                return ggml_metalium_tp_refuse("a matmul reads its operands split in no way it can keep");
            }
            return verdict;
        }
        case GGML_OP_MUL_MAT_ID:
            // every expert's matmul as MUL_MAT's on a matrix, the ids whole
            if (cuts[2].kind != cut_t::none) {
                return ggml_metalium_tp_refuse("an expert matmul's ids are split");
            }
            if (a.kind == cut_t::split && a.axis == 1 && b.kind == cut_t::none) {
                verdict.cut = split(0, a.replicas);
                verdict.cut.pieces = a.pieces;
                verdict.cut.share = a.share;
            } else if (a.kind == cut_t::split && a.axis == 0 && a.replicas == 1 && a.pieces.empty() && b == a) {
                verdict.cut.kind = cut_t::partial;
            } else if (a.kind == cut_t::split && a.axis == 0 && a.replicas == 1 && a.pieces.empty() && b.kind == cut_t::none &&
                       (a.share > 0 || node->src[1]->ne[0] % (chips * ggml_metalium_tile_side) == 0)) {
                verdict.cut.kind = cut_t::partial;    // a row-split stack on a whole row (made on another backend): its slice
                verdict.partition.push_back(1);
                verdict.partition_share = a.share;
            } else {
                return ggml_metalium_tp_refuse("an expert matmul reads its operands split in no way it can keep");
            }
            return verdict;
        case GGML_OP_ADD_ID:
            // a bias row per expert id added to each slot: split along the row alike, or whole and read as the slice
            if (cuts[2].kind != cut_t::none || a.kind != cut_t::split || a.axis != 0) {
                return ggml_metalium_tp_refuse("a bias by expert id is added along a split other than the row, or by split ids");
            }
            if (b == a) {
                verdict.cut = a;
            } else if (b.kind == cut_t::none && a.replicas == 1 && a.pieces.empty() && a.share == 0) {
                verdict.cut = a;
                verdict.partition.push_back(1);
            } else {
                return ggml_metalium_tp_refuse("a bias by expert id is split unlike the rows it is added to");
            }
            return verdict;
        case GGML_OP_CONT:
            if (ggml_are_same_shape(node, node->src[0])) {
                break;
            }
            [[fallthrough]];   // a contiguous copy to another shape: a reshape of its copy
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW: {
            if (ggml_nelements(node) == 0) {
                // an empty view (build_rs's zeroing and extra-state copy of none, a layer past inp_out_ids at a step
                // with no output rows) computes nothing; a view of a piece of a split in pieces still takes that
                // piece's cut, which its readers (a GLU of gate and up) expect as from the same view with rows
                std::vector<int64_t> spanned;
                const int axis = node->op == GGML_OP_VIEW && !a.pieces.empty()
                    ? ggml_metalium_tp_viewed_axis(node, node->src[0], a.axis, a.share > 0 ? 1 : shards(a), a.pieces,
                                                   nullptr, &spanned) : -1;
                if (axis < 0 || (a.share > 0 && !spanned.empty())) {
                    verdict.cut = a;
                    return verdict;
                }
                verdict.cut = split(axis, a.replicas);
                verdict.cut.share = a.share / static_cast<int64_t>(a.pieces.size());
                verdict.cut.pieces = std::move(spanned);
                return verdict;
            }
            if (a.share > 0) {
                // one whole piece of a padded split in equal pieces (a fused gate_up's gate or up): the piece's share
                std::vector<int64_t> spanned;
                const int axis = a.pieces.size() > 1
                    ? ggml_metalium_tp_viewed_axis(node, node->src[0], a.axis, 1, a.pieces, nullptr, &spanned) : -1;
                if (axis < 0 || !spanned.empty()) {
                    return ggml_metalium_tp_refuse("a view or reshape cuts a padded split");
                }
                verdict.cut = split(axis);
                verdict.cut.share = a.share / static_cast<int64_t>(a.pieces.size());
                return verdict;
            }
            if (ggml_metalium_tp_gdn_state_view(node, node->src[0])) {
                // the final state: heads on axis 2, the result row's pieces in heads
                verdict.cut = split(2, a.replicas);
                for (int64_t piece : a.pieces) {
                    verdict.cut.pieces.push_back(piece / node->ne[0]);
                }
                return verdict;
            }
            const bool same = ggml_are_same_shape(node, node->src[0]) && node->view_offs == 0 &&
                              std::equal(node->nb, node->nb + GGML_MAX_DIMS, node->src[0]->nb);
            const bool merges = node->op == GGML_OP_VIEW && !same && ggml_metalium_tp_merges(node, node->src[0]);
            const bool flat = node->op != GGML_OP_VIEW || (node->view_offs == 0 && ggml_is_contiguous(node) &&
                                                           ggml_nelements(node) == ggml_nelements(node->src[0])) || merges;
            if (!a.pieces.empty() && merges) {
                return ggml_metalium_tp_refuse("a reshape reads a split in pieces");
            }
            if (flat) {
                const std::optional<cut_t> cut = ggml_metalium_tp_reshaped(node, node->src[0], a, shards(a));
                if (!cut) {
                    return ggml_metalium_tp_refuse("a view or reshape cuts a split slice");
                }
                verdict.cut = *cut;
                return verdict;
            }
            std::vector<int64_t> spanned;
            const int axis = ggml_metalium_tp_viewed_axis(node, node->src[0], a.axis, shards(a), a.pieces, nullptr, &spanned);
            if (axis < 0) {
                return ggml_metalium_tp_refuse("a view or reshape cuts a split slice");
            }
            verdict.cut = split(axis, a.replicas);
            verdict.cut.pieces = std::move(spanned);
            return verdict;
        }
        case GGML_OP_PERMUTE: {
            int32_t to[4];
            std::memcpy(to, node->op_params, sizeof(to));
            verdict.cut = a;
            verdict.cut.axis = to[a.axis];
            return verdict;
        }
        case GGML_OP_TRANSPOSE:
            verdict.cut = a;
            verdict.cut.axis = a.axis < 2 ? 1 - a.axis : a.axis;
            return verdict;
        case GGML_OP_CONCAT: {
            const int32_t dim = ggml_get_op_params_i32(node, 0);
            if (a.kind != cut_t::split || b.kind != cut_t::split) {
                verdict = ggml_metalium_tp_refuse("a concat joins a split source to a replicated one");
                verdict.want_src = a.kind == cut_t::split ? 1 : 0;
                verdict.want = a.kind == cut_t::split ? a : b;
                return verdict;
            }
            if (!(a == b) || a.axis == dim) {
                return ggml_metalium_tp_refuse("a concat joins along its split, or its sources are split unlike");
            }
            verdict.cut = a;
            return verdict;
        }
        case GGML_OP_SSM_CONV:
            // [taps + T - 1, C, B] by the kernel [taps, C]: each channel alone, [C, T, B]
            if (a.kind != cut_t::split || a.axis != 1 || !(b == a)) {
                return ggml_metalium_tp_refuse("a conv reads its input and kernel split unlike, or along its taps");
            }
            verdict.cut = a;
            verdict.cut.axis = 0;
            return verdict;
        case GGML_OP_GATED_DELTA_NET: {
            // q, k [S, H_k, T, B] by key head; v [S, H_v, T, B] in the H_v / H_k blocks of H_k heads (value head h
            // reads key head h % H_k), each cut as q, so each chip's value heads read its key heads in the same order;
            // g, beta and the state [S, S, H_v, B] as v, or g and beta whole and read as the chip's slice of each block.
            // The result [S H_v, rows]: its row in the blocks.
            const cut_t & v = cuts[2];
            const int64_t blocks = node->src[0]->ne[1] > 0 ? node->src[2]->ne[1] / node->src[0]->ne[1] : 0;
            if (ggml_get_op_params_i32(node, 0) != 1) {
                return ggml_metalium_tp_refuse("a delta-net step that keeps rollback snapshots has no split rule");
            }
            if (!(a == split(1)) || !(b == a) || v.kind != cut_t::split || v.axis != 1 || v.replicas != 1 ||
                (blocks == 1 && !(v == a)) ||
                (blocks > 1 && v.pieces != std::vector<int64_t>(static_cast<size_t>(blocks), node->src[0]->ne[1]))) {
                return ggml_metalium_tp_refuse("a delta-net step's q, k and v are not split by key head with their value blocks");
            }
            cut_t state = v;
            state.axis = 2;
            if (cuts[5].kind == cut_t::none) {
                verdict = ggml_metalium_tp_refuse("a delta-net step reads its state whole beside split heads");
                verdict.want_src = 5;
                verdict.want = state;
                return verdict;
            }
            if (!(cuts[5] == state)) {
                return ggml_metalium_tp_refuse("a delta-net step's state is split unlike its value heads");
            }
            for (int j = 3; j <= 4; ++j) {
                if (cuts[j].kind == cut_t::none) {
                    verdict.partition.push_back(j);
                } else if (!(cuts[j] == v)) {
                    return ggml_metalium_tp_refuse("a delta-net step's gate or beta is split unlike its value heads");
                }
            }
            verdict.partition_axis   = 1;
            verdict.partition_pieces = v.pieces;
            verdict.cut = split(0);
            for (int64_t piece : v.pieces) {
                verdict.cut.pieces.push_back(piece * node->src[2]->ne[0]);
            }
            return verdict;
        }
        case GGML_OP_CPY: {
            // into src 1's storage in its shape, the values in their logical order: the values' cut on that shape is
            // the destination's
            const std::optional<cut_t> mapped = a.kind == cut_t::split
                ? ggml_metalium_tp_reshaped(node->src[1], node->src[0], a, shards(a)) : std::nullopt;
            if (!mapped) {
                return ggml_metalium_tp_refuse("a copy writes values split in no way its destination's shape keeps, or "
                                               "replicated values into a split destination");
            }
            if (b.kind == cut_t::none) {
                verdict = ggml_metalium_tp_refuse("a copy writes split values into a replicated destination");
                verdict.want_src = 1;
                verdict.want = *mapped;
                return verdict;
            }
            if (!(b == *mapped)) {
                return ggml_metalium_tp_refuse("a copy writes its values split unlike its destination");
            }
            verdict.cut = b;
            return verdict;
        }
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            if (a.axis == 0) {
                return ggml_metalium_tp_refuse("a norm reduces along the split row");
            }
            verdict.cut = a;
            return verdict;
        case GGML_OP_ROPE:
            if (a.axis != 1 && a.axis != 3) {
                return ggml_metalium_tp_refuse("rope reads its split along its rotation or its positions");
            }
            if (b.kind != cut_t::none || cuts[2].kind != cut_t::none) {
                return ggml_metalium_tp_refuse("rope's positions or frequencies are split");
            }
            verdict.cut = a;
            return verdict;
        case GGML_OP_GET_ROWS:
            if (a.kind != cut_t::split || a.axis != 0 || b.kind != cut_t::none) {
                return ggml_metalium_tp_refuse("a gather reads its table split along its rows or its ids split");
            }
            verdict.cut = a;
            return verdict;
        case GGML_OP_SET_ROWS:
            // src 0 the rows, 2 the destination; the result is the destination
            if (a.kind != cut_t::split || a.axis != 0 || b.kind != cut_t::none || !(cuts[2] == a)) {
                return ggml_metalium_tp_refuse("a row write's values and destination are not split alike along the row");
            }
            verdict.cut = a;
            return verdict;
        case GGML_OP_SOFT_MAX: {
            float max_bias = 0.0f;
            std::memcpy(&max_bias, reinterpret_cast<const float *>(node->op_params) + 1, sizeof(max_bias));
            if (a.kind != cut_t::split || a.axis == 0 || max_bias != 0.0f) {
                return ggml_metalium_tp_refuse("a softmax reduces along its split, or its ALiBi slopes count global heads");
            }
            if ((b.kind != cut_t::none || (node->src[1] != nullptr && node->src[1]->ne[a.axis] != 1)) ||
                (node->src[2] != nullptr && !(cuts[2] == split(0) && local(node->src[2], cuts[2]) == local(node, a)))) {
                return ggml_metalium_tp_refuse("a softmax's mask is not broadcast along its split, or its sinks are not split alike");
            }
            verdict.cut = a;
            return verdict;
        }
        case GGML_OP_FLASH_ATTN_EXT: {
            float max_bias = 0.0f;
            std::memcpy(&max_bias, reinterpret_cast<const float *>(node->op_params) + 1, sizeof(max_bias));
            const cut_t & k = cuts[1];
            const cut_t & v = cuts[2];
            const ggml_tensor * mask = node->src[3];
            const ggml_tensor * sinks = node->src[4];
            // one KV head, whole on every chip: each chip's query heads read it as all of them do
            const bool one_kv_head = k.kind == cut_t::none && v.kind == cut_t::none && node->src[1]->ne[2] == 1 &&
                                     node->src[2]->ne[2] == 1;
            // q whole beside K and V by head (gathered in another of the scheduler's splits): read as its chip's heads
            const bool q_whole = a.kind == cut_t::none && node->src[0]->ne[2] % chips == 0;
            const bool by_heads = k.kind == cut_t::split && k.axis == 2 && v == k &&
                                  local(node->src[0], q_whole ? split(2) : a) % local(node->src[1], k) == 0;
            if (!(a == split(2) || (q_whole && by_heads)) || max_bias != 0.0f || !(by_heads || one_kv_head)) {
                return ggml_metalium_tp_refuse("attention's q, k and v are not split by whole heads alike, or its ALiBi slopes "
                                               "count global heads");
            }
            if ((mask != nullptr && (cuts[3].kind != cut_t::none || mask->ne[2] != 1)) ||
                (sinks != nullptr && !(cuts[4] == split(0) && local(sinks, cuts[4]) == local(node->src[0], q_whole ? split(2) : a)))) {
                return ggml_metalium_tp_refuse("attention's mask is not broadcast over heads, or its sinks are not split alike");
            }
            if (q_whole) {
                verdict.partition.push_back(0);
                verdict.partition_axis = 2;
            }
            verdict.cut = split(1);   // [head_dim_v, heads, tokens, streams]
            return verdict;
        }
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SCALE:
        case GGML_OP_UNARY:
        case GGML_OP_GLU:
        case GGML_OP_DUP:
        case GGML_OP_CLAMP:
            break;
        default:
            return ggml_metalium_tp_refuse("the op has no tensor-parallel rule");
    }
    if (node->op == GGML_OP_GLU && node->src[1] == nullptr && a.axis == 0) {
        return ggml_metalium_tp_refuse("a fused GLU halves its split row");
    }
    // elementwise, the shape of source 0: every source split alike, broadcast along the split, or replicated whole and
    // read as its slice
    cut_t out;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (cuts[i].kind == cut_t::split) {
            if (out.kind == cut_t::split && !(out == cuts[i])) {
                return ggml_metalium_tp_refuse("an elementwise op reads two different splits");
            }
            out = cuts[i];
        }
    }
    for (int i = 0; i < GGML_MAX_SRC && node->src[i] != nullptr; ++i) {
        if (cuts[i].kind == cut_t::split) {
            if (node->src[i]->ne[out.axis] != node->ne[out.axis]) {
                return ggml_metalium_tp_refuse("a split source broadcasts along its split");
            }
        } else if (node->src[i]->ne[out.axis] != 1) {
            if (out.replicas != 1 || out.share > 0 || (node->op != GGML_OP_ADD && node->op != GGML_OP_SUB &&
                                                        node->op != GGML_OP_MUL && node->op != GGML_OP_DIV)) {
                return ggml_metalium_tp_refuse("a replicated source cannot be read as one chip's slice");
            }
            verdict.partition.push_back(i);
        }
    }
    if (!verdict.partition.empty() && !out.pieces.empty()) {
        // a split in pieces: the chip's slice of each piece of the replicated source
        verdict.partition_axis   = out.axis;
        verdict.partition_pieces = out.pieces;
    }
    verdict.cut = out;
    return verdict;
}

// An elementwise op (a unary, a binary, a scale) or a reshape whose sources are all replicated, made split as `cut`
// because its one reader needs it so (ggml_metalium_tp_plan_graph's split gate chains): each source not broadcast along
// the split is read as its chip's slice, of each piece of it.
inline ggml_metalium_tp_verdict ggml_metalium_tp_split_replicated(const ggml_tensor * node, const ggml_metalium_tp_cut & cut)
{
    ggml_metalium_tp_verdict verdict;
    verdict.cut = cut;
    for (int i = 0; i < GGML_MAX_SRC && node->src[i] != nullptr; ++i) {
        if (node->op == GGML_OP_RESHAPE ? i == 0 : node->src[i]->ne[cut.axis] == node->ne[cut.axis]) {
            verdict.partition.push_back(i);
        }
    }
    if (node->op == GGML_OP_RESHAPE) {
        return verdict;   // the caller maps the source's slice
    }
    verdict.partition_axis   = cut.axis;
    verdict.partition_pieces = cut.pieces;
    return verdict;
}

// The rule of `node` reading a partial sum (`cuts`, each source's as it sees it), where the result can stay one: a sum
// over the chips of each chip's result is the result of the summed source. Views, reshapes, permutes and copies of it;
// a product or quotient by a replicated operand; a sum or difference of partial sums of its own shape; a scale without
// an offset; a bias by expert id added on one chip only (the bias zero-padded to one share a chip, so the first chip
// reads it whole and the others zeros, made before the expert matmul that may add it inside itself; a tile of rows or
// more, else the sum is reduced before the bias as without the late reduce, unless `decode_fold`: the one-token matmul
// adds it, moe-decode-bias.hpp). A partial sum is
// never broadcast, so the sum reduced later is never larger than the one it replaces.
inline ggml_metalium_tp_verdict ggml_metalium_tp_partial_rule(const ggml_tensor * node,
                                                             const std::array<ggml_metalium_tp_cut, GGML_MAX_SRC> & cuts,
                                                             bool decode_fold = false)
{
    using cut_t = ggml_metalium_tp_cut;
    const bool moves = node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
                       node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_CONT;
    int partials = 0;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (cuts[i].kind == cut_t::split) {
            return ggml_metalium_tp_refuse("a partial sum is read beside a split operand");
        }
        if (cuts[i].kind == cut_t::partial) {
            if (!moves && !ggml_are_same_shape(node->src[i], node)) {
                return ggml_metalium_tp_refuse("a partial sum is broadcast");
            }
            ++partials;
        }
    }
    ggml_metalium_tp_verdict verdict;
    verdict.cut.kind = cut_t::partial;
    switch (node->op) {
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_CONT:
            return verdict;
        case GGML_OP_SCALE: {
            float offset = 0.0f;
            std::memcpy(&offset, reinterpret_cast<const float *>(node->op_params) + 1, sizeof(offset));
            return offset == 0.0f ? verdict : ggml_metalium_tp_refuse("a scale adds an offset to a partial sum");
        }
        case GGML_OP_MUL:
            return partials == 1 ? verdict : ggml_metalium_tp_refuse("a product of two partial sums");
        case GGML_OP_DIV:
            return partials == 1 && cuts[0].kind == cut_t::partial ? verdict
                                                                   : ggml_metalium_tp_refuse("a partial sum divides");
        case GGML_OP_ADD:
        case GGML_OP_SUB:
            return partials == 2 ? verdict : ggml_metalium_tp_refuse("a replicated operand is added to a partial sum");
        case GGML_OP_ADD_ID:
            if (cuts[0].kind != cut_t::partial || cuts[1].kind != cut_t::none || cuts[2].kind != cut_t::none ||
                node->src[1]->ne[0] % ggml_metalium_tile_side != 0) {
                return ggml_metalium_tp_refuse("a bias by expert id on a partial sum is no whole tiles, or is itself one");
            }
            // under a tile of rows (a decode step) the matmul adds no bias inside itself, and the one-chip bias read every
            // pass costs more than the smaller collective saves
            if (ggml_nrows(node) < ggml_metalium_tile_side && !decode_fold) {
                return ggml_metalium_tp_refuse("a bias by expert id on fewer rows than a tile is added after the reduction");
            }
            verdict.partition = { 1 };
            verdict.partition_axis = 0;
            verdict.partition_share = node->src[1]->ne[0];
            verdict.partition_early = true;
            return verdict;
        default:
            return ggml_metalium_tp_refuse("the op is not linear in its partial sum");
    }
}

// The persistent leaf `t` reads, through build_rs's reshapes, row views and gather of a recurrent store, and `cut`
// (`t`'s) mapped onto that leaf; nullptr when `t` is no such read.
inline const ggml_tensor * ggml_metalium_tp_store_of(const ggml_tensor * t, ggml_metalium_tp_cut * cut, int64_t chips)
{
    while (t != nullptr && cut->kind == ggml_metalium_tp_cut::split) {
        if (t->op == GGML_OP_NONE && t->view_src == nullptr) {
            return t;
        }
        const ggml_tensor * src = t->src[0];
        if (src == nullptr) {
            return nullptr;
        }
        const bool flat = t->op == GGML_OP_RESHAPE || (t->op == GGML_OP_VIEW && t->view_offs == 0 && ggml_is_contiguous(t) &&
                                                       ggml_nelements(t) == ggml_nelements(src));
        const bool rows = cut->axis == 0 && t->ne[0] == src->ne[0] && t->ne[2] == 1 && t->ne[3] == 1 && src->ne[2] == 1 &&
                          src->ne[3] == 1 && ((t->op == GGML_OP_VIEW && ggml_is_contiguous(src) && t->nb[1] == src->nb[1] &&
                                               t->view_offs % src->nb[1] == 0) ||
                                              (t->op == GGML_OP_GET_ROWS && src->ne[0] == t->ne[0]));
        if (flat) {
            const std::optional<ggml_metalium_tp_cut> mapped = ggml_metalium_tp_reshaped(src, t, *cut, chips / cut->replicas);
            if (!mapped) {
                return nullptr;
            }
            *cut = *mapped;
        } else if (!rows) {
            return nullptr;
        }
        t = src;
    }
    return nullptr;
}

// The plan of `graph` on `mesh`: one axis, the one with more than one chip; the weights' splits from `uploads`, each
// given its layer's heads as the graph's own leaves show them (ggml_metalium_tp_weight_heads), so a pass whose weights
// sit on no buffer the upload reads (llama's no_alloc pass) plans as the load. A root `held` records is split as
// recorded, its views made outside this graph with it. With `late_reduce` a partial sum is carried through the readers
// linear in it (ggml_metalium_tp_partial_rule) and reduced at the producer a reader that is not reads, or where the
// graph's output or another split reads it. With `split_gates` a delta-net step that would read its gate or beta whole
// as its chip's slice instead splits the chain of elementwise ops that makes it (each op its only reader's), so the
// chain reads its replicated sources as their slices: the step's gates are made from each chip's own heads.
inline ggml_metalium_tp_plan ggml_metalium_tp_plan_graph(
        const ggml_cgraph * graph, ggml_metalium_mesh_shape mesh, const ggml_metalium_tp_readers & uses,
        const ggml_metalium_tp_uploads & uploads, ggml_metalium_partial_sum partial_sum = ggml_metalium_partial_sum::bf16,
        const ggml_metalium_tp_held & held = {}, bool late_reduce = false, bool decode_bias = false, bool split_gates = false)
{
    using cut_t = ggml_metalium_tp_cut;
    ggml_metalium_tp_plan plan;
    plan.mesh        = mesh;
    plan.partial_sum = partial_sum;
    if (mesh.rows > 1 && mesh.cols > 1) {
        plan.refusals.push_back({ nullptr, "the mesh is 2-D; the planner splits over one axis" });
        return plan;
    }
    plan.axis  = mesh.rows > 1 ? 0 : 1;
    plan.chips = std::max(mesh.rows, mesh.cols);
    if (plan.chips < 2) {
        return plan;
    }
    const int64_t chips = plan.chips;
    std::unordered_map<const ggml_tensor *, int> inside;   // readers among the graph's nodes
    std::vector<const ggml_tensor *> leaves;               // the leaves they read, each once
    std::unordered_map<const ggml_tensor *, std::vector<const ggml_tensor *>> readers;
    for (int i = 0; i < graph->n_nodes; ++i) {
        for (const ggml_tensor * src : graph->nodes[i]->src) {
            if (src != nullptr && inside[src]++ == 0 && src->op == GGML_OP_NONE && src->view_src == nullptr) {
                leaves.push_back(src);
            }
            if (src != nullptr) {
                readers[src].push_back(graph->nodes[i]);
            }
        }
    }
    const auto view_like = [](const ggml_tensor * t) {
        return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
    };
    // the views only readers outside this graph read, directly or through views of them
    std::unordered_set<const ggml_tensor *> host_only;
    for (int i = graph->n_nodes - 1; i >= 0; --i) {
        const ggml_tensor * node = graph->nodes[i];
        if (view_like(node) && uses(node) > 0 &&
            std::all_of(readers[node].begin(), readers[node].end(), [&](const ggml_tensor * r) { return host_only.count(r) != 0; })) {
            host_only.insert(node);
        }
    }
    std::unordered_map<const ggml_tensor *, ggml_metalium_tp_upload> uploaded;
    const auto upload_of = [&](const ggml_tensor * t) -> const ggml_metalium_tp_upload & {
        auto it = uploaded.find(t);
        if (it == uploaded.end()) {
            const std::optional<ggml_metalium_tp_heads> heads = ggml_metalium_tp_weight_heads(t->name, leaves);
            it = uploaded.emplace(t, uploads(t, heads ? &*heads : nullptr)).first;
        }
        return it->second;
    };
    // a split that an all_gather joins: one piece, no repeated slices, and a tiled dim (ttnn 2, 3) whole tiles per chip
    const auto gatherable = [&](const ggml_tensor * t, const cut_t & c) {
        return c.pieces.empty() && c.replicas == 1 &&
               (c.axis >= 2 || (c.share > 0 ? c.share : t->ne[c.axis] / chips) % ggml_metalium_tile_side == 0);
    };
    const auto producer = [&](const ggml_tensor * t) {
        while (view_like(t)) {
            t = t->src[0];
        }
        return t;
    };
    std::unordered_set<const ggml_tensor *> gathered;
    std::unordered_set<const ggml_tensor *> reduced;         // late_reduce: the partial sums reduced where they are made
    // moe_decode_bias: `add` a one-token bias ADD_ID that alone reads a row-split MUL_MAT_ID whose stack is no GGUF store
    // and whose expert the one-token sparse matmul adds a bias to (whole output tiles, no K fold at the chip's K)
    const auto decode_carry = [&](const ggml_tensor * add) {
        if (!decode_bias || add == nullptr || add->op != GGML_OP_ADD_ID || add->src[0] == nullptr ||
            add->src[0]->op != GGML_OP_MUL_MAT_ID) {
            return false;
        }
        const ggml_tensor * matmul = add->src[0];
        const auto r = readers.find(matmul);
        if (uses(matmul) != 1 || r == readers.end() || r->second.size() != 1 || r->second.front() != add ||
            (matmul->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        const ggml_tensor * stack = matmul->src[0];
        while (stack != nullptr && stack->view_src != nullptr) {
            stack = stack->view_src;
        }
        if (stack == nullptr || stack->op != GGML_OP_NONE || upload_of(stack).bf16_products) {
            return false;
        }
        const cut_t cut = ggml_metalium_tp_cut_of(upload_of(stack).state, plan.axis);
        const int64_t k = matmul->src[0]->ne[0];
        const int64_t local_k = cut.kind == cut_t::split && cut.axis == 0 ? (cut.share > 0 ? cut.share : k / chips) : k;
        return ggml_metalium_moe_decode_bias_carries(add, local_k);
    };
    std::unordered_map<const ggml_tensor *, cut_t> roots;   // KV roots, as their writers store into them
    std::unordered_set<const ggml_tensor *> stores;          // the roots that are recurrent stores
    // the recorded roots this graph reads or writes, and the views of them made outside it that it reads, each after
    // its source
    std::vector<const ggml_tensor *> outer;
    if (held) {
        const std::unordered_set<const ggml_tensor *> nodes(graph->nodes, graph->nodes + graph->n_nodes);
        std::unordered_set<const ggml_tensor *> listed;
        for (int i = 0; i < graph->n_nodes && !plan.mismatch; ++i) {
            for (const ggml_tensor * src : graph->nodes[i]->src) {
                const ggml_tensor * leaf = src == nullptr ? nullptr : src->view_src != nullptr ? src->view_src : src;
                if (leaf == nullptr || leaf->op != GGML_OP_NONE || leaf->view_src != nullptr) {
                    continue;
                }
                if (roots.count(leaf) == 0) {
                    const std::optional<ggml_metalium_tp_root> root = held(leaf);
                    cut_t cut = root ? ggml_metalium_tp_cut_of(root->state, plan.axis) : cut_t{};
                    if (cut.kind != cut_t::split) {
                        continue;
                    }
                    cut.pieces = root->pieces;
                    roots[leaf] = cut;
                    if (root->store) {
                        stores.insert(leaf);
                    }
                }
                std::vector<const ggml_tensor *> chain;
                const ggml_tensor * t = src;
                for (; t != leaf && nodes.count(t) == 0 && view_like(t); t = t->src[0]) {
                    chain.push_back(t);
                }
                if (t != leaf && nodes.count(t) == 0) {
                    plan.mismatch = ggml_metalium_tp_mismatch{ leaf, std::string("a split cache is read through '") + src->name +
                        "', made outside the graph by no chain of views" };
                    break;
                }
                for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                    if (listed.insert(*it).second) {
                        outer.push_back(*it);
                    }
                }
            }
        }
    }
    // split_gates: the gate-chain ops made split though their sources are replicated, each with its split
    std::unordered_map<const ggml_tensor *, cut_t> pushed;
    for (bool again = true; again && !plan.mismatch;) {
        again = false;
        plan.placement.clear();
        plan.ccls.clear();
        plan.partitions.clear();
        plan.sums.clear();
        plan.bias_carries.clear();
        plan.kv_roots.clear();
        plan.store_roots.clear();
        plan.host_reads.clear();
        plan.pieces.clear();
        const auto leaf_cut = [&](const ggml_tensor * t) {
            if (const auto root = roots.find(t); root != roots.end()) {
                return root->second;
            }
            if (t->op != GGML_OP_NONE || t->view_src != nullptr) {
                return cut_t{};
            }
            const ggml_metalium_tp_upload & upload = upload_of(t);
            cut_t cut = ggml_metalium_tp_cut_of(upload.state, plan.axis);
            if (cut.kind == cut_t::split && upload.segments.size() > 1) {
                cut.pieces = upload.segments;
            }
            return cut;
        };
        const auto seen = [&](const ggml_tensor * t) {
            if (t->op == GGML_OP_NONE && t->view_src == nullptr) {
                return leaf_cut(t);
            }
            cut_t cut = ggml_metalium_tp_cut_of(ggml_metalium_tp_visible(plan, t), plan.axis);
            if (const auto it = plan.pieces.find(t); it != plan.pieces.end() && cut.kind == cut_t::split) {
                cut.pieces = it->second;
            }
            return cut;
        };
        // where a split no all_gather joins is gathered instead: the nearest producer up its split sources that one
        // joins, the tensors after it then whole on every chip; nullptr when the split comes from a weight or a cache
        const auto gather_point = [&](const ggml_tensor * t) -> const ggml_tensor * {
            for (cut_t c = seen(t); c.kind == cut_t::split; c = seen(t)) {
                if (gatherable(t, c)) {
                    return t;
                }
                const auto carrier = std::find_if(std::begin(t->src), std::end(t->src),
                    [&](const ggml_tensor * src) { return src != nullptr && seen(src).kind == cut_t::split; });
                if (carrier == std::end(t->src)) {
                    return nullptr;
                }
                t = producer(*carrier);
                if ((t->view_src != nullptr ? t->view_src : t)->op == GGML_OP_NONE) {
                    return nullptr;
                }
            }
            return nullptr;
        };
        // whether the host read of `view` joins the split leaf `leaf` from the chips' slices: any view of a KV root split
        // by head (the cache reads back as the root's rows), a byte range of a 2-D weight split at upload
        const auto host_joins = [&](const ggml_tensor * view, const ggml_tensor * leaf) {
            if (leaf->op != GGML_OP_NONE || leaf->view_src != nullptr) {
                return false;
            }
            if (roots.count(leaf) != 0) {
                return true;
            }
            return leaf_cut(leaf).kind == cut_t::split && leaf->ne[2] == 1 && leaf->ne[3] == 1 && view->type == leaf->type &&
                   ggml_is_contiguous(view) && ggml_is_contiguous(leaf) &&
                   (ggml_blck_size(leaf->type) == 1 || view->view_offs % ggml_type_size(leaf->type) == 0);
        };
        const auto host_read = [&](const ggml_tensor * leaf, const ggml_tensor * view) {
            if (std::none_of(plan.host_reads.begin(), plan.host_reads.end(),
                             [&](const ggml_metalium_tp_host_read & r) { return r.leaf == leaf; })) {
                plan.host_reads.push_back({ leaf, view });
            }
        };
        for (const auto & [root, cut] : roots) {
            plan.placement[root] = ggml_metalium_tp_state_of(cut, plan.axis);
            (stores.count(root) != 0 ? plan.store_roots : plan.kv_roots).push_back(root);
            if (!cut.pieces.empty()) {
                plan.pieces[root] = cut.pieces;
            }
        }
        plan.outer_views.clear();
        for (const ggml_tensor * view : outer) {
            std::array<cut_t, GGML_MAX_SRC> cuts{};
            cuts[0] = seen(view->src[0]);
            if (cuts[0].kind != cut_t::split) {
                continue;
            }
            const ggml_metalium_tp_verdict verdict = ggml_metalium_tp_rule(view, cuts, chips);
            if (verdict.refusal != nullptr) {
                plan.mismatch = ggml_metalium_tp_mismatch{ view->view_src, std::string("a view of a split cache made outside the "
                    "graph, '") + view->name + "', cannot keep its split: " + verdict.refusal };
                break;
            }
            plan.placement[view] = ggml_metalium_tp_state_of(verdict.cut, plan.axis);
            if (!verdict.cut.pieces.empty()) {
                plan.pieces[view] = verdict.cut.pieces;
            }
            plan.outer_views.push_back(view);
        }
        for (int i = 0; i < graph->n_nodes && !again && !plan.mismatch; ++i) {
            ggml_tensor * node = graph->nodes[i];
            std::array<cut_t, GGML_MAX_SRC> cuts{};
            bool any = false;
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (node->src[j] != nullptr) {
                    cuts[j] = seen(node->src[j]);
                    // a split leaf (a weight as uploaded, a KV root as written) is placed where it is first read
                    if (cuts[j].kind != cut_t::none && node->src[j]->op == GGML_OP_NONE && node->src[j]->view_src == nullptr) {
                        plan.placement.try_emplace(node->src[j], ggml_metalium_tp_state_of(cuts[j], plan.axis));
                    }
                    any = any || cuts[j].kind != cut_t::none;
                }
            }
            const auto push = pushed.find(node);
            if (!any && push == pushed.end()) {
                continue;
            }
            ggml_metalium_tp_verdict verdict = any ? ggml_metalium_tp_rule(node, cuts, chips)
                                                   : ggml_metalium_tp_split_replicated(node, push->second);
            if (!any && node->op == GGML_OP_RESHAPE) {
                // a reshape's source read as its slice, the source's split mapped from the node's
                const std::optional<cut_t> mapped = ggml_metalium_tp_reshaped(node->src[0], node, push->second, chips);
                if (!mapped || !mapped->pieces.empty() != !push->second.pieces.empty()) {
                    verdict = ggml_metalium_tp_refuse("a gate chain's reshape cannot map its split onto its source");
                } else {
                    verdict.partition_axis   = mapped->axis;
                    verdict.partition_pieces = mapped->pieces;
                }
            }
            const bool reads_partial = std::any_of(cuts.begin(), cuts.end(), [](const cut_t & c) { return c.kind == cut_t::partial; });
            const bool made_partial  = verdict.refusal == nullptr && verdict.cut.kind == cut_t::partial;
            const bool carry = reads_partial && decode_carry(node);
            if ((late_reduce || carry) && reads_partial) {
                verdict = ggml_metalium_tp_partial_rule(node, cuts, carry);
                if (verdict.refusal != nullptr) {
                    // reduce each partial source where it is made, then plan again
                    for (int j = 0; j < GGML_MAX_SRC; ++j) {
                        if (node->src[j] != nullptr && cuts[j].kind == cut_t::partial) {
                            again = reduced.insert(producer(node->src[j])).second || again;
                        }
                    }
                    if (!again) {
                        plan.mismatch = ggml_metalium_tp_mismatch{ node, std::string("a partial sum reduced where it is made is "
                            "still read as one: ") + verdict.refusal };
                    }
                    break;
                }
            }
            // a recurrent store read or written whole beside split heads (build_rs's gather, the write-backs): the store
            // holds each chip's heads in its rows, as the rule would read them
            if (verdict.refusal != nullptr && verdict.want_src >= 0) {
                cut_t want = verdict.want;
                const ggml_tensor * leaf = ggml_metalium_tp_store_of(node->src[verdict.want_src], &want, chips);
                if (leaf != nullptr && roots.count(leaf) == 0 && ggml_nelements(leaf) > 0 &&
                    ggml_metalium_leaf_form_of(leaf, graph->nodes, static_cast<size_t>(graph->n_nodes)).kind ==
                        ggml_metalium_leaf_kind::store) {
                    roots[leaf] = want;
                    stores.insert(leaf);
                    again = true;
                    break;
                }
            }
            // a write of rows split along the row into a replicated KV root (the graph's uses show the leaf to be one):
            // the root holds its chip's rows, as the values; a transposed V write (rows of one value) keeps it whole
            if (verdict.refusal != nullptr && node->op == GGML_OP_SET_ROWS && cuts[0].kind == cut_t::split &&
                cuts[0].axis == 0 && cuts[0].pieces.empty() && cuts[2].kind == cut_t::none) {
                const ggml_tensor * root = ggml_metalium_storage_leaf(node->src[2]);
                if (root != nullptr && roots.count(root) == 0 && ggml_nelements(root) > 0 &&
                    ggml_metalium_leaf_form_of(root, graph->nodes, static_cast<size_t>(graph->n_nodes)).kind ==
                        ggml_metalium_leaf_kind::kv) {
                    roots[root] = cuts[0];
                    again = true;
                    break;
                }
            }
            // a view of a split leaf only the host reads: its readback joins the slices, nothing on the device reads it
            if (verdict.refusal != nullptr && host_only.count(node) != 0) {
                const ggml_tensor * leaf = node->view_src;
                if (leaf != nullptr && host_joins(node, leaf) && leaf_cut(leaf).kind == cut_t::split) {
                    host_read(leaf, node);
                    continue;
                }
            }
            if (verdict.refusal != nullptr) {
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    const ggml_tensor * src = node->src[j];
                    if (src == nullptr || cuts[j].kind != cut_t::split) {
                        continue;
                    }
                    // a view's split is its producer's: gather that, before any view of it, or further up
                    const ggml_tensor * owner = producer(src);
                    const ggml_tensor * leaf = owner->view_src != nullptr ? owner->view_src : owner;
                    const ggml_tensor * point = leaf->op == GGML_OP_NONE ? nullptr : gather_point(owner);
                    // a point gathered before this node is one that did not help; one this node added serves another source
                    if (point == nullptr || (!gathered.insert(point).second && !again)) {
                        plan.mismatch = ggml_metalium_tp_mismatch{ leaf, std::string(ggml_op_desc(node)) + " cannot read a split " +
                            (leaf->op == GGML_OP_NONE ? "weight or cache" : "result no all_gather joins") + ": " + verdict.refusal };
                        break;
                    }
                    again = true;
                }
                continue;
            }
            if (split_gates && node->op == GGML_OP_GATED_DELTA_NET && !verdict.partition.empty()) {
                // the gate and beta chains split instead: from each source back through the elementwise ops and
                // reshapes that only it reads, the split carried along the chain's head axis
                std::vector<std::pair<const ggml_tensor *, cut_t>> todo;
                for (int j : verdict.partition) {
                    cut_t c = cut_t{ cut_t::split, verdict.partition_axis, 1, {} };
                    c.pieces = verdict.partition_pieces;
                    todo.emplace_back(node->src[j], c);
                }
                bool grew = false;
                while (!todo.empty()) {
                    const auto [t, c] = todo.back();
                    todo.pop_back();
                    const bool chain_op = t->op == GGML_OP_UNARY || t->op == GGML_OP_ADD || t->op == GGML_OP_SUB ||
                        t->op == GGML_OP_MUL || t->op == GGML_OP_DIV || t->op == GGML_OP_SCALE ||
                        (t->op == GGML_OP_RESHAPE && ggml_is_contiguous(t->src[0]));
                    if (!chain_op || uses(t) != 1 || inside[t] != 1 || pushed.count(t) != 0 || t->ne[c.axis] % chips != 0) {
                        continue;
                    }
                    pushed[t] = c;
                    grew = true;
                    if (t->op == GGML_OP_RESHAPE) {
                        if (const std::optional<cut_t> up = ggml_metalium_tp_reshaped(t->src[0], t, c, chips)) {
                            todo.emplace_back(t->src[0], *up);
                        }
                        continue;
                    }
                    for (int k = 0; k < GGML_MAX_SRC && t->src[k] != nullptr; ++k) {
                        if (t->src[k]->ne[c.axis] == t->ne[c.axis] && t->src[k]->op != GGML_OP_NONE) {
                            todo.emplace_back(t->src[k], c);
                        }
                    }
                }
                if (grew) {
                    again = true;
                    break;
                }
            }
            plan.placement[node] = ggml_metalium_tp_state_of(verdict.cut, plan.axis);
            if (!verdict.cut.pieces.empty()) {
                plan.pieces[node] = verdict.cut.pieces;
            }
            // a source is read as its chip's slice of the result's split, or of the row a partial sum contracts
            const int sliced = verdict.partition_axis >= 0 ? verdict.partition_axis
                             : verdict.cut.kind == cut_t::partial ? 0 : verdict.cut.axis;
            for (int j : verdict.partition) {
                plan.partitions.push_back({ node, j, 3 - sliced, verdict.partition_pieces, verdict.partition_share,
                                            verdict.partition_early });
            }
            if (made_partial) {
                plan.sums.push_back(node);
            }
            const bool read_outside = (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || uses(node) > inside[node];
            if (verdict.cut.kind == cut_t::partial && late_reduce && read_outside && view_like(node)) {
                // a view shares its producer's storage: reduce the producer
                again = reduced.insert(producer(node)).second;
                if (!again) {
                    plan.mismatch = ggml_metalium_tp_mismatch{ node, "a view of a reduced partial sum is still one" };
                }
                break;
            }
            // moe_decode_bias: a one-token MUL_MAT_ID's partial sum goes on into its bias ADD_ID, which is reduced instead
            const auto sole = readers.find(node);
            const bool carried = !late_reduce && verdict.cut.kind == cut_t::partial && !read_outside && reduced.count(node) == 0 &&
                                 sole != readers.end() && sole->second.size() == 1 && decode_carry(sole->second.front());
            if (carry && !late_reduce && verdict.cut.kind == cut_t::partial) {
                plan.bias_carries.push_back(node);
            }
            if (verdict.cut.kind == cut_t::partial && !carried && (!late_reduce || read_outside || reduced.count(node) != 0)) {
                // the row a reduce_scatter leaves split, whole tiles per chip; else every chip the whole sum
                const bool scatter = node->ne[0] % (chips * ggml_metalium_tile_side) == 0;
                plan.ccls.push_back({ node, { scatter ? ggml_metalium_ccl_op::reduce_scatter : ggml_metalium_ccl_op::all_reduce,
                                              plan.axis, 3, partial_sum } });
            }
            const cut_t after = seen(node);
            if (after.kind == cut_t::split && (read_outside || gathered.count(node) != 0)) {
                // a gathered result replaces its storage's device tensor in place, which a view shares with its producer
                // in the producer's shape: a view is gathered at its producer, or further up
                const ggml_tensor * owner = producer(node);
                if (owner != node || !gatherable(node, after)) {
                    const ggml_tensor * leaf = owner->view_src != nullptr ? owner->view_src : owner;
                    if (leaf->op == GGML_OP_NONE && host_joins(node, leaf)) {
                        host_read(leaf, node);
                        continue;
                    }
                    const ggml_tensor * point = leaf->op == GGML_OP_NONE ? nullptr : gather_point(owner);
                    if (point == nullptr || !gathered.insert(point).second) {
                        plan.mismatch = leaf->op == GGML_OP_NONE
                            ? ggml_metalium_tp_mismatch{ leaf, std::string("a view of a split weight or cache is read whole outside the "
                                  "graph, and its readback joins only a KV root or a byte range of a 2-D weight: '") + node->name +
                                  "' of " + std::to_string(ggml_nbytes(leaf) >> 20) + " MiB" }
                            : ggml_metalium_tp_mismatch{ node, "a split result read whole is one no all_gather joins" };
                        break;
                    }
                    again = true;
                    break;
                }
                plan.ccls.push_back({ node, { ggml_metalium_ccl_op::all_gather, plan.axis, 3 - after.axis, partial_sum } });
            }
        }
    }
    if (plan.mismatch) {
        plan.placement.clear();
        plan.ccls.clear();
        plan.partitions.clear();
        plan.sums.clear();
        plan.bias_carries.clear();
        plan.kv_roots.clear();
        plan.store_roots.clear();
        plan.host_reads.clear();
        plan.outer_views.clear();
        plan.pieces.clear();
    }
    plan.split_gate_ops = plan.mismatch ? 0 : pushed.size();
    return plan;
}

// The plan's reductions of a partial sum at a node other than the row-split matmul that made it: the collectives the
// late reduce moved (none in a plan made without it).
inline size_t ggml_metalium_tp_late_reductions(const ggml_metalium_tp_plan & plan)
{
    return static_cast<size_t>(std::count_if(plan.ccls.begin(), plan.ccls.end(), [&](const ggml_metalium_tp_ccl & c) {
        return c.call.op != ggml_metalium_ccl_op::all_gather &&
            std::find(plan.sums.begin(), plan.sums.end(), c.tensor) == plan.sums.end() &&
            std::find(plan.bias_carries.begin(), plan.bias_carries.end(), c.tensor) == plan.bias_carries.end();
    }));
}

// `plan` as one word: its mesh, axis, partial-sum dtype, and every placement, collective and partition by tensor. Two
// plans that differ in any of them differ here (up to the hash); the placements mix in any order, the collectives and
// partitions in plan order.
inline uint64_t ggml_metalium_tp_plan_digest(const ggml_metalium_tp_plan & plan)
{
    const auto mix = [](uint64_t h, uint64_t v) { return (h ^ v) * 1099511628211ull; };
    const auto split = [](const ggml_metalium_axis_split & s) {
        return (static_cast<uint64_t>(s.kind) << 56 | static_cast<uint64_t>(s.replicas) << 32 | static_cast<uint32_t>(s.dim)) ^
               static_cast<uint64_t>(s.share) * 0x9e3779b97f4a7c15ull;
    };
    uint64_t placements = 0;
    for (const auto & [tensor, state] : plan.placement) {
        placements += mix(mix(mix(1469598103934665603ull, reinterpret_cast<uintptr_t>(tensor)), split(state[0])), split(state[1]));
    }
    uint64_t h = 1469598103934665603ull;
    for (uint64_t v : { uint64_t{ plan.mesh.rows }, uint64_t{ plan.mesh.cols }, uint64_t{ plan.axis }, uint64_t{ plan.chips },
                        static_cast<uint64_t>(plan.partial_sum), uint64_t{ plan.placement.size() }, placements }) {
        h = mix(h, v);
    }
    for (const ggml_metalium_tp_ccl & ccl : plan.ccls) {
        h = mix(mix(h, reinterpret_cast<uintptr_t>(ccl.tensor)), static_cast<uint64_t>(ccl.call.op) << 48 |
            static_cast<uint64_t>(ccl.call.partial_sum) << 40 | uint64_t{ ccl.call.axis } << 32 | static_cast<uint32_t>(ccl.call.dim));
    }
    for (const ggml_metalium_tp_partition & partition : plan.partitions) {
        h = mix(mix(h, reinterpret_cast<uintptr_t>(partition.reader)), uint64_t{ static_cast<uint32_t>(partition.src) } << 32 |
            static_cast<uint32_t>(partition.dim));
        for (int64_t piece : partition.pieces) {
            h = mix(h, static_cast<uint64_t>(piece));
        }
        if (partition.share > 0) {
            h = mix(h, static_cast<uint64_t>(partition.share) * 0x9e3779b97f4a7c15ull);
        }
        if (partition.early) {
            h = mix(h, 0x5bd1e995ull);
        }
    }
    return h;
}

// --- The local-shape shadow graph -------------------------------------------------------------------------------
// `graph` as one chip runs it under `plan`. A placed tensor is replaced by its twin with its local ne, which reads a
// split weight through a view of it with the chip's ne (the device store holds the chip's whole tiles). A collective
// is a GGML_OP_CUSTOM node after its tensor's twin, a partition one before its reader; every other tensor is the
// graph's own. A tensor whose last collective leaves it replicated is that collective's in-place destination
// (ggml_custom_inplace: source 0, the input source 1), so the graph's other readers read it unchanged. The added
// nodes' params follow ggml_custom_op_params with their kind, call and the plan's digest, so a graph key over the
// shadow's params mixes the plan in (C11).
enum class ggml_metalium_tp_node_kind : int32_t {
    collective = 1,
    partition  = 2,
};

struct ggml_metalium_tp_node_params {
    ggml_metalium_tp_node_kind kind;
    int32_t pieces;                // a partition's equal pieces along its dim (1: one)
    ggml_metalium_ccl_call call;   // a partition's axis and dim (its op unused)
    uint64_t digest;
};
static_assert(sizeof(ggml_custom_op_params) + sizeof(ggml_metalium_tp_node_params) <= GGML_MAX_OP_PARAMS);

inline void ggml_metalium_tp_no_cpu(ggml_tensor * dst, int ith, int nth, void * userdata)
{
    GGML_UNUSED(ith);
    GGML_UNUSED(nth);
    GGML_UNUSED(userdata);
    GGML_ABORT("%s: a mesh collective or partition has no CPU form", dst->name);
}

// The params of a node the shadow added; nullopt for any other node.
inline std::optional<ggml_metalium_tp_node_params> ggml_metalium_tp_node(const ggml_tensor * node)
{
    ggml_custom_op_params custom;
    std::memcpy(&custom, node->op_params, sizeof(custom));
    if (node->op != GGML_OP_CUSTOM || custom.fun != ggml_metalium_tp_no_cpu) {
        return std::nullopt;
    }
    ggml_metalium_tp_node_params params;
    std::memcpy(static_cast<void *>(&params), reinterpret_cast<const char *>(node->op_params) + sizeof(custom), sizeof(params));
    return params;
}

// The partial sum a shadow's reduce_scatter over ne[0] (ttnn dim 3) reads, when `node` is one; else nullptr. A reader of
// the node sees each chip's slice of the sum along ne[0].
inline ggml_tensor * ggml_metalium_tp_reduce_scatter_source(const ggml_tensor * node)
{
    if (node == nullptr || node->op != GGML_OP_CUSTOM || node->view_src != nullptr) {
        return nullptr;
    }
    const std::optional<ggml_metalium_tp_node_params> params = ggml_metalium_tp_node(node);
    if (!params || params->kind != ggml_metalium_tp_node_kind::collective ||
        params->call.op != ggml_metalium_ccl_op::reduce_scatter || params->call.dim != 3) {
        return nullptr;
    }
    return node->src[0];
}

struct ggml_metalium_tp_shadow {
    ggml_context_ptr ctx;   // the twins, the views, the added nodes and the graph (no_alloc)
    ggml_cgraph * graph = nullptr;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> local;   // a placed tensor's twin
    // the twins whose device result is FLOAT32: a partial sum's under a FLOAT32 partial-sum dtype
    std::unordered_set<const ggml_tensor *> f32_results;
    // moe_decode_bias: the partitions of a carried one-token bias (plan.bias_carries), the same every pass
    std::unordered_set<const ggml_tensor *> kept_partitions;
    // the tensors whose storage is the shadow's own, in node order: the twins and the added nodes not in place
    std::vector<ggml_tensor *> owned;
    // the views whose storage is a tensor of the graph (ggml_metalium_tp_bind): the split weights' and the in-place
    // collectives
    std::vector<ggml_tensor *> weight_views;
    std::vector<ggml_tensor *> in_place;
    // a split KV root's twin: an owning leaf of the chip's heads, which the shadow's uses show to be a root of the
    // chip's heads (ggml_metalium_leaf_form_of reads the heads from the shapes), bound to the root's storage
    std::vector<ggml_tensor *> kv_roots;
    // the twins that view another twin (reshapes, views, permutes, transposes, row writes), in node order: initialized
    // as views of their sources once those are bound (ggml_backend_view_init)
    std::vector<ggml_tensor *> views;
};

// `view` (a VIEW of the contiguous `src`, the carrier its split axis's, ggml_metalium_tp_viewed_axis) on one chip of
// `shards`: the carrier's extent and every stride and offset past the split axis cut by the shards; its piece's start
// along the split axis (`start`) the chip's slice of the pieces before it, its offset inside a step kept. Of a padded
// split in equal pieces of `piece`, the carrier's extent is the chip's `share` of a piece and the strides past the
// split axis the chip's span of it.
inline ggml_tensor * ggml_metalium_tp_local_view(ggml_context * ctx, const ggml_tensor * view, ggml_tensor * local_src,
                                                 const ggml_tensor * src, int axis, int carrier, int64_t shards,
                                                 int64_t start = 0, int64_t share = 0, int64_t piece = 0)
{
    const size_t inner = src->nb[axis], span = inner * static_cast<size_t>(src->ne[axis]);
    const size_t local_span = share > 0 ? inner * static_cast<size_t>(local_src->ne[axis]) : span / shards;
    std::array<int64_t, GGML_MAX_DIMS> ne = { view->ne[0], view->ne[1], view->ne[2], view->ne[3] };
    std::array<size_t, GGML_MAX_DIMS> nb = { view->nb[0], view->nb[1], view->nb[2], view->nb[3] };
    ne[carrier] = share > 0 ? share : ne[carrier] / shards;
    for (size_t & stride : nb) {
        stride = stride >= span ? stride / span * local_span : stride;
    }
    const int64_t local_start = share > 0 ? start / piece * share : start / shards;
    const size_t offset = view->view_offs / span * local_span + static_cast<size_t>(local_start) * inner +
                          (view->view_offs % span - static_cast<size_t>(start) * inner);
    return ggml_view_4d(ctx, local_src, ne[0], ne[1], ne[2], ne[3], nb[1], nb[2], nb[3], offset);
}

// The shadow of `graph` under `plan`. Its nodes are `graph`'s in order with the collectives and partitions added; the
// views of split weights and the KV root twins are not nodes. Its use counts are the originals' (`uses`, the whole
// graph's): a tensor's readers among the shadow's nodes and, for a tensor of the graph, its readers outside the split;
// an in-place collective takes its destination's, whose readers read its storage.
inline ggml_metalium_tp_shadow ggml_metalium_tp_shadow_graph(
        const ggml_cgraph * graph, const ggml_metalium_tp_plan & plan, const ggml_metalium_tp_readers & uses)
{
    ggml_metalium_tp_shadow shadow;
    const uint64_t digest = ggml_metalium_tp_plan_digest(plan);
    std::unordered_map<const ggml_tensor *, int> inside;   // a tensor of the split's readers among its nodes
    for (int i = 0; i < graph->n_nodes; ++i) {
        inside.try_emplace(graph->nodes[i], 0);
        for (const ggml_tensor * src : graph->nodes[i]->src) {
            if (src != nullptr) {
                inside[src]++;
            }
        }
    }
    // a twin or a view per placement, a node per collective and partition; each of them and each tensor of the split a
    // key of the use counts
    const size_t created = plan.placement.size() + plan.ccls.size() + plan.partitions.size();
    const size_t size    = inside.size() + created;
    ggml_init_params init = { created * ggml_tensor_overhead() + ggml_graph_overhead_custom(size, false), nullptr, true };
    shadow.ctx.reset(ggml_init(init));
    ggml_context * ctx = shadow.ctx.get();
    shadow.graph = ggml_new_graph_custom(ctx, size, false);
    // zeroed whole, so a graph key over the params sees no padding
    const auto add = [&](ggml_tensor * node, ggml_metalium_tp_node_kind kind, const ggml_metalium_ccl_call & call,
                         int32_t pieces = 1) {
        ggml_custom_op_params custom;
        ggml_metalium_tp_node_params params;
        std::memset(&custom, 0, sizeof(custom));
        std::memset(static_cast<void *>(&params), 0, sizeof(params));
        custom.fun     = ggml_metalium_tp_no_cpu;
        custom.n_tasks = 1;
        params.kind    = kind;
        params.pieces  = pieces;
        params.call    = call;
        params.digest  = digest;
        std::memset(node->op_params, 0, sizeof(node->op_params));
        std::memcpy(node->op_params, &custom, sizeof(custom));
        std::memcpy(reinterpret_cast<char *>(node->op_params) + sizeof(custom), &params, sizeof(params));
        node->flags |= GGML_TENSOR_FLAG_COMPUTE;   // a pass skips a node without it (an unselected branch's)
        ggml_graph_add_node(shadow.graph, node);
        (node->view_src != nullptr ? shadow.in_place : shadow.owned).push_back(node);
        return node;
    };
    const auto shards_of = [&](const ggml_metalium_split_state & state) {
        const ggml_metalium_axis_split & s = state[plan.axis];
        return s.kind == ggml_metalium_axis_split_kind::split ? static_cast<int64_t>(plan.chips / s.replicas) : int64_t{ 1 };
    };
    // what a twin reads for `t`: its twin's last collective or the twin, a split weight's view, a KV root's twin, or
    // `t` itself
    std::unordered_map<const ggml_tensor *, ggml_tensor *> value;
    const auto read = [&](ggml_tensor * t) {
        if (const auto it = value.find(t); it != value.end()) {
            return it->second;
        }
        const auto placed = plan.placement.find(t);
        if (placed == plan.placement.end()) {
            return t;
        }
        const auto ne = ggml_metalium_tp_local_ne(t, placed->second, plan.mesh);
        if (std::find(plan.kv_roots.begin(), plan.kv_roots.end(), t) != plan.kv_roots.end() ||
            std::find(plan.store_roots.begin(), plan.store_roots.end(), t) != plan.store_roots.end()) {
            ggml_tensor * root = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, ne.data());
            ggml_format_name(root, "%s (local)", t->name);
            shadow.kv_roots.push_back(root);
            shadow.local[t] = root;
            return value[t] = root;
        }
        ggml_tensor * view = ggml_view_tensor(ctx, t);
        std::copy(ne.begin(), ne.end(), view->ne);
        shadow.weight_views.push_back(view);
        return value[t] = view;
    };
    // a partition node of `reader`'s source j
    const auto partition_node = [&](const ggml_metalium_tp_partition & partition, ggml_tensor * src) {
        ggml_metalium_split_state slice{};
        slice[plan.axis] = { ggml_metalium_axis_split_kind::split, partition.dim, 1, partition.share };
        const auto sliced = ggml_metalium_tp_local_ne(src, slice, plan.mesh);
        return add(ggml_custom_4d(ctx, src->type, sliced[0], sliced[1], sliced[2], sliced[3], &src, 1,
            ggml_metalium_tp_no_cpu, 1, nullptr), ggml_metalium_tp_node_kind::partition,
            { ggml_metalium_ccl_op::all_gather, plan.axis, partition.dim, plan.partial_sum },
            std::max<int32_t>(1, static_cast<int32_t>(partition.pieces.size())));
    };
    // the early partitions by the node they go before, and each one made
    std::unordered_map<const ggml_tensor *, std::vector<const ggml_metalium_tp_partition *>> early;
    std::unordered_map<const ggml_metalium_tp_partition *, ggml_tensor *> made_early;
    const std::unordered_set<const ggml_tensor *> nodes(graph->nodes, graph->nodes + graph->n_nodes);
    for (const ggml_metalium_tp_partition & partition : plan.partitions) {
        if (partition.early && nodes.count(partition.reader->src[0]) != 0) {
            early[partition.reader->src[0]].push_back(&partition);
        }
    }
    // the views of a split root made outside the graph first: views of its twin, not nodes
    const size_t outer = plan.outer_views.size();
    for (size_t i = 0; i < outer + static_cast<size_t>(graph->n_nodes); ++i) {
        ggml_tensor * node = const_cast<ggml_tensor *>(i < outer ? plan.outer_views[i] : graph->nodes[i - outer]);
        if (const auto before = early.find(node); i >= outer && before != early.end()) {
            for (const ggml_metalium_tp_partition * partition : before->second) {
                made_early[partition] = partition_node(*partition, read(partition->reader->src[partition->src]));
                if (partition->src == 1 && std::find(plan.bias_carries.begin(), plan.bias_carries.end(), partition->reader) !=
                                               plan.bias_carries.end()) {
                    shadow.kept_partitions.insert(made_early[partition]);
                }
            }
        }
        const auto placed = plan.placement.find(node);
        if (placed == plan.placement.end()) {
            ggml_graph_add_node(shadow.graph, node);
            continue;
        }
        std::array<ggml_tensor *, GGML_MAX_SRC> srcs{};
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (node->src[j] == nullptr) {
                continue;
            }
            ggml_tensor * src = read(node->src[j]);
            const auto partition = std::find_if(plan.partitions.begin(), plan.partitions.end(),
                [&](const ggml_metalium_tp_partition & p) { return p.reader == node && p.src == j; });
            if (partition != plan.partitions.end()) {
                const auto made = made_early.find(&*partition);
                src = made != made_early.end() ? made->second : partition_node(*partition, src);
            }
            srcs[j] = src;
        }
        const auto ne = ggml_metalium_tp_local_ne(node, placed->second, plan.mesh);
        const int64_t shards = shards_of(placed->second);
        ggml_tensor * twin = nullptr;
        switch (node->op) {
            case GGML_OP_RESHAPE:
                twin = ggml_reshape_4d(ctx, srcs[0], ne[0], ne[1], ne[2], ne[3]);
                break;
            case GGML_OP_VIEW: {
                const ggml_tensor * src = node->src[0];
                if (placed->second[plan.axis].kind == ggml_metalium_axis_split_kind::partial) {
                    // a view of a partial sum: every chip holds the whole shape
                    size_t offset = 0;
                    std::memcpy(&offset, node->op_params, sizeof(offset));
                    twin = ggml_view_4d(ctx, srcs[0], ne[0], ne[1], ne[2], ne[3], node->nb[1], node->nb[2], node->nb[3], offset);
                    break;
                }
                const int axis = 3 - ggml_metalium_tp_visible(plan, src)[plan.axis].dim;
                std::array<int, GGML_MAX_DIMS> runs;
                const auto it = plan.pieces.find(src);
                const std::vector<int64_t> pieces = it == plan.pieces.end() ? std::vector<int64_t>{} : it->second;
                const int64_t share = placed->second[plan.axis].share;
                int64_t start = 0;
                const auto carrier_of = [&] {
                    return ggml_metalium_tp_viewed_axis(node, src, axis, share > 0 ? 1 : shards, pieces, &start);
                };
                // an empty view of one piece of a split in pieces reads that piece as with rows
                const bool empty = ggml_nelements(node) == 0;
                const int carrier = (empty && !pieces.empty() && plan.pieces.count(node) == 0) ? carrier_of() : -1;
                if (empty && carrier < 0) {
                    twin = ggml_view_4d(ctx, srcs[0], ne[0], ne[1], ne[2], ne[3], node->nb[1], node->nb[2], node->nb[3], 0);
                } else if (empty) {
                    twin = ggml_metalium_tp_local_view(ctx, node, srcs[0], src, axis, carrier, shards, start, share,
                                                       share > 0 ? pieces.front() : 0);
                } else if (ggml_metalium_tp_gdn_state_view(node, src)) {
                    // the chip's heads' state, flat after its own output rows
                    const size_t row = srcs[0]->nb[1];
                    twin = ggml_view_4d(ctx, srcs[0], ne[0], ne[1], ne[2], ne[3], ggml_row_size(node->type, ne[0]),
                        ggml_row_size(node->type, ne[0] * ne[1]), ggml_row_size(node->type, ne[0] * ne[1] * ne[2]),
                        node->view_offs / src->nb[1] * row);
                } else if (node->view_offs == 0 && ggml_is_contiguous(node) && ggml_nelements(node) == ggml_nelements(src)) {
                    twin = ggml_view_4d(ctx, srcs[0], ne[0], ne[1], ne[2], ne[3], ggml_row_size(node->type, ne[0]),
                        ggml_row_size(node->type, ne[0] * ne[1]), ggml_row_size(node->type, ne[0] * ne[1] * ne[2]), 0);
                } else if (ggml_metalium_tp_merges(node, src, &runs)) {
                    std::array<size_t, GGML_MAX_DIMS> nb = { srcs[0]->nb[0] };
                    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                        nb[d] = runs[d] >= 0 ? srcs[0]->nb[runs[d]] : nb[d - 1] * static_cast<size_t>(ne[d - 1]);
                    }
                    twin = ggml_view_4d(ctx, srcs[0], ne[0], ne[1], ne[2], ne[3], nb[1], nb[2], nb[3], 0);
                } else {
                    // carrier_of sets start: call it before the call that reads start
                    const int viewed = carrier_of();
                    twin = ggml_metalium_tp_local_view(ctx, node, srcs[0], src, axis, viewed, shards, start, share,
                                                       share > 0 ? pieces.front() : 0);
                }
                break;
            }
            case GGML_OP_PERMUTE: {
                int32_t to[4];
                std::memcpy(to, node->op_params, sizeof(to));
                twin = ggml_permute(ctx, srcs[0], to[0], to[1], to[2], to[3]);
                break;
            }
            case GGML_OP_TRANSPOSE:
                twin = ggml_transpose(ctx, srcs[0]);
                break;
            case GGML_OP_SET_ROWS:
                twin = ggml_set_rows(ctx, srcs[2], srcs[0], srcs[1]);
                break;
            default: {
                // a copy into its destination and an in-place op on a split store or KV root (build_rs's zeroing, the
                // K-shift's RoPE) write the storage of their twin source, as the originals write theirs
                const bool in_place = node->view_src != nullptr &&
                    (node->op == GGML_OP_CPY ||
                     std::find(plan.store_roots.begin(), plan.store_roots.end(), node->view_src) != plan.store_roots.end() ||
                     std::find(plan.kv_roots.begin(), plan.kv_roots.end(), node->view_src) != plan.kv_roots.end());
                twin = in_place ? ggml_view_tensor(ctx, srcs[node->op == GGML_OP_CPY ? 1 : 0])
                                : ggml_new_tensor(ctx, node->type, GGML_MAX_DIMS, ne.data());
                twin->op = node->op;
                std::memcpy(twin->op_params, node->op_params, sizeof(node->op_params));
                std::copy(srcs.begin(), srcs.end(), twin->src);
                break;
            }
        }
        GGML_ASSERT(std::equal(ne.begin(), ne.end(), twin->ne) && "metalium: a twin's local ne is not its plan's");
        twin->flags = node->flags & ~GGML_TENSOR_FLAG_OUTPUT;   // a gathered output is its collective's destination
        ggml_format_name(twin, "%s (local)", node->name);
        if (i >= outer) {
            ggml_graph_add_node(shadow.graph, twin);
        }
        (twin->view_src != nullptr ? shadow.views : shadow.owned).push_back(twin);
        shadow.local[node] = twin;
        if (placed->second[plan.axis].kind == ggml_metalium_axis_split_kind::partial &&
            plan.partial_sum != ggml_metalium_partial_sum::bf16) {
            shadow.f32_results.insert(twin);
        }
        ggml_tensor * last = twin;
        ggml_metalium_split_state state = placed->second;
        for (const ggml_metalium_tp_ccl & ccl : plan.ccls) {
            if (ccl.tensor != node) {
                continue;
            }
            state = ggml_metalium_ccl_result(ccl.call, state);
            ggml_tensor * input = last;
            if (state == ggml_metalium_split_state{}) {
                last = ggml_custom_inplace(ctx, node, &input, 1, ggml_metalium_tp_no_cpu, 1, nullptr);
            } else {
                const auto out = ggml_metalium_tp_local_ne(node, state, plan.mesh);
                last = ggml_custom_4d(ctx, node->type, out[0], out[1], out[2], out[3], &input, 1, ggml_metalium_tp_no_cpu,
                    1, nullptr);
            }
            add(last, ggml_metalium_tp_node_kind::collective, ccl.call);
        }
        value[node] = last;
    }

    ggml_hash_set & set = shadow.graph->visited_hash_set;
    const auto count = [&](const ggml_tensor * t) -> int32_t & {
        const size_t pos = ggml_hash_find(&set, t);
        GGML_ASSERT(pos != GGML_HASHSET_FULL);
        if (!ggml_bitset_get(set.used, pos)) {
            set.keys[pos] = const_cast<ggml_tensor *>(t);
            ggml_bitset_set(set.used, pos);
            shadow.graph->use_counts[pos] = 0;
        }
        return shadow.graph->use_counts[pos];
    };
    for (int i = 0; i < shadow.graph->n_nodes; ++i) {
        count(shadow.graph->nodes[i]);
        for (const ggml_tensor * src : shadow.graph->nodes[i]->src) {
            if (src != nullptr) {
                count(src)++;
            }
        }
    }
    for (const auto & [tensor, readers] : inside) {
        if (const size_t pos = ggml_hash_find(&set, tensor); pos != GGML_HASHSET_FULL && ggml_bitset_get(set.used, pos)) {
            shadow.graph->use_counts[pos] += uses(tensor) - readers;
        }
    }
    for (const ggml_tensor * collective : shadow.in_place) {
        count(collective) = uses(collective->view_src);
    }
    return shadow;
}

// The shadow's own tensors in one buffer as ggml's graph allocator lays out a graph: each lives from the node that makes
// it to its last reader in the shadow's node order (a reader of a view reads its source), and a block whose tensor is
// past its last reader is taken again by a later one. A tensor made by no node lives through the graph.
struct ggml_metalium_tp_shadow_layout {
    size_t bytes = 0;              // the peak, plus one alignment of slack for a base that is not aligned
    std::vector<size_t> offsets;   // from the aligned base, in shadow.owned order, each a multiple of the alignment
};

inline ggml_metalium_tp_shadow_layout ggml_metalium_tp_shadow_layout_of(
        const ggml_metalium_tp_shadow & shadow, size_t alignment, const std::function<size_t(const ggml_tensor *)> & alloc_size)
{
    const size_t n = shadow.owned.size();
    const int nodes = shadow.graph->n_nodes;
    std::unordered_map<const ggml_tensor *, size_t> index;
    for (size_t i = 0; i < n; ++i) {
        index.emplace(shadow.owned[i], i);
    }
    const auto storage = [&index](const ggml_tensor * t) -> std::optional<size_t> {
        while (t->view_src != nullptr) {
            t = t->view_src;
        }
        const auto it = index.find(t);
        return it == index.end() ? std::nullopt : std::optional<size_t>(it->second);
    };
    std::vector<int> first(n, nodes), last(n, -1);
    for (int j = 0; j < nodes; ++j) {
        const ggml_tensor * node = shadow.graph->nodes[j];
        if (const auto i = storage(node)) {
            first[*i] = std::min(first[*i], j);
            last[*i] = std::max(last[*i], j);
        }
        for (const ggml_tensor * src : node->src) {
            if (src == nullptr) {
                continue;
            }
            if (const auto i = storage(src)) {
                last[*i] = std::max(last[*i], j);
            }
        }
    }
    std::vector<std::vector<size_t>> made(nodes + 1), done(nodes + 1);
    for (size_t i = 0; i < n; ++i) {
        if (first[i] == nodes) {
            first[i] = 0;
            last[i] = nodes;
        }
        made[first[i]].push_back(i);
        done[std::max(last[i], first[i])].push_back(i);
    }
    ggml_metalium_tp_shadow_layout layout;
    layout.offsets.assign(n, 0);
    std::vector<std::pair<size_t, size_t>> live;   // [begin, end), ascending
    size_t peak = 0;
    for (int j = 0; j <= nodes; ++j) {
        for (const size_t i : made[j]) {
            const size_t need = GGML_PAD(alloc_size(shadow.owned[i]), alignment);
            size_t at = 0;
            auto pos = live.begin();
            for (; pos != live.end() && pos->first < at + need; ++pos) {
                at = std::max(at, pos->second);
            }
            live.insert(pos, { at, at + need });
            layout.offsets[i] = at;
            peak = std::max(peak, at + need);
        }
        for (const size_t i : done[j]) {
            const auto pos = std::find_if(live.begin(), live.end(),
                                          [&](const std::pair<size_t, size_t> & block) { return block.first == layout.offsets[i]; });
            live.erase(pos);
        }
    }
    layout.bytes = peak + alignment;
    return layout;
}

// The device results a shadow's pass releases after each reader (keyed by the reader), as the graph's own activations
// are released: a storage the pass makes (a node, or the destination of an in-place collective) after its last reader
// in the shadow's node order (`last`: ggml_metalium_release_last_readers of the shadow's graph). A twin or an added node
// is read only inside the shadow; an original tensor goes only when the split's nodes are all its readers and all those
// of its views (`uses`: its readers in the whole graph) and `releasable` allows it. Inputs, outputs, aliases and leaves
// stay.
inline std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> ggml_metalium_tp_shadow_releases(
        const ggml_cgraph * split, const ggml_metalium_tp_shadow & shadow, const ggml_metalium_tp_readers & uses,
        const std::unordered_map<const ggml_tensor *, const ggml_tensor *> & last,
        const std::function<bool(const ggml_tensor *)> & releasable)
{
    std::unordered_map<const ggml_tensor *, int> inside;
    for (int i = 0; i < split->n_nodes; ++i) {
        inside.try_emplace(split->nodes[i], 0);
        for (const ggml_tensor * src : split->nodes[i]->src) {
            if (src != nullptr) {
                inside[src]++;
            }
        }
    }
    std::unordered_set<const ggml_tensor *> read_outside;
    for (const auto & [tensor, readers] : inside) {
        if (uses(tensor) != readers) {
            read_outside.insert(ggml_metalium_read_storage(tensor));
        }
    }
    std::unordered_set<const ggml_tensor *> made;
    for (int j = 0; j < shadow.graph->n_nodes; ++j) {
        made.insert(shadow.graph->nodes[j]);
    }
    for (const ggml_tensor * collective : shadow.in_place) {
        made.insert(collective->view_src);
    }
    const std::unordered_set<const ggml_tensor *> own(shadow.owned.begin(), shadow.owned.end());
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> releases;
    for (const auto & [tensor, reader] : last) {
        if (made.count(tensor) == 0 || tensor->view_src != nullptr || tensor->op == GGML_OP_NONE || tensor->op == GGML_OP_VIEW ||
            tensor->op == GGML_OP_RESHAPE || tensor->op == GGML_OP_PERMUTE || tensor->op == GGML_OP_TRANSPOSE ||
            (tensor->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) != 0 ||
            (own.count(tensor) == 0 && read_outside.count(tensor) != 0) || !releasable(tensor)) {
            continue;
        }
        releases[reader].push_back(const_cast<ggml_tensor *>(tensor));
    }
    return releases;
}

// --- The shadows' one buffer and the plan cache -------------------------------------------------------------------
// A backend's shadows share one buffer, sized to the largest layout: splits run one at a time, and a twin's device
// storage is its extra, made per op and released like the graph's other activations, so the buffer charges the device
// for one split's peak. A full plan cache drops the split computed least recently; one never computed (llama's
// split-only and reserve graphs) goes first, the older plan on a tie.
struct ggml_metalium_tp_split_use {
    uint64_t planned  = 0;   // serials of one counter; 0: never
    uint64_t computed = 0;
};

inline bool ggml_metalium_tp_evicts_before(const ggml_metalium_tp_split_use & a, const ggml_metalium_tp_split_use & b)
{
    return std::tie(a.computed, a.planned) < std::tie(b.computed, b.planned);
}

// --- Binding the shadow to the graph's storage, before each pass ---------------------------------------------------
// A view the shadow reads in place of `view->view_src` takes that tensor's storage as currently allocated: its buffer,
// address and backend extra.
inline void ggml_metalium_tp_bind_view(ggml_tensor * view)
{
    const ggml_tensor * storage = view->view_src;
    view->buffer = storage->buffer;
    view->data   = storage->data == nullptr ? nullptr : static_cast<char *>(storage->data) + view->view_offs;
    view->extra  = storage->extra;
}

// Why one chip cannot read the split weight `view` from a device store holding `held` per chip ([ne0, ne1], ggml
// order; nullopt: no store to read); nullptr when the store is the chip's shard. A view of the chip's ne over the whole
// weight would read the wrong values, so the shadow does not run on one.
inline const char * ggml_metalium_tp_weight_refusal(const ggml_tensor * view, std::optional<std::array<int64_t, 2>> held)
{
    if (!held) {
        return "a split weight has no device store";
    }
    const ggml_tensor * weight = view->view_src;
    if ((*held)[0] == weight->ne[0] && (*held)[1] == weight->ne[1]) {
        return "a split weight is stored whole on every chip, not as each chip's shard";
    }
    if ((*held)[0] != view->ne[0] || (*held)[1] != view->ne[1]) {
        return "a split weight's device store is neither the whole weight nor one chip's shard";
    }
    return nullptr;
}

struct ggml_metalium_tp_bind_refusal {
    const ggml_tensor * weight;
    const char * reason;
};

// Binds the in-place collectives to their destinations and each KV root twin to its root's storage, then each split
// weight's view through `bind_weight`, which binds it or answers why the chip cannot read its shard (the one place
// weight placement is known); the first refusal, the views after it unbound.
inline std::optional<ggml_metalium_tp_bind_refusal> ggml_metalium_tp_bind(
        const ggml_metalium_tp_shadow & shadow, const std::function<const char *(ggml_tensor *)> & bind_weight)
{
    for (ggml_tensor * collective : shadow.in_place) {
        ggml_metalium_tp_bind_view(collective);
    }
    for (const auto & [tensor, twin] : shadow.local) {
        if (twin->view_src == nullptr && twin->op == GGML_OP_NONE) {   // a KV root's twin
            twin->buffer = tensor->buffer;
            twin->data   = tensor->data;
            twin->extra  = tensor->extra;
        }
    }
    for (ggml_tensor * view : shadow.weight_views) {
        if (const char * reason = bind_weight(view)) {
            return ggml_metalium_tp_bind_refusal{ view->view_src, reason };
        }
    }
    return std::nullopt;
}
