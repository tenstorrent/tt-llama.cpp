// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"

#include <array>
#include <cstdint>
#include <optional>

// A VIEW which packs several dense child dimensions inside each row of a contiguous parent (the Q/K/V slices of a fused
// projection): each row starts at a fixed parent-row pitch. A parent of any rank is read as rows of its width
// ([W, R1, R2, R3] is R1 R2 R3 rows of W), as in the Mamba-2 head split of the SILU result [d_xbc, T, S].
struct MetaliumRowBlockViewPlan {
    uint32_t parent_rows = 0;
    uint32_t parent_width = 0;
    uint32_t row_begin = 0;
    uint32_t row_count = 0;
    uint32_t column_start = 0;
    uint32_t column_count = 0;
    uint32_t packed_dims = 0;
};

std::optional<MetaliumRowBlockViewPlan> metalium_plan_row_block_view(
        const ggml_tensor * source,
        const ggml_tensor * view);

// A VIEW whose dimensions each walk one storage dimension, in storage order, while the storage dimensions no view
// dimension walks stay pinned at the offset's index (per-expert slices of a MoE result, K/V rows of a fused projection).
// Bounds are in GGML dimension order.
struct MetaliumSliceViewPlan {
    std::array<uint32_t, GGML_MAX_DIMS> start;
    std::array<uint32_t, GGML_MAX_DIMS> end;
    std::array<uint32_t, GGML_MAX_DIMS> step;
};

std::optional<MetaliumSliceViewPlan> metalium_plan_slice_view(
        const ggml_tensor * storage,
        const ggml_tensor * view);

// A VIEW whose dimensions 0 and 1 both walk storage dimension 0 one element apart: ggml's unfold into overlapping windows
// of ne[0] values (the conv-state rollback writes the last ne[1] windows with one SET_ROWS). Window w is the slice
// `window` moved w elements along storage dimension 0. Bounds are in GGML dimension order.
struct MetaliumWindowViewPlan {
    MetaliumSliceViewPlan window;
    uint32_t windows = 0;
};

std::optional<MetaliumWindowViewPlan> metalium_plan_window_view(
        const ggml_tensor * storage,
        const ggml_tensor * view);

// A VIEW whose dimensions walk one storage dimension more than once (the per-head split of a fused projection): the
// storage reshaped into a frame with one dimension per view dimension, then sliced. Within one storage dimension each
// stride must divide the next and the largest the dimension. TTNN order (outer first), left-padded with ones.
struct MetaliumPackedViewPlan {
    std::array<uint32_t, GGML_MAX_DIMS> shape;
    std::array<uint32_t, GGML_MAX_DIMS> start;
    std::array<uint32_t, GGML_MAX_DIMS> end;
    std::array<uint32_t, GGML_MAX_DIMS> step;
};

std::optional<MetaliumPackedViewPlan> metalium_plan_packed_view(
        const ggml_tensor * storage,
        const ggml_tensor * view);

// A VIEW whose dimensions walk the storage out of their own order (a head-major read of a token-major cache): the view
// sorted by stride is a packed view, permuted back after the slice. order[j] is the view dimension the sorted
// dimension j walks; sorted_ne the sorted extents. GGML order.
struct MetaliumPermutedViewPlan {
    MetaliumPackedViewPlan frame;
    std::array<int64_t, GGML_MAX_DIMS> sorted_ne;
    std::array<int, GGML_MAX_DIMS> order;
};

std::optional<MetaliumPermutedViewPlan> metalium_plan_permuted_view(
        const ggml_tensor * storage,
        const ggml_tensor * view);

// A contiguous 1-D VIEW, the flat element range [offset, offset + length) of a storage realized as [d0, d1, R, W], read
// from the rows it touches (flattening the whole storage into one row would pad it to a tile's height). The band is the
// tile-row band of the touched rows in their [d0, d1] slab, or of the storage as [1, 1, d0 d1 R, W] when the range
// crosses slabs (row_flatten). Inside the band the range starts at row_begin, column column_start and touches row_count
// rows. TTNN order.
struct MetaliumFlatRangePlan {
    bool row_flatten = false;
    std::array<uint32_t, GGML_MAX_DIMS> band_begin{};
    std::array<uint32_t, GGML_MAX_DIMS> band_end{};
    uint32_t row_begin = 0;
    uint32_t row_count = 0;
    uint32_t column_start = 0;
};

std::optional<MetaliumFlatRangePlan> metalium_plan_flat_range(
        const std::array<uint32_t, GGML_MAX_DIMS> & shape,
        uint64_t offset,
        uint64_t length,
        uint32_t tile_rows);

// Whether realize_ggml_view can materialize a tensor's view lineage. PERMUTE, TRANSPOSE and RESHAPE always map onto a
// device op; every VIEW on the way to the storage must be one the realizer plans (identity, row block, reshape,
// whole-row range, per-dimension slice, or packed view). The first VIEW without a plan names the result; a lineage with a
// packed-frame VIEW is packed_frame, admitted like realizable and named apart so the frame path shows in diagnostics.
enum class MetaliumViewRealization {
    realizable,
    packed_frame,   // realized through metalium_plan_packed_view or metalium_plan_permuted_view: a reshape of the
                    // storage, then a slice (and a permute)
    packed_layout,  // the view walks no frame of its storage (overlapping dimensions, strides that do not nest)
    row_crossing,   // a contiguous range that does not start and end on a storage row
};

MetaliumViewRealization metalium_plan_view_realization(const ggml_tensor * tensor);
const char * metalium_view_realization_name(MetaliumViewRealization realization);

// The element index a view's byte offset addresses; a quantized storage's offset counts blocks and must start on one.
uint64_t metalium_view_offset_elements(const ggml_tensor * storage, size_t offset);
