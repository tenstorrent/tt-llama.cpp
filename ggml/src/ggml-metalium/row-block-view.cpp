// SPDX-License-Identifier: MIT

#include "row-block-view.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

bool checked_mul(uint64_t a, uint64_t b, uint64_t * result) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    *result = a * b;
    return true;
}

bool checked_add(uint64_t a, uint64_t b, uint64_t * result) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    *result = a + b;
    return true;
}

// The storage frame the slice and packed planners index: a contiguous, unquantized storage with
// non-empty dimensions and a view of the same type whose offset starts on an element.
bool plannable_storage_view(const ggml_tensor * storage, const ggml_tensor * view) {
    if (storage == nullptr || view == nullptr || view->op != GGML_OP_VIEW ||
            view->view_src != storage || storage->view_src != nullptr ||
            storage->type != view->type || ggml_blck_size(storage->type) != 1 ||
            !ggml_is_contiguous(storage)) {
        return false;
    }
    const uint64_t element_size = ggml_type_size(storage->type);
    if (element_size == 0 || view->view_offs % element_size != 0) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (storage->ne[i] <= 0 || view->ne[i] <= 0 || storage->nb[i] == 0) {
            return false;
        }
    }
    return true;
}

// The extents and byte strides of a contiguous storage as a planner indexes it: its own, or with
// adjacent dimensions merged (metalium_plan_packed_view).
struct StorageDims {
    std::array<uint64_t, GGML_MAX_DIMS> ne;
    std::array<uint64_t, GGML_MAX_DIMS> nb;
};

StorageDims storage_dims(const ggml_tensor * storage) {
    StorageDims dims;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        dims.ne[i] = (uint64_t) storage->ne[i];
        dims.nb[i] = storage->nb[i];
    }
    return dims;
}

// The storage dimension a view dimension's stride walks: nb[i] <= stride < nb[i] * ne[i], with the
// stride a whole number of that dimension's elements. GGML_MAX_DIMS when there is none.
int walked_storage_dim(const StorageDims & dims, uint64_t stride) {
    int i = 0;
    while (i < GGML_MAX_DIMS && !(dims.nb[i] <= stride && stride < dims.nb[i] * dims.ne[i])) {
        ++i;
    }
    return i < GGML_MAX_DIMS && stride % dims.nb[i] != 0 ? GGML_MAX_DIMS : i;
}

int walked_storage_dim(const ggml_tensor * storage, uint64_t stride) {
    return walked_storage_dim(storage_dims(storage), stride);
}

} // namespace

std::optional<MetaliumRowBlockViewPlan> metalium_plan_row_block_view(
        const ggml_tensor * source,
        const ggml_tensor * view) {
    if (source == nullptr || view == nullptr || view->op != GGML_OP_VIEW ||
            view->view_src != source || source->view_src != nullptr ||
            source->type != view->type || ggml_blck_size(source->type) != 1 ||
            source->ne[0] <= 0 || source->ne[1] <= 0 ||
            source->ne[2] <= 0 || source->ne[3] <= 0 ||
            !ggml_is_contiguous(source) || view->ne[0] <= 0 || view->ne[1] <= 0 ||
            view->ne[2] <= 0 || view->ne[3] <= 0) {
        return std::nullopt;
    }

    const uint64_t element_size = ggml_type_size(source->type);
    if (element_size == 0 || source->nb[0] != element_size || view->nb[0] != element_size) {
        return std::nullopt;
    }

    // A contiguous storage of any rank is rows of its width: [W, R1, R2, R3] holds R1 * R2 * R3 rows of W.
    const uint64_t parent_width = (uint64_t) source->ne[0];
    uint64_t parent_rows = 0;
    if (!checked_mul((uint64_t) source->ne[1], (uint64_t) source->ne[2], &parent_rows) ||
            !checked_mul(parent_rows, (uint64_t) source->ne[3], &parent_rows)) {
        return std::nullopt;
    }
    uint64_t row_bytes = 0;
    if (!checked_mul(parent_width, element_size, &row_bytes) || source->nb[1] != row_bytes) {
        return std::nullopt;
    }

    uint32_t packed_dims = 0;
    uint64_t packed_elements = 1;
    for (uint32_t i = 0; i < GGML_MAX_DIMS; ++i) {
        uint64_t expected_stride = 0;
        if (!checked_mul(element_size, packed_elements, &expected_stride) ||
                view->nb[i] != expected_stride) {
            break;
        }
        if (!checked_mul(packed_elements, (uint64_t) view->ne[i], &packed_elements)) {
            return std::nullopt;
        }
        ++packed_dims;
    }
    if (packed_dims < 1 || packed_dims >= GGML_MAX_DIMS) {
        return std::nullopt;
    }

    // The first non-packed child dimension advances by one complete parent row.
    const uint32_t row_axis = packed_dims;
    if (view->nb[row_axis] != row_bytes) {
        return std::nullopt;
    }
    uint64_t row_count = 1;
    for (uint32_t i = row_axis; i < GGML_MAX_DIMS; ++i) {
        uint64_t expected_stride = 0;
        if (!checked_mul(row_bytes, row_count, &expected_stride) || view->nb[i] != expected_stride ||
                !checked_mul(row_count, (uint64_t) view->ne[i], &row_count)) {
            return std::nullopt;
        }
    }
    if (packed_elements == 0 || row_count == 0 || packed_elements > parent_width ||
            row_count > parent_rows || packed_elements > std::numeric_limits<uint32_t>::max() ||
            row_count > std::numeric_limits<uint32_t>::max()) {
        return std::nullopt;
    }

    if (view->view_offs % element_size != 0) {
        return std::nullopt;
    }
    const uint64_t offset_elements = view->view_offs / element_size;
    const uint64_t row_begin = offset_elements / parent_width;
    const uint64_t column_start = offset_elements % parent_width;
    if (row_count > parent_rows - row_begin || packed_elements > parent_width - column_start) {
        return std::nullopt;
    }

    uint64_t final_row = 0;
    uint64_t final_element = 0;
    if (!checked_add(row_begin, row_count - 1, &final_row) ||
            !checked_mul(final_row, parent_width, &final_element) ||
            !checked_add(final_element, column_start, &final_element) ||
            !checked_add(final_element, packed_elements, &final_element)) {
        return std::nullopt;
    }
    uint64_t source_elements = 0;
    if (!checked_mul(parent_width, parent_rows, &source_elements) || final_element > source_elements) {
        return std::nullopt;
    }

    MetaliumRowBlockViewPlan plan;
    plan.parent_rows = (uint32_t) parent_rows;
    plan.parent_width = (uint32_t) parent_width;
    plan.row_begin = (uint32_t) row_begin;
    plan.row_count = (uint32_t) row_count;
    plan.column_start = (uint32_t) column_start;
    plan.column_count = (uint32_t) packed_elements;
    plan.packed_dims = packed_dims;
    return plan;
}

std::optional<MetaliumSliceViewPlan> metalium_plan_slice_view(
        const ggml_tensor * storage,
        const ggml_tensor * view) {
    if (!plannable_storage_view(storage, view)) {
        return std::nullopt;
    }

    // Pin every storage dimension at the index the offset selects.
    MetaliumSliceViewPlan plan;
    uint64_t remaining = view->view_offs;
    for (int i = GGML_MAX_DIMS - 1; i >= 0; --i) {
        const uint64_t index = remaining / storage->nb[i];
        remaining %= storage->nb[i];
        if (index >= (uint64_t) storage->ne[i]) {
            return std::nullopt;
        }
        plan.start[i] = (uint32_t) index;
        plan.end[i] = (uint32_t) index + 1;
        plan.step[i] = 1;
    }

    // Each view dimension with more than one element walks the storage dimension whose
    // extent holds its stride; two view dimensions in one storage dimension (a packed
    // block) or a dimension order that is not the storage order is not a slice.
    int walked = -1;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (view->ne[d] == 1) {
            continue;
        }
        const uint64_t stride = view->nb[d];
        const int i = walked_storage_dim(storage, stride);
        if (i == GGML_MAX_DIMS || i <= walked) {
            return std::nullopt;
        }
        const uint64_t step = stride / storage->nb[i];
        const uint64_t last = plan.start[i] + (uint64_t) (view->ne[d] - 1) * step;
        if (last >= (uint64_t) storage->ne[i]) {
            return std::nullopt;
        }
        plan.step[i] = (uint32_t) step;
        plan.end[i] = (uint32_t) last + 1;
        walked = i;
    }
    return plan;
}

std::optional<MetaliumWindowViewPlan> metalium_plan_window_view(
        const ggml_tensor * storage,
        const ggml_tensor * view) {
    if (!plannable_storage_view(storage, view) || view->ne[1] < 2) {
        return std::nullopt;
    }
    const size_t element = ggml_element_size(storage);
    if (view->nb[0] != element || view->nb[1] != element) {
        return std::nullopt;
    }
    // the first window: the view with dimension 1 dropped
    ggml_tensor window = *view;
    window.ne[1] = view->ne[2];
    window.ne[2] = view->ne[3];
    window.ne[3] = 1;
    window.nb[1] = view->nb[2];
    window.nb[2] = view->nb[3];
    window.nb[3] = view->nb[3] * (size_t) view->ne[3];
    std::optional<MetaliumSliceViewPlan> first = metalium_plan_slice_view(storage, &window);
    if (!first.has_value() || first->step[0] != 1 ||
            (uint64_t) first->end[0] + (uint64_t) (view->ne[1] - 1) > (uint64_t) storage->ne[0]) {
        return std::nullopt;
    }
    MetaliumWindowViewPlan plan;
    plan.window = *first;
    plan.windows = (uint32_t) view->ne[1];
    return plan;
}

namespace {

// The packed frame of `view` over a storage laid out as `dims`. A walk that runs past the extent of a
// storage dimension other than the row sets `spilled` to that dimension and plans nothing.
std::optional<MetaliumPackedViewPlan> plan_packed_frame(const StorageDims & dims, const ggml_tensor * view, int * spilled) {
    // The index the offset pins in every storage dimension.
    std::array<uint64_t, GGML_MAX_DIMS> pinned{};
    uint64_t remaining = view->view_offs;
    for (int i = GGML_MAX_DIMS - 1; i >= 0; --i) {
        pinned[i] = remaining / dims.nb[i];
        remaining %= dims.nb[i];
        if (pinned[i] >= dims.ne[i]) {
            return std::nullopt;
        }
    }

    // The view dimensions walking each storage dimension, in view order, which must be storage
    // order and, inside one storage dimension, increasing stride (in that dimension's elements).
    struct Walk {
        uint64_t stride;
        uint64_t count;
    };
    std::array<std::array<Walk, GGML_MAX_DIMS>, GGML_MAX_DIMS> walks{};
    std::array<int, GGML_MAX_DIMS> walk_count{};
    int walked = -1;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (view->ne[d] == 1) {
            continue;
        }
        const int i = walked_storage_dim(dims, view->nb[d]);
        if (i == GGML_MAX_DIMS || i < walked) {
            return std::nullopt;
        }
        const uint64_t stride = view->nb[d] / dims.nb[i];
        if (i == walked && stride <= walks[i][walk_count[i] - 1].stride) {
            return std::nullopt;
        }
        walks[i][walk_count[i]++] = {stride, (uint64_t) view->ne[d]};
        walked = i;
    }

    // Frame dimensions, storage order and inner first: a storage dimension nobody walks stays one
    // pinned frame dimension (dropped at extent one); one walked k times splits into k sub-dimensions
    // of pitch 1, stride_1, ..., stride_{k-1}, each walked by one view dimension.
    struct FrameDim {
        uint64_t size;
        uint64_t start;
        uint64_t end;
        uint64_t step;
    };
    std::array<FrameDim, GGML_MAX_DIMS> frame{};
    int rank = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        const uint64_t extent = dims.ne[i];
        const int count = walk_count[i];
        if (count == 0) {
            if (extent == 1) {
                continue;
            }
            if (rank == GGML_MAX_DIMS) {
                return std::nullopt;
            }
            frame[rank++] = {extent, pinned[i], pinned[i] + 1, 1};
            continue;
        }
        if (rank + count > GGML_MAX_DIMS) {
            return std::nullopt;
        }
        uint64_t offset = pinned[i];
        for (int k = count - 1; k >= 0; --k) {
            const uint64_t pitch = k == 0 ? 1 : walks[i][k].stride;
            const uint64_t span = k == count - 1 ? extent : walks[i][k + 1].stride;
            if (span % pitch != 0) {
                return std::nullopt;
            }
            const uint64_t size = span / pitch;
            const uint64_t start = offset / pitch;
            offset %= pitch;
            const uint64_t step = k == 0 ? walks[i][0].stride : 1;
            const uint64_t last = start + (walks[i][k].count - 1) * step;
            if (last >= size) {
                if (k == count - 1 && i > 0) {
                    *spilled = i;
                }
                return std::nullopt;
            }
            frame[rank + k] = {size, start, last + 1, step};
        }
        rank += count;
    }

    // TTNN order, left-padded with ones.
    MetaliumPackedViewPlan plan;
    plan.shape.fill(1);
    plan.start.fill(0);
    plan.end.fill(1);
    plan.step.fill(1);
    for (int j = 0; j < rank; ++j) {
        const FrameDim & dim = frame[j];
        if (dim.size > std::numeric_limits<uint32_t>::max()) {
            return std::nullopt;
        }
        const int t = GGML_MAX_DIMS - 1 - j;
        plan.shape[t] = (uint32_t) dim.size;
        plan.start[t] = (uint32_t) dim.start;
        plan.end[t] = (uint32_t) dim.end;
        plan.step[t] = (uint32_t) dim.step;
    }
    return plan;
}

} // namespace

std::optional<MetaliumPackedViewPlan> metalium_plan_packed_view(
        const ggml_tensor * storage,
        const ggml_tensor * view) {
    if (!plannable_storage_view(storage, view)) {
        return std::nullopt;
    }
    // A walk that runs past a storage dimension other than the row continues into the next one (laid out right after
    // it, e.g. the token run of a K-shift over every stream of a [width, capacity, streams] cache): the two are planned
    // as one dimension of the frame.
    StorageDims dims = storage_dims(storage);
    for (;;) {
        int spilled = 0;
        std::optional<MetaliumPackedViewPlan> plan = plan_packed_frame(dims, view, &spilled);
        if (plan.has_value()) {
            return plan;
        }
        if (spilled == 0 || std::all_of(dims.ne.begin() + spilled + 1, dims.ne.end(), [](uint64_t ne) { return ne == 1; })) {
            break;
        }
        dims.ne[spilled] *= dims.ne[spilled + 1];
        for (int i = spilled + 1; i + 1 < GGML_MAX_DIMS; ++i) {
            dims.ne[i] = dims.ne[i + 1];
            dims.nb[i] = dims.nb[i + 1];
        }
        dims.ne[GGML_MAX_DIMS - 1] = 1;
        dims.nb[GGML_MAX_DIMS - 1] = dims.nb[GGML_MAX_DIMS - 2] * dims.ne[GGML_MAX_DIMS - 2];
    }
    // The storage as one run of elements: a walk that crosses the storage's rows is cut from the element strides alone.
    // The run is read as rows of the view's smallest stride where that stride divides it, and a frame is taken where
    // its tiles are at most twice the storage's (the reshape into it allocates them).
    const uint64_t element = ggml_type_size(storage->type);
    const uint64_t elements = (uint64_t) ggml_nelements(storage);
    uint64_t smallest = elements;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (view->ne[d] > 1) {
            smallest = std::min<uint64_t>(smallest, view->nb[d] / element);
        }
    }
    const auto tiled = [](uint64_t outer, uint64_t rows, uint64_t width) {
        constexpr uint64_t tile = 32;   // a TILE tensor pads its last two dimensions to this
        return outer * ((rows + tile - 1) / tile * tile) * ((width + tile - 1) / tile * tile);
    };
    const uint64_t storage_tiles = tiled((uint64_t) storage->ne[3] * storage->ne[2], (uint64_t) storage->ne[1], (uint64_t) storage->ne[0]);
    for (const uint64_t pitch : {smallest, uint64_t(1)}) {
        if (pitch == 0 || elements % pitch != 0) {
            continue;
        }
        StorageDims flat{};
        flat.ne = {pitch, elements / pitch, 1, 1};
        flat.nb = {element, element * pitch, element * elements, element * elements};
        int spilled = 0;
        const std::optional<MetaliumPackedViewPlan> plan = plan_packed_frame(flat, view, &spilled);
        if (plan.has_value() && tiled((uint64_t) plan->shape[0] * plan->shape[1], plan->shape[2], plan->shape[3]) <= 2 * storage_tiles) {
            return plan;
        }
    }
    return std::nullopt;
}

std::optional<MetaliumPermutedViewPlan> metalium_plan_permuted_view(
        const ggml_tensor * storage,
        const ggml_tensor * view) {
    if (!plannable_storage_view(storage, view)) {
        return std::nullopt;
    }
    // The dimensions that walk, in stride order; then the extent-one dimensions, which walk nothing.
    MetaliumPermutedViewPlan plan;
    int walking = 0;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (view->ne[d] > 1) {
            plan.order[walking++] = d;
        }
    }
    std::array<int, GGML_MAX_DIMS> view_order = plan.order;
    std::stable_sort(plan.order.begin(), plan.order.begin() + walking, [view](int a, int b) { return view->nb[a] < view->nb[b]; });
    if (std::equal(plan.order.begin(), plan.order.begin() + walking, view_order.begin())) {
        return std::nullopt;
    }
    for (int j = 1; j < walking; ++j) {
        if (view->nb[plan.order[j]] == view->nb[plan.order[j - 1]]) {
            return std::nullopt;   // two dimensions at one stride overlap
        }
    }
    for (int d = 0, j = walking; d < GGML_MAX_DIMS; ++d) {
        if (view->ne[d] <= 1) {
            plan.order[j++] = d;
        }
    }
    ggml_tensor sorted = *view;
    for (int j = 0; j < GGML_MAX_DIMS; ++j) {
        sorted.ne[j] = view->ne[plan.order[j]];
        sorted.nb[j] = view->nb[plan.order[j]];
        plan.sorted_ne[j] = sorted.ne[j];
    }
    const std::optional<MetaliumPackedViewPlan> frame = metalium_plan_packed_view(storage, &sorted);
    if (!frame.has_value()) {
        return std::nullopt;
    }
    plan.frame = *frame;
    return plan;
}

std::optional<MetaliumFlatRangePlan> metalium_plan_flat_range(
        const std::array<uint32_t, GGML_MAX_DIMS> & shape,
        uint64_t offset,
        uint64_t length,
        uint32_t tile_rows) {
    const uint64_t width = shape[3];
    const uint64_t slab_rows = shape[2];
    const uint64_t rows = (uint64_t) shape[0] * shape[1] * slab_rows;
    if (width == 0 || rows == 0 || tile_rows == 0 || length == 0 || length > rows * width ||
            offset > rows * width - length) {
        return std::nullopt;
    }
    const uint64_t first_row = offset / width;
    const uint64_t end_row = (offset + length + width - 1) / width;

    MetaliumFlatRangePlan plan;
    plan.row_flatten = first_row / slab_rows != (end_row - 1) / slab_rows;
    const uint64_t slab = plan.row_flatten ? 0 : first_row / slab_rows;
    const uint64_t frame_rows = plan.row_flatten ? rows : slab_rows;
    const uint64_t slab_inner = plan.row_flatten ? 1 : shape[1];
    const uint64_t frame_first = first_row - slab * slab_rows;
    const uint64_t band_first = frame_first - frame_first % tile_rows;
    const uint64_t frame_end = end_row - slab * slab_rows;
    const uint64_t band_end = std::min(frame_end + (tile_rows - frame_end % tile_rows) % tile_rows, frame_rows);
    plan.band_begin = {(uint32_t) (slab / slab_inner), (uint32_t) (slab % slab_inner), (uint32_t) band_first, 0};
    plan.band_end = {(uint32_t) (slab / slab_inner + 1), (uint32_t) (slab % slab_inner + 1), (uint32_t) band_end, (uint32_t) width};
    plan.row_begin = (uint32_t) (frame_first - band_first);
    plan.row_count = (uint32_t) (end_row - first_row);
    plan.column_start = (uint32_t) (offset % width);
    return plan;
}

// Mirrors the VIEW branch of realize_ggml_view_impl: same cases, same order, no device.
static MetaliumViewRealization metalium_plan_view_node(const ggml_tensor * view) {
    const ggml_tensor * storage = view->view_src;
    bool identity = view->view_offs == 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        identity = identity && view->ne[i] == storage->ne[i] && view->nb[i] == storage->nb[i];
    }
    if (identity || metalium_plan_row_block_view(storage, view).has_value()) {
        return MetaliumViewRealization::realizable;
    }
    const bool contiguous = ggml_is_contiguous(view);
    if (contiguous && ((view->view_offs == 0 && ggml_nelements(storage) == ggml_nelements(view)) ||
            (ggml_n_dims(storage) == 1 && ggml_n_dims(view) > 1) || ggml_n_dims(view) == 1)) {
        return MetaliumViewRealization::realizable;
    }
    if (metalium_plan_slice_view(storage, view).has_value()) {
        return MetaliumViewRealization::realizable;
    }
    const bool packed = metalium_plan_packed_view(storage, view).has_value() || metalium_plan_permuted_view(storage, view).has_value();
    if (!contiguous) {
        return packed ? MetaliumViewRealization::packed_frame : MetaliumViewRealization::packed_layout;
    }
    // Whole rows of the row-flattened storage.
    const uint64_t type_size = ggml_type_size(storage->type);
    const uint64_t width = (uint64_t) storage->ne[0];
    const uint64_t rows = (uint64_t) storage->ne[1] * (uint64_t) storage->ne[2] * (uint64_t) storage->ne[3];
    if (type_size == 0 || width == 0 || view->view_offs % type_size != 0) {
        return MetaliumViewRealization::row_crossing;
    }
    const uint64_t offset = metalium_view_offset_elements(storage, view->view_offs);
    const uint64_t length = (uint64_t) ggml_nelements(view);
    if (offset % width == 0 && length % width == 0 && offset / width + length / width <= rows) {
        return MetaliumViewRealization::realizable;
    }
    return packed ? MetaliumViewRealization::packed_frame : MetaliumViewRealization::row_crossing;
}

MetaliumViewRealization metalium_plan_view_realization(const ggml_tensor * tensor) {
    MetaliumViewRealization lineage = MetaliumViewRealization::realizable;
    for (const ggml_tensor * node = tensor; node != nullptr;) {
        switch (node->op) {
            case GGML_OP_VIEW: {
                if (node->view_src == nullptr) {
                    return lineage;
                }
                const MetaliumViewRealization realization = metalium_plan_view_node(node);
                if (realization == MetaliumViewRealization::packed_frame) {
                    lineage = realization;
                } else if (realization != MetaliumViewRealization::realizable) {
                    return realization;
                }
                node = node->view_src;
                break;
            }
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_RESHAPE:
                node = node->src[0];
                break;
            default:
                return lineage;
        }
    }
    return lineage;
}

const char * metalium_view_realization_name(MetaliumViewRealization realization) {
    switch (realization) {
        case MetaliumViewRealization::realizable:
            return "realizable";
        case MetaliumViewRealization::packed_frame:
            return "packed view layout realized through a reshaped storage frame";
        case MetaliumViewRealization::packed_layout:
            return "packed or permuted view layout, not a per-dimension slice of its storage";
        case MetaliumViewRealization::row_crossing:
            return "contiguous view range not aligned to the storage rows";
    }
    return "unknown";
}

uint64_t metalium_view_offset_elements(const ggml_tensor * storage, size_t offset) {
    GGML_ASSERT(offset % ggml_type_size(storage->type) == 0 && "metalium: view offset does not start on a block");
    return offset / ggml_type_size(storage->type) * (uint64_t) ggml_blck_size(storage->type);
}
