// SPDX-License-Identifier: MIT

#include "kv-cache.hpp"

#include "compiler.hpp"
#include "decode_mask.hpp"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-metalium-internal.hpp"
#include "metalium-log.hpp"
#include "kv-cache-plan.hpp"
#include "kv_quant.hpp"
#include "kvq_attend.hpp"
#include "tile_rows_scatter.hpp"
#include "kv_pair_write.hpp"
#include "placement-plan.hpp"

#include "fmt/base.h"
#include "fmt/format.h"
#include "tt-metalium/bfloat16.hpp"
#include "tt-metalium/distributed.hpp"
#include "tt-metalium/host_buffer.hpp"
#include "tt-metalium/work_split.hpp"
#include "ttnn/distributed/tensor_topology.hpp"
#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/concat/concat.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/data_movement/permute/permute.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"
#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/operations/data_movement/untilize/untilize.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/experimental/indexed_page_cache/indexed_page_cache.hpp"
#include "ttnn/operations/experimental/paged_cache/paged_cache.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

// One user: BLOCK sharded on a 1x1 grid (ttnn::reshape would re-derive a HEIGHT spec). Several users: HEIGHT sharded,
// one tile row per user over the first `users` cores in row-major order, the order the kernel numbers users in.
tt::tt_metal::MemoryConfig metalium_kv_update_input_memory_config(
        const ggml_metalium_kv_writer_geometry & geometry,
        uint32_t head_dim,
        uint32_t grid_x,
        uint32_t grid_y) {
    const bool one_user = geometry.users == 1;
    return ttnn::operations::data_movement::create_sharded_memory_config(
        ttnn::Shape({1, geometry.users, geometry.heads_per_user, head_dim}),
        one_user
            ? tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {0, 0}))
            : tt::tt_metal::num_cores_to_corerangeset(geometry.users, tt::tt_metal::CoreCoord{grid_x, grid_y}, true),
        one_user
            ? ttnn::operations::data_movement::ShardStrategy::BLOCK
            : ttnn::operations::data_movement::ShardStrategy::HEIGHT,
        tt::tt_metal::ShardOrientation::ROW_MAJOR,
        std::array<uint32_t, 2>{32, geometry.head_dim_padded},
        tt::tt_metal::Layout::TILE);
}

// paged_update_cache input rule: TILE, one user per core, not WIDTH_SHARDED, shard as wide as the padded row.
bool metalium_kv_update_input_placed(const tt::tt_metal::TensorSpec & spec, uint32_t users) {
    const tt::tt_metal::MemoryConfig & config = spec.memory_config();
    return spec.layout() == tt::tt_metal::Layout::TILE && config.is_sharded() &&
        config.memory_layout() != tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED &&
        config.buffer_type() == tt::tt_metal::BufferType::L1 && config.shard_spec().has_value() &&
        config.shard_spec()->grid.num_cores() == users &&
        config.shard_spec()->shape[1] == spec.padded_shape()[-1];
}

namespace {

// ggml_backend_metalium_test_kv_update_relay: every write relays its source through row-major.
std::atomic<bool> g_kv_update_relay_forced{false};

// A quantized root's records: its cache rows (stream x capacity + position) of head_dim x heads channels.
uint32_t quant_rows(const MetaliumKvCacheState & state) {
    return state.image.stream_count * state.image.capacity;
}

uint32_t quant_width(const MetaliumKvCacheState & state) {
    return state.image.head_dim * state.image.head_count;
}

// The scratch tensors of every quantized root of one shape on one device, made once while any such root lives.
std::mutex g_quant_scratch_mutex;
std::map<std::tuple<const void *, uint32_t, uint32_t, uint32_t, uint32_t>, std::weak_ptr<MetaliumKvQuantScratch>> g_quant_scratch;

std::shared_ptr<MetaliumKvQuantScratch> quant_scratch(tt::tt_metal::distributed::MeshDevice * mesh, const ggml_metalium_kv_root_geometry & g) {
    std::lock_guard<std::mutex> lock(g_quant_scratch_mutex);
    std::weak_ptr<MetaliumKvQuantScratch> & held = g_quant_scratch[{mesh, g.stream_count, g.head_count, g.capacity, g.head_dim}];
    std::shared_ptr<MetaliumKvQuantScratch> scratch = held.lock();
    if (scratch == nullptr) {
        scratch = std::make_shared<MetaliumKvQuantScratch>();
        for (std::shared_ptr<ttnn::Tensor> & slot : scratch->slots) {
            slot = std::make_shared<ttnn::Tensor>(ttnn::zeros(ttnn::Shape({g.stream_count, g.head_count, g.capacity, g.head_dim}),
                tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, std::ref(*mesh), ttnn::DRAM_MEMORY_CONFIG));
        }
        held = scratch;
    }
    return scratch;
}

// The root bytes a byte range of a quantized root's alias covers: the alias is the root's bytes from its view offset.
size_t quant_root_offset(const ggml_tensor * tensor, size_t offset, size_t size) {
    const ggml_tensor * root = ggml_metalium_storage_leaf(tensor);
    GGML_ASSERT(root != nullptr && tensor->type == root->type && ggml_is_contiguous(tensor) &&
        "metalium: a Q8_0 / Q4_0 KV cache is read and written through contiguous aliases of its own type");
    const size_t at = (tensor == root ? 0 : tensor->view_offs) + offset;
    GGML_ASSERT(at + size <= ggml_nbytes(root));
    return at;
}

// The rows of a quantized root a byte range touches are all set from now on.
void quant_mark_rows(MetaliumKvCacheState & state, size_t at, size_t size) {
    const size_t row = ggml_row_size(state.type, quant_width(state));
    const size_t first = at / row, end = (at + size + row - 1) / row;
    std::fill(state.valid_rows.begin() + first, state.valid_rows.begin() + end, true);
}

const ggml_tensor * lazy_parent(const ggml_tensor * tensor) {
    if (!metalium_is_lazy_alias(tensor)) {
        return nullptr;
    }
    return tensor->view_src != nullptr ? tensor->view_src : tensor->src[0];
}

bool supported_float_type(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

// Whether one decode of an ids tensor serves both updates (same positions and writer users).
bool same_position_schema(const ggml_metalium_kv_update & lhs, const ggml_metalium_kv_update & rhs) {
    const ggml_metalium_kv_root_geometry & a = lhs.root;
    const ggml_metalium_kv_root_geometry & b = rhs.root;
    return a.layout == b.layout && a.capacity == b.capacity && a.stream_count == b.stream_count && lhs.tokens == rhs.tokens &&
        (a.layout == ggml_metalium_kv_layout::token_major || a.head_dim * a.head_count == b.head_dim * b.head_count) &&
        ggml_metalium_kv_writer_geometry_for(a.head_dim, a.head_count, a.stream_count).users ==
            ggml_metalium_kv_writer_geometry_for(b.head_dim, b.head_count, b.stream_count).users;
}

// A VIEW or RESHAPE whose bytes are its source's bytes whole and in order.
bool whole_alias(const ggml_tensor * tensor) {
    return tensor != nullptr && (tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE) &&
        tensor->src[0] != nullptr && tensor->view_offs == tensor->src[0]->view_offs &&
        ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0]) &&
        ggml_nelements(tensor) == ggml_nelements(tensor->src[0]);
}

// The computed tensor under the source's whole-alias chain (the source itself when it computes).
const ggml_tensor * update_source_storage(const ggml_tensor * source) {
    const ggml_tensor * storage = source;
    while (whole_alias(storage)) {
        storage = storage->src[0];
    }
    return storage;
}

// The update path, named on the METALIUM_KV trace line: placed (head tensor already written into the writer's shard),
// head_tensor (tiled in DRAM), head_row (the [width] row relaid into the shard by one program), computed_row (same for
// a source with no head tensor), head_major (one-stream [1, heads, T, head_dim]), row_major (realize, untilize,
// reshape, tilize again).
struct canonical_update_result {
    ttnn::Tensor tensor;
    const char * source;
    bool head_major = false;
};

// The device copy of the update, [streams, T / streams, heads, head_dim]. Head tensors pass as tiles, an update
// already in the writer's shard passes through, a flat [width] row is relaid into the shard by one program; anything
// else goes through row-major and logs its reason once.
canonical_update_result canonical_update(
        const ggml_tensor * node,
        const ggml_metalium_kv_update & update,
        uint32_t stream_count,
        const ggml_metalium_kv_writer_geometry & geometry,
        uint32_t grid_x,
        uint32_t grid_y,
        bool head_major_ok) {
    const ggml_tensor * source = node->src[0];
    const ggml_metalium_kv_root_geometry & root = update.root;
    const bool forced = g_kv_update_relay_forced.load();
    const char * relay_reason = forced
        ? "forced by ggml_backend_metalium_test_kv_update_relay"
        : metalium_kv_update_tiled_refusal(node, update, static_cast<const ggml_tensor_extra_metalium *>(node->extra)->kv_fused != nullptr);
    const ggml_tensor * heads = relay_reason == nullptr ? metalium_kv_update_heads(node, update) : nullptr;
    const ttnn::Shape head_shape({1, update.tokens, root.head_count, root.head_dim});
    const ttnn::Shape canonical_shape({stream_count, update.tokens / stream_count, root.head_count, root.head_dim});
    if (head_major_ok && heads != nullptr && stream_count == 1) {
        std::optional<ttnn::Tensor> major = ggml_metalium_kv_heads_head_major(heads);
        if (major.has_value() && major->layout() == tt::tt_metal::Layout::TILE &&
                major->logical_shape() == ttnn::Shape({1, root.head_count, update.tokens, root.head_dim})) {
            return {!major->is_sharded() && major->memory_config().is_dram()
                        ? std::move(*major)
                        : ttnn::to_memory_config(*major, ttnn::DRAM_MEMORY_CONFIG),
                    "head_major", true};
        }
    }
    const auto shard_reshape_of_row = [&](const ggml_tensor * row) -> std::optional<ttnn::Tensor> {
        if (geometry.users != 1 || update.tokens != 1 || stream_count != 1 || row == nullptr || !ggml_is_contiguous(row) ||
                ggml_nelements(row) != static_cast<int64_t>(root.head_count) * root.head_dim) {
            return std::nullopt;
        }
        auto flat_row = realize_ggml_view(row);
        GGML_ASSERT(flat_row != nullptr && flat_row->storage_type() == ttnn::StorageType::DEVICE);
        if (flat_row->layout() == tt::tt_metal::Layout::TILE && !flat_row->is_sharded() &&
                flat_row->memory_config().is_dram()) {
            return ttnn::reshape(*flat_row, head_shape,
                metalium_kv_update_input_memory_config(geometry, root.head_dim, grid_x, grid_y));
        }
        return std::nullopt;
    };
    if (heads != nullptr) {
        if (auto placed = shard_reshape_of_row(heads->op == GGML_OP_RESHAPE ? heads->src[0] : nullptr)) {
            return {std::move(*placed), "head_row"};
        }
        auto tiled = realize_ggml_view(heads);
        GGML_ASSERT(tiled != nullptr && tiled->storage_type() == ttnn::StorageType::DEVICE);
        if (tiled->layout() == tt::tt_metal::Layout::TILE && tiled->logical_shape() == head_shape) {
            if (geometry.users == 1 && update.tokens == 1 &&
                    metalium_kv_update_input_placed(tiled->tensor_spec(), 1)) {
                return {*tiled, "placed"};
            }
            return {ttnn::reshape(!tiled->is_sharded() && tiled->memory_config().is_dram()
                        ? *tiled
                        : ttnn::to_memory_config(*tiled, ttnn::DRAM_MEMORY_CONFIG), canonical_shape),
                    "head_tensor"};
        }
        relay_reason = "the head tensor is realized in another layout or shape than [1, T, heads, head_dim] TILE";
    }
    // No head tensor under the source (padded or copied V row): its bytes are still one [width] row per token.
    if (auto placed = shard_reshape_of_row(forced ? nullptr : update_source_storage(source))) {
        return {std::move(*placed), "computed_row"};
    }
    metalium_log_once(fmt::format(
        "kv cache update: relaid through row-major ({}): {} head_dim {} heads {} users {}",
        relay_reason, ggml_op_desc(source), root.head_dim, root.head_count, geometry.users));
    auto flat = realize_ggml_view(source);
    GGML_ASSERT(flat != nullptr && flat->storage_type() == ttnn::StorageType::DEVICE);
    auto interleaved = !flat->is_sharded() && flat->memory_config().is_dram()
        ? *flat
        : ttnn::to_memory_config(*flat, ttnn::DRAM_MEMORY_CONFIG);
    auto row_major = interleaved.layout() == tt::tt_metal::Layout::ROW_MAJOR
        ? std::move(interleaved)
        : ttnn::untilize(interleaved, ttnn::DRAM_MEMORY_CONFIG);
    GGML_ASSERT(row_major.layout() == tt::tt_metal::Layout::ROW_MAJOR);
    GGML_ASSERT(!row_major.is_sharded() && row_major.memory_config().is_dram());
    GGML_ASSERT(row_major.logical_shape() == row_major.padded_shape());
    // ttnn::reshape, not Tensor::reshape: the row width changes, so pages must be rewritten.
    return {ttnn::reshape(row_major, canonical_shape, ttnn::DRAM_MEMORY_CONFIG), "row_major"};
}

ttnn::Tensor token_update(
        const ttnn::Tensor & canonical,
        uint32_t token,
        const ggml_metalium_kv_writer_geometry & geometry,
        uint32_t head_dim,
        uint32_t grid_x,
        uint32_t grid_y) {
    const auto shape = canonical.logical_shape().to_array_4D();
    GGML_ASSERT(shape[0] == 1 && token < shape[1] && shape[3] == head_dim);
    if (shape[1] == 1 && metalium_kv_update_input_placed(canonical.tensor_spec(), 1)) {
        return canonical;
    }
    auto one = shape[1] == 1
        ? canonical
        : ttnn::slice(
            canonical,
            ttsl::SmallVector<uint32_t>{0, token, 0, 0},
            ttsl::SmallVector<uint32_t>{1, token + 1, shape[2], shape[3]},
            ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    if (one.layout() != tt::tt_metal::Layout::TILE) {
        one = ttnn::tilize_with_zero_padding(one);
    }
    return ttnn::to_memory_config(one, metalium_kv_update_input_memory_config(geometry, head_dim, grid_x, grid_y));
}

// One step of a several-user write as the [1, users, heads_per_user, head_dim] TILE shard set the kernel reads, one
// tile row per user. An unselected user carries group 0's piece with index entry -1, so the kernel writes nothing for
// it; this keeps the form a trace captures (one token, one stream) valid when a replay selects another stream.
// No tensor is created inside the graph: ttnn::zeros is a host write, which trace capture refuses.
ttnn::Tensor step_update(
        const ttnn::Tensor & canonical,
        const ggml_metalium_kv_writer_plan & plan,
        uint32_t step,
        const ggml_metalium_kv_writer_geometry & geometry,
        uint32_t head_dim,
        uint32_t grid_x,
        uint32_t grid_y) {
    const auto shape = canonical.logical_shape().to_array_4D();
    GGML_ASSERT(shape[1] == plan.steps && step < plan.steps && shape[3] == head_dim);
    auto piece = [&](uint32_t group, uint32_t head_group) {
        const uint32_t head = head_group * geometry.heads_per_user;
        return ttnn::slice(
            canonical,
            ttsl::SmallVector<uint32_t>{group, step, head, 0},
            ttsl::SmallVector<uint32_t>{group + 1, step + 1, head + geometry.heads_per_user, head_dim},
            ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    };
    std::vector<ttnn::Tensor> first;
    first.reserve(plan.head_groups);
    for (uint32_t head_group = 0; head_group < plan.head_groups; ++head_group) {
        first.push_back(piece(0, head_group));
    }
    std::vector<ttnn::Tensor> pieces;
    pieces.reserve(plan.users);
    for (uint32_t user = 0; user < plan.users; ++user) {
        const int32_t group = plan.group_of_stream[user / plan.head_groups];
        const uint32_t head_group = user % plan.head_groups;
        pieces.push_back(group <= 0 ? first[head_group] : piece(static_cast<uint32_t>(group), head_group));
    }
    ttnn::Tensor rows = pieces.size() == 1 ? pieces.front() : ttnn::concat(pieces, 1);
    if (rows.layout() != tt::tt_metal::Layout::TILE) {
        rows = ttnn::tilize_with_zero_padding(rows);
    }
    return ttnn::to_memory_config(rows, metalium_kv_update_input_memory_config(geometry, head_dim, grid_x, grid_y));
}

// The update typed as the cache stores it (typecast when the source is another dtype). Shared by the per-token and
// fused writers; `input` gives the positions only, since one ids tensor can serve writers with different roots.
canonical_update_result cache_typed_update(
        const ggml_tensor * node,
        const ggml_metalium_kv_update & update,
        const MetaliumKvPositionInput & input,
        const ggml_metalium_kv_writer_geometry & geometry,
        uint32_t grid_x,
        uint32_t grid_y,
        const MetaliumKvCacheState & state,
        bool head_major_ok) {
    canonical_update_result result = canonical_update(node, update, input.stream_count, geometry, grid_x, grid_y, head_major_ok);
    ttnn::Tensor & canonical = result.tensor;
    if (canonical.dtype() != state.cache->dtype()) {
        // The cache is BFLOAT16 tiles (make_cache). paged_update_cache would accept a FLOAT32 update itself; the typecast
        // rounds to nearest even like ggml_fp32_to_bf16. Logged once per source lineage and shape to find which node stored
        // FLOAT32.
        const auto realized = [](const ggml_tensor * tensor) {
            const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(tensor->extra);
            return fmt::format("{}{}",
                meta != nullptr && meta->tensor != nullptr ? fmt::format("{}", meta->tensor->dtype()) : std::string("-"),
                meta != nullptr && meta->swiglu_f32 ? " marked" : "");
        };
        std::string lineage;
        const ggml_tensor * producer = node->src[0];
        for (int depth = 0; producer != nullptr && depth < 6; ++depth) {
            const bool affine = producer->src[1] != nullptr && (producer->op == GGML_OP_ADD ||
                producer->op == GGML_OP_SUB || producer->op == GGML_OP_MUL || producer->op == GGML_OP_DIV);
            lineage += fmt::format("{}{} '{}' [{}, {}, {}, {}] {}{}", depth == 0 ? "" : " <- ",
                ggml_op_desc(producer), producer->name, producer->ne[0], producer->ne[1], producer->ne[2],
                producer->ne[3], realized(producer),
                affine ? fmt::format(" (x {} '{}' {})", ggml_op_desc(producer->src[1]), producer->src[1]->name,
                                     realized(producer->src[1]))
                       : std::string());
            producer = producer->op == GGML_OP_NONE ? producer->view_src : producer->src[0];
        }
        metalium_log_once(fmt::format("kv cache update: source {} arrives as {} and is converted to the cache's {}",
            lineage, canonical.dtype(), state.cache->dtype()));
        canonical = ttnn::typecast(canonical, state.cache->dtype());
    }
    return result;
}

// Whether `topology` places a tensor as `label` does: the same label, or both replicated on every mesh axis over the
// same devices. Labels differ by how the tensor was made (an op copies its first operand's label; create_device_tensor
// uses the mesh shape). indexed_fused_update_cache requires equal labels.
bool same_placement(const tt::tt_metal::TensorTopology & topology, const tt::tt_metal::TensorTopology & label) {
    const auto replicated = [](const tt::tt_metal::TensorTopology & t) {
        return std::all_of(t.placements().begin(), t.placements().end(), [](const auto & placement) {
            return std::holds_alternative<tt::tt_metal::distributed::MeshMapperConfig::Replicate>(placement);
        });
    };
    return topology == label || (replicated(topology) && replicated(label) && topology.mesh_coords() == label.mesh_coords());
}

// The per-token writer: one paged_update_cache call per plan step. With `host_positions` (one user) the position is the
// host vector's, otherwise each step's index page is read from the device table.
void write_steps(
        MetaliumKvCacheState & state,
        const ttnn::Tensor & canonical,
        const MetaliumKvPositionInput & input,
        bool host_positions,
        const tt::tt_metal::CoreCoord & grid,
        const char * source) {
    const ggml_metalium_kv_writer_plan & plan = input.writer;
    const ggml_metalium_kv_root_geometry & root = state.geometry;
    const ggml_metalium_kv_writer_geometry geometry =
        ggml_metalium_kv_writer_geometry_for(root.head_dim, root.head_count, root.stream_count);
    GGML_ASSERT(!host_positions || geometry.users == 1);
    const uint32_t address = state.cache->buffer()->address();
    // The kernel addresses the cache per user: [streams, heads, tokens, head_dim] viewed as
    // [users, heads_per_user, tokens, head_dim] (same tiles, same address).
    const std::array<uint32_t, 4> padded = state.cache->padded_shape().to_array_4D();
    const ttnn::Tensor cache = geometry.head_groups == 1
        ? *state.cache
        : state.cache->reshape(
            ttnn::Shape({geometry.users, geometry.heads_per_user, root.capacity, root.head_dim}),
            ttnn::Shape({geometry.users, geometry.heads_per_user, padded[2], padded[3]}));
    for (uint32_t step = 0; step < plan.steps; ++step) {
        auto one = geometry.users == 1
            ? token_update(canonical, step, geometry, root.head_dim, grid.x, grid.y)
            : step_update(canonical, plan, step, geometry, root.head_dim, grid.x, grid.y);
        const std::vector<uint32_t> host_position = host_positions
            ? std::vector<uint32_t>{static_cast<uint32_t>(input.positions[step])}
            : std::vector<uint32_t>{};
        // The step's index page: row `step` of the [steps, users] table as a [users] row.
        const std::optional<const ttnn::Tensor> device_index = host_positions
            ? std::nullopt
            : std::optional<const ttnn::Tensor>((plan.steps == 1
                ? *input.tensor
                : ttnn::slice(
                    *input.tensor,
                    ttsl::SmallVector<uint32_t>{step, 0},
                    ttsl::SmallVector<uint32_t>{step + 1, plan.users},
                    ttsl::SmallVector<uint32_t>{1, 1})).reshape(ttnn::Shape({plan.users})));
        auto result = ttnn::experimental::paged_update_cache(
            cache,
            one,
            host_position,
            device_index,
            false,
            std::nullopt,
            0,
            std::nullopt,
            std::nullopt);
        GGML_ASSERT(result.buffer()->address() == address);
    }
    if (metalium_kv_trace_enabled()) {
        metalium_log(GGML_LOG_LEVEL_INFO,
            "METALIUM_KV update layout={} tokens={} streams={} users={} position_source={} address={} host_kv_bytes=0 op=paged_update_cache source={}",
            static_cast<uint32_t>(root.layout),
            input.update.tokens,
            input.stream_count,
            geometry.users,
            host_positions ? "checked_host_vector" : "device_int32",
            address,
            source);
    }
}

template <typename Source>
std::vector<bfloat16> convert_to_bfloat16(const Source * source, size_t count) {
    std::vector<bfloat16> result;
    result.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if constexpr (std::is_same_v<Source, float>) {
            result.emplace_back(source[i]);
        } else if constexpr (std::is_same_v<Source, ggml_fp16_t>) {
            result.emplace_back(ggml_fp16_to_fp32(source[i]));
        } else {
            result.emplace_back(ggml_bf16_to_fp32(source[i]));
        }
    }
    return result;
}

std::vector<bfloat16> host_cache_values(ggml_type type, const void * data, size_t count) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_to_bfloat16(static_cast<const float *>(data), count);
        case GGML_TYPE_F16:
            return convert_to_bfloat16(static_cast<const ggml_fp16_t *>(data), count);
        case GGML_TYPE_BF16:
            return convert_to_bfloat16(static_cast<const ggml_bf16_t *>(data), count);
        default:
            GGML_ABORT("metalium: a KV root of type %s", ggml_type_name(type));
    }
}

// Cache values as `count` elements of a root's type. Zero is stored as +0: readback drops the sign of a zero, so a -0
// would not survive a restore.
void store_cache_values(ggml_type type, const bfloat16 * values, size_t count, void * data) {
    for (size_t i = 0; i < count; ++i) {
        const float value = static_cast<float>(values[i]);
        switch (type) {
            case GGML_TYPE_F32:  static_cast<float *>(data)[i] = value == 0.0f ? 0.0f : value; break;
            case GGML_TYPE_F16: {
                const ggml_fp16_t half = ggml_fp32_to_fp16(value);
                static_cast<ggml_fp16_t *>(data)[i] = (half & 0x7fff) == 0 ? ggml_fp16_t(0) : half;
                break;
            }
            case GGML_TYPE_BF16: {
                const ggml_bf16_t half = ggml_fp32_to_bf16(value);
                static_cast<ggml_bf16_t *>(data)[i] = (half.bits & 0x7fff) == 0 ? ggml_bf16_t{0} : half;
                break;
            }
            default: GGML_ABORT("metalium: a KV root of type %s", ggml_type_name(type));
        }
    }
}

// The device cache reaches the host untilized in its own order and is put in token-major order there: a device
// transpose would pad the head axis to a tile. `image` is `outer` blocks of [heads][tokens][head_dim]; rows
// [t0, t0 + n) of each block are appended to `out` as [token][head][head_dim].
void append_token_major(std::vector<bfloat16> & out, const std::vector<bfloat16> & image, size_t outer,
        uint32_t heads, uint32_t tokens, uint32_t head_dim, uint32_t t0, uint32_t n) {
    GGML_ASSERT(image.size() == outer * heads * static_cast<size_t>(tokens) * head_dim && t0 + n <= tokens);
    for (size_t o = 0; o < outer; ++o) {
        const bfloat16 * block = image.data() + o * heads * static_cast<size_t>(tokens) * head_dim;
        for (uint32_t t = t0; t < t0 + n; ++t) {
            for (uint32_t h = 0; h < heads; ++h) {
                const bfloat16 * row = block + (static_cast<size_t>(h) * tokens + t) * head_dim;
                out.insert(out.end(), row, row + head_dim);
            }
        }
    }
}

// Rows [first, first + count) of the device cache (row = stream x capacity + token) as a token-major host image,
// [token][head][dim]. Only those rows leave the device, one stream at a time (token axis sliced tile-aligned, host
// trims). On a mesh each chip gives its heads' rows, joined by head (ggml_metalium_tp_unshard_2d).
std::vector<bfloat16> cache_row_values(const MetaliumKvCacheState & state, uint32_t first, uint32_t count) {
    const ggml_metalium_kv_root_geometry & desc = state.geometry;
    const size_t width = static_cast<size_t>(state.image.head_dim) * state.image.head_count;
    const ttnn::MeshShape & shape = state.cache->device()->shape();
    const ggml_metalium_mesh_shape mesh = {shape[0], shape[1]};
    const std::vector<std::array<uint32_t, 2>> reads = ggml_metalium_tp_host_reads(state.placement, mesh);
    GGML_ASSERT(!reads.empty() && width == static_cast<size_t>(desc.head_dim) * desc.head_count * reads.size());
    std::vector<std::vector<bfloat16>> held(reads.size());
    for (std::vector<bfloat16> & chip : held) {
        chip.reserve(static_cast<size_t>(count) * width / reads.size());
    }
    for (uint32_t row = first; row < first + count;) {
        const uint32_t stream = row / desc.capacity;
        const uint32_t token = row % desc.capacity;
        const uint32_t n = std::min(first + count - row, desc.capacity - token);
        const uint32_t begin = token / 32u * 32u;
        const uint32_t end = std::min((token + n + 31u) / 32u * 32u, desc.capacity);
        const ttnn::Tensor rows = ttnn::untilize(ttnn::slice(
            *state.cache,
            ttsl::SmallVector<uint32_t>{stream, 0, begin, 0},
            ttsl::SmallVector<uint32_t>{stream + 1, desc.head_count, end, desc.head_dim},
            ttsl::SmallVector<uint32_t>{1, 1, 1, 1}));
        for (size_t i = 0; i < reads.size(); ++i) {
            append_token_major(held[i], metalium_device_shard(rows, reads[i]).to_vector<bfloat16>(), 1, desc.head_count,
                end - begin, desc.head_dim, token - begin, n);
        }
        row += n;
    }
    if (reads.size() == 1) {
        return std::move(held.front());
    }
    std::vector<const bfloat16 *> shards;
    for (const std::vector<bfloat16> & chip : held) {
        shards.push_back(chip.data());
    }
    return ggml_metalium_tp_unshard_2d(shards, static_cast<int64_t>(width), count,
        ggml_metalium_tp_kv_image_split(state.placement, static_cast<int64_t>(width)), mesh);
}

// Token-major host image of the whole cache, read a stream at a time.
std::vector<bfloat16> cache_host_values(const MetaliumKvCacheState & state) {
    return cache_row_values(state, 0, state.geometry.stream_count * state.geometry.capacity);
}

// The canonical [streams, heads, capacity, head_dim] BF16 TILE form of the root's token-major host image, each chip
// its heads (state.geometry): uploaded in pieces (metalium_upload_tilized), then one transpose(1, 2).
ttnn::Tensor canonical_cache(tt::tt_metal::distributed::MeshDevice * device, const MetaliumKvCacheState & state,
        std::vector<bfloat16> values) {
    const ggml_metalium_kv_root_geometry & desc = state.geometry;
    const int64_t width = static_cast<int64_t>(state.image.head_dim) * state.image.head_count;
    const int64_t rows = static_cast<int64_t>(desc.stream_count) * desc.capacity;
    GGML_ASSERT(values.size() == static_cast<size_t>(rows * width));
    const auto host_of = [&](std::vector<bfloat16> chip) {
        return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(chip)),
            ttnn::Shape({desc.stream_count, desc.capacity, desc.head_count, desc.head_dim}), tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::Layout::ROW_MAJOR);
    };
    std::vector<ttnn::Tensor> hosts;
    if (state.placement == ggml_metalium_split_state{}) {
        hosts.push_back(host_of(std::move(values)));
    } else {
        const ttnn::MeshShape & shape = device->shape();
        const ggml_metalium_tp_upload split = ggml_metalium_tp_kv_image_split(state.placement, width);
        for (const auto & coord : tt::tt_metal::distributed::MeshCoordinateRange(shape)) {
            hosts.push_back(host_of(ggml_metalium_tp_shard_2d(values.data(), width, rows, split, {shape[0], shape[1]},
                {coord[0], coord[1]})));
        }
    }
    return ttnn::transpose(metalium_upload_tilized(device, hosts, tt::tt_metal::DataType::BFLOAT16, 2), 1, 2);
}

// A root's device cache, DRAM interleaved: zeros, or the root's token-major image. The one place a cache is made.
std::shared_ptr<ttnn::Tensor> make_cache(tt::tt_metal::distributed::MeshDevice * device, const MetaliumKvCacheState & state,
        std::vector<bfloat16> image) {
    const ggml_metalium_kv_root_geometry & desc = state.geometry;
    if (!image.empty()) {
        return std::make_shared<ttnn::Tensor>(canonical_cache(device, state, std::move(image)));
    }
    return std::make_shared<ttnn::Tensor>(ttnn::zeros(
        ttnn::Shape({desc.stream_count, desc.head_count, desc.capacity, desc.head_dim}),
        tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, std::ref(*device), ttnn::DRAM_MEMORY_CONFIG));
}

// `shape` tiled on `device` from the leaf's ggml image (empty: zeros): FLOAT32 for an F32 leaf, BFLOAT16 for F16 or BF16.
ttnn::Tensor tiled_image(tt::tt_metal::distributed::MeshDevice * device, const ggml_tensor * leaf, const ttnn::Shape & shape,
        const std::vector<std::byte> & image) {
    const size_t count = static_cast<size_t>(ggml_nelements(leaf));
    GGML_ASSERT(image.empty() || image.size() == ggml_nbytes(leaf));
    ttnn::Tensor host;
    if (leaf->type == GGML_TYPE_F32) {
        std::vector<float> values(count, 0.0f);
        if (!image.empty()) {
            std::memcpy(values.data(), image.data(), image.size());
        }
        host = ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(values)), shape, tt::tt_metal::DataType::FLOAT32,
            tt::tt_metal::Layout::ROW_MAJOR);
    } else {
        host = ttnn::Tensor(tt::tt_metal::HostBuffer(image.empty() ? std::vector<bfloat16>(count, bfloat16(0.0f))
            : host_cache_values(leaf->type, image.data(), count)), shape, tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::ROW_MAJOR);
    }
    return ttnn::tilize_with_zero_padding(host.to_device(device));
}

// A recurrent store's row fold, [1, rows, row_width / 32, 32] TILE: zeros, or the leaf's image. Under `split` each
// chip's row is its slice of every piece of the row (ggml_metalium_tp_shard_2d).
std::shared_ptr<ttnn::Tensor> make_fold(tt::tt_metal::distributed::MeshDevice * device, const ggml_tensor * leaf,
        const std::vector<std::byte> & image, const ggml_metalium_tp_upload & split) {
    GGML_ASSERT(ggml_metalium_rs_store_refusal(leaf->type, static_cast<uint32_t>(leaf->ne[0]), static_cast<uint32_t>(leaf->ne[1])) == nullptr);
    if (split.state == ggml_metalium_split_state{}) {
        return std::make_shared<ttnn::Tensor>(tiled_image(device, leaf,
            ttnn::Shape({1, static_cast<uint32_t>(leaf->ne[1]), static_cast<uint32_t>(leaf->ne[0] / 32), 32}), image));
    }
    const ttnn::MeshShape & shape = device->shape();
    const ggml_metalium_mesh_shape mesh = {shape[0], shape[1]};
    const auto local = ggml_metalium_tp_local_ne(leaf, split.state, mesh);
    GGML_ASSERT(local[0] % 32 == 0 && local[1] == leaf->ne[1]);
    const size_t count = static_cast<size_t>(ggml_nelements(leaf));
    GGML_ASSERT(image.empty() || image.size() == ggml_nbytes(leaf));
    const ttnn::Shape chip({1, static_cast<uint32_t>(leaf->ne[1]), static_cast<uint32_t>(local[0] / 32), 32});
    std::vector<ttnn::Tensor> hosts;
    const auto shard = [&](const auto & values, tt::tt_metal::DataType dtype) {
        for (const auto & coord : tt::tt_metal::distributed::MeshCoordinateRange(shape)) {
            hosts.emplace_back(tt::tt_metal::HostBuffer(ggml_metalium_tp_shard_2d(values.data(), leaf->ne[0], leaf->ne[1], split,
                mesh, {coord[0], coord[1]})), chip, dtype, tt::tt_metal::Layout::ROW_MAJOR);
        }
        return metalium_upload_tilized(device, hosts, dtype, 2);
    };
    if (leaf->type == GGML_TYPE_F32) {
        std::vector<float> values(count, 0.0f);
        if (!image.empty()) {
            std::memcpy(values.data(), image.data(), image.size());
        }
        return std::make_shared<ttnn::Tensor>(shard(values, tt::tt_metal::DataType::FLOAT32));
    }
    const std::vector<bfloat16> values = image.empty() ? std::vector<bfloat16>(count, bfloat16(0.0f))
                                                       : host_cache_values(leaf->type, image.data(), count);
    return std::make_shared<ttnn::Tensor>(shard(values, tt::tt_metal::DataType::BFLOAT16));
}

// Replace the cache content with a token-major host image; the address stays for every reader and captured trace.
void upload_cache_values(tt::tt_metal::distributed::MeshDevice * device, MetaliumKvCacheState & state, std::vector<bfloat16> values) {
    GGML_ASSERT(state.cache != nullptr && state.owning_device == device);
    const ttnn::Tensor canonical = canonical_cache(device, state, std::move(values));
    GGML_ASSERT(state.cache->logical_shape() == canonical.logical_shape() && state.cache->dtype() == canonical.dtype() &&
        state.cache->layout() == canonical.layout());
    ttnn::copy(canonical, *state.cache);
}

// States with a mirror taken or rows staged, each once; metalium_kv_flush_pending empties it. Only the paths here and
// the whole-root upload/clear write a device cache between graphs, so a mirror stays current while it exists.
// g_kv_staging is the root of the latest ranged write; a write into another root flushes the staged rows first.
std::mutex g_kv_pending_mutex;
std::vector<std::weak_ptr<MetaliumKvCacheState>> g_kv_pending;
std::weak_ptr<MetaliumKvCacheState> g_kv_staging;

void track_kv_pending(const std::shared_ptr<MetaliumKvCacheState> & state) {
    std::lock_guard<std::mutex> lock(g_kv_pending_mutex);
    if (!state->pending_tracked) {
        state->pending_tracked = true;
        g_kv_pending.push_back(state);
    }
}

// Totals of the ranged writes into token-major roots since the last flush line: tile-page roots, row runs, rows, tile
// spans, whole-image round trips and time. The path totals never reset.
struct kv_state_write_counts {
    size_t roots = 0;
    size_t runs = 0;
    size_t rows = 0;
    size_t spans = 0;
    size_t whole_images = 0;
    double ms = 0.0;
};
kv_state_write_counts g_kv_state_writes;
size_t g_kv_tile_spans_total = 0;
size_t g_kv_whole_images_total = 0;

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

std::vector<bfloat16> & kv_mirror(const std::shared_ptr<MetaliumKvCacheState> & state) {
    if (state->mirror.empty()) {
        state->mirror = cache_host_values(*state);
        track_kv_pending(state);
    }
    return state->mirror;
}

void drop_kv_pending(MetaliumKvCacheState & state) {
    state.mirror = {};
    state.mirror_dirty = false;
    state.staged_rows = {};
}

// Token blocks (tile rows) [first, first + count) of one stream.
struct cache_block_span {
    uint32_t stream;
    uint32_t first;
    uint32_t count;
};

constexpr uint32_t CACHE_TILE_VALUES = 32 * 32;
constexpr uint64_t CACHE_TILE_BYTES = CACHE_TILE_VALUES * sizeof(bfloat16);

// Pages are addressed directly when the cache is one device's BF16 DRAM-interleaved buffer of plain 32x32 tiles with
// 16x16 faces in canonical [stream][head][token][dim] shape: page ((stream * heads + head) * token_tiles + block) *
// dim_tiles + dim_tile.
bool cache_pages_addressable(const MetaliumKvCacheState & state) {
    if (state.cache == nullptr || state.cache->device()->num_devices() != 1) {
        return false;
    }
    const ttnn::Tensor & cache = *state.cache;
    const ggml_metalium_kv_root_geometry & desc = state.geometry;
    const uint32_t token_tiles = (desc.capacity + 31) / 32;
    const uint32_t dim_tiles = (desc.head_dim + 31) / 32;
    const tt::tt_metal::Tile & tile = cache.tensor_spec().tile();
    return cache.dtype() == tt::tt_metal::DataType::BFLOAT16 && cache.layout() == tt::tt_metal::Layout::TILE &&
        cache.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM &&
        cache.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED &&
        tile.get_tile_shape() == std::array<uint32_t, 2>{32, 32} &&
        tile.get_face_shape() == std::array<uint32_t, 2>{16, 16} &&
        !tile.get_transpose_within_face() && !tile.get_transpose_of_faces() &&
        cache.padded_shape() == ttnn::Shape({desc.stream_count, desc.head_count, token_tiles * 32, dim_tiles * 32}) &&
        cache.buffer()->page_size() == CACHE_TILE_BYTES &&
        cache.buffer()->size() ==
            static_cast<uint64_t>(desc.stream_count) * desc.head_count * token_tiles * dim_tiles * CACHE_TILE_BYTES;
}

// Write the staged rows into the cache: one read of the covering tile rows' pages, rows patched on the host, one write
// back. The other rows of those tiles keep their bytes and the cache address holds.
void write_staged_rows(MetaliumKvCacheState & state) {
    if (state.staged_rows.empty()) {
        return;
    }
    GGML_ASSERT(cache_pages_addressable(state));
    const auto start = std::chrono::steady_clock::now();
    const ggml_metalium_kv_root_geometry & desc = state.geometry;
    const size_t width = static_cast<size_t>(desc.head_dim) * desc.head_count;

    std::vector<std::pair<uint32_t, uint32_t>> blocks;   // (stream, token block) of every staged row
    for (const auto & [first, rows] : state.staged_rows) {
        const uint32_t end = first + static_cast<uint32_t>(rows.size() / width);
        for (uint32_t row = first; row < end; ++row) {
            blocks.emplace_back(row / desc.capacity, row % desc.capacity / 32);
        }
        g_kv_state_writes.rows += end - first;
    }
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
    std::vector<cache_block_span> spans;
    for (const auto & [stream, block] : blocks) {
        if (!spans.empty() && spans.back().stream == stream && spans.back().first + spans.back().count == block) {
            ++spans.back().count;
        } else {
            spans.push_back({stream, block, 1});
        }
    }

    // The host image holds, per span, each head's pages in device order; one head's tile row is dim_tiles tiles.
    const ttnn::Shape & padded = state.cache->padded_shape();
    const uint32_t token_tiles = padded[2] / 32;
    const uint32_t dim_tiles = padded[3] / 32;
    const size_t block_values = static_cast<size_t>(dim_tiles) * CACHE_TILE_VALUES;
    std::vector<size_t> span_base;
    size_t total = 0;
    for (const cache_block_span & span : spans) {
        span_base.push_back(total);
        total += static_cast<size_t>(span.count) * desc.head_count * block_values;
    }
    std::vector<bfloat16> pages(total);
    const auto head_pages = [&](size_t span, uint32_t head) {
        return pages.data() + span_base[span] + static_cast<size_t>(head) * spans[span].count * block_values;
    };
    const auto head_region = [&](const cache_block_span & span, uint32_t head) {
        const uint64_t page =
            (static_cast<uint64_t>(span.stream) * desc.head_count + head) * token_tiles * dim_tiles +
            static_cast<uint64_t>(span.first) * dim_tiles;
        return tt::tt_metal::BufferRegion(page * CACHE_TILE_BYTES, span.count * dim_tiles * CACHE_TILE_BYTES);
    };

    auto & queue = state.cache->device()->mesh_command_queue();
    for (size_t i = 0; i < spans.size(); ++i) {
        for (uint32_t head = 0; head < desc.head_count; ++head) {
            ttnn::copy_to_host(queue, *state.cache, reinterpret_cast<std::byte *>(head_pages(i, head)),
                head_region(spans[i], head), false);
        }
    }
    tt::tt_metal::distributed::Finish(queue);

    for (const auto & [first, rows] : state.staged_rows) {
        const uint32_t end = first + static_cast<uint32_t>(rows.size() / width);
        for (uint32_t row = first; row < end; ++row) {
            const uint32_t stream = row / desc.capacity;
            const uint32_t token = row % desc.capacity;
            const auto span = std::prev(std::upper_bound(spans.begin(), spans.end(), std::make_pair(stream, token / 32),
                [](const std::pair<uint32_t, uint32_t> & key, const cache_block_span & s) {
                    return key < std::make_pair(s.stream, s.first);
                }));
            const uint32_t r = token % 32;
            for (uint32_t head = 0; head < desc.head_count; ++head) {
                bfloat16 * tiles = head_pages(static_cast<size_t>(span - spans.begin()), head) + (token / 32 - span->first) * block_values;
                const bfloat16 * values = rows.data() + (row - first) * width + static_cast<size_t>(head) * desc.head_dim;
                for (uint32_t d = 0; d < desc.head_dim; ++d) {
                    // Faces in row-major order in a tile, values row-major in a face.
                    tiles[d / 32 * CACHE_TILE_VALUES + (r / 16 * 2 + d % 32 / 16) * 256 + r % 16 * 16 + d % 16] = values[d];
                }
            }
        }
    }

    for (size_t i = 0; i < spans.size(); ++i) {
        for (uint32_t head = 0; head < desc.head_count; ++head) {
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte *>(head_pages(i, head)), *state.cache,
                head_region(spans[i], head));
        }
    }
    tt::tt_metal::distributed::Finish(queue);
    g_kv_state_writes.roots += 1;
    g_kv_state_writes.runs += state.staged_rows.size();
    g_kv_state_writes.spans += spans.size();
    g_kv_state_writes.ms += elapsed_ms(start);
    g_kv_tile_spans_total += spans.size();
    state.staged_rows = {};
}

} // namespace

// Read at each call, not once: tests turn it on around one graph.
bool metalium_kv_trace_enabled() {
    return ggml_metalium_env_flag("GGML_METALIUM_KV_TRACE");
}

namespace {

ggml_tensor_extra_metalium * leaf_extra(const ggml_tensor * tensor) {
    const ggml_tensor * leaf = ggml_metalium_storage_leaf(tensor);
    return leaf != nullptr ? static_cast<ggml_tensor_extra_metalium *>(leaf->extra) : nullptr;
}

} // namespace

ggml_metalium_leaf_kind metalium_leaf_kind(const ggml_tensor * leaf) {
    const auto * meta = leaf != nullptr && leaf->view_src == nullptr ? static_cast<const ggml_tensor_extra_metalium *>(leaf->extra) : nullptr;
    return meta != nullptr ? meta->leaf_kind : ggml_metalium_leaf_kind::plain;
}

bool metalium_leaf_plain_state(const ggml_tensor * leaf) {
    const auto * meta = leaf != nullptr && leaf->view_src == nullptr ? static_cast<const ggml_tensor_extra_metalium *>(leaf->extra) : nullptr;
    return meta != nullptr && meta->leaf_kind == ggml_metalium_leaf_kind::plain &&
        meta->shown_kind.value_or(ggml_metalium_leaf_kind::plain) != ggml_metalium_leaf_kind::plain;
}

bool metalium_leaf_holds_state(const ggml_tensor * leaf) {
    const auto * meta = leaf != nullptr && leaf->view_src == nullptr ? static_cast<const ggml_tensor_extra_metalium *>(leaf->extra) : nullptr;
    return meta == nullptr || meta->leaf_kind != ggml_metalium_leaf_kind::plain || !meta->shown_kind.has_value() ||
        *meta->shown_kind != ggml_metalium_leaf_kind::plain;
}

void metalium_leaf_judge(ggml_tensor * leaf, ggml_metalium_leaf_kind shown, tt::tt_metal::distributed::MeshDevice * mesh,
        const std::vector<std::byte> & image) {
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(leaf->extra);
    GGML_ASSERT(meta != nullptr && meta->leaf_kind == ggml_metalium_leaf_kind::plain && !meta->shown_kind.has_value());
    meta->shown_kind = shown;
    if (shown != ggml_metalium_leaf_kind::plain && leaf->type == GGML_TYPE_F32) {
        if (!image.empty()) {
            meta->tensor = std::make_shared<ttnn::Tensor>(tiled_image(mesh, leaf, ttnn::Shape({static_cast<uint32_t>(leaf->ne[3]),
                static_cast<uint32_t>(leaf->ne[2]), static_cast<uint32_t>(leaf->ne[1]), static_cast<uint32_t>(leaf->ne[0])}), image));
        } else if (meta->tensor != nullptr && meta->tensor->dtype() != tt::tt_metal::DataType::FLOAT32) {
            meta->tensor = std::make_shared<ttnn::Tensor>(ttnn::typecast(*meta->tensor, tt::tt_metal::DataType::FLOAT32));
        }
    }
    meta->staged_host_bytes.clear();
}

ggml_metalium_kv_root_geometry metalium_kv_held_geometry(const ggml_metalium_kv_root_geometry & root, const ggml_metalium_split_state & placement,
        ggml_metalium_mesh_shape mesh) {
    ggml_metalium_kv_root_geometry held = root;
    for (uint32_t axis = 0; axis < 2; ++axis) {
        if (placement[axis].kind == ggml_metalium_axis_split_kind::split) {
            const uint32_t shards = (axis == 0 ? mesh.rows : mesh.cols) / placement[axis].replicas;
            GGML_ASSERT(shards > 0 && root.head_count % shards == 0 && "metalium: a KV root splits by whole KV heads");
            held.head_count /= shards;
        }
    }
    return held;
}

const ggml_metalium_kv_root_geometry & metalium_kv_leaf_geometry(const MetaliumKvCacheState & state, const ggml_tensor * leaf) {
    return leaf->ne[0] == static_cast<int64_t>(state.image.head_dim) * state.image.head_count ? state.image : state.geometry;
}

void metalium_leaf_adopt(ggml_tensor * leaf, const ggml_metalium_leaf_form & form, const ggml_metalium_split_state & placement,
        tt::tt_metal::distributed::MeshDevice * mesh, const std::vector<std::byte> & image, const ggml_metalium_tp_upload * store_split) {
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(leaf->extra);
    GGML_ASSERT(meta != nullptr && meta->leaf_kind == ggml_metalium_leaf_kind::plain && form.kind != ggml_metalium_leaf_kind::plain);
    if (form.kind == ggml_metalium_leaf_kind::kv) {
        auto state = std::make_shared<MetaliumKvCacheState>();
        state->image = form.kv;
        state->placement = placement;
        state->geometry = metalium_kv_held_geometry(form.kv, placement, {mesh->shape()[0], mesh->shape()[1]});
        state->type = leaf->type;
        if (ttggml::kv_quant_type(leaf->type)) {
            GGML_ASSERT(placement == ggml_metalium_split_state{} && form.kv.layout == ggml_metalium_kv_layout::token_major);
            state->records = std::make_shared<ttnn::Tensor>(ttggml::kv_quant_records(mesh, leaf->type, quant_rows(*state),
                quant_width(*state), image.empty() ? nullptr : image.data()));
            state->scratch = quant_scratch(mesh, state->geometry);
        } else {
            state->cache = make_cache(mesh, *state, image.empty() ? std::vector<bfloat16>{} : ggml_metalium_kv_token_major_image(form.kv,
                host_cache_values(leaf->type, image.data(), static_cast<size_t>(ggml_nelements(leaf)))));
        }
        state->owning_device = mesh;
        state->valid_rows.assign(static_cast<size_t>(form.kv.capacity) * form.kv.stream_count, !image.empty());
        meta->kv_cache = std::move(state);
    } else {
        const ggml_metalium_tp_upload split = store_split != nullptr ? *store_split : ggml_metalium_tp_upload{};
        meta->row_folded = make_fold(mesh, leaf, image, split);
        meta->tp_upload = split;
    }
    meta->leaf_kind = form.kind;
    meta->shown_kind = form.kind;
    meta->tensor.reset();
    meta->staged_host_bytes.clear();
}

void metalium_store_refold(ggml_tensor * leaf, tt::tt_metal::distributed::MeshDevice * mesh, const std::vector<std::byte> & image,
        const ggml_metalium_tp_upload & split) {
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(leaf->extra);
    GGML_ASSERT(meta != nullptr && meta->leaf_kind == ggml_metalium_leaf_kind::store);
    meta->row_folded = make_fold(mesh, leaf, image, split);
    meta->tp_upload = split;
}

bool metalium_kv_place(const ggml_tensor * root, const ggml_metalium_split_state & placement) {
    // a root no step adopted (no_alloc memory probe, or no graph ran yet) is adopted as its plan places it
    const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(root);
    if (state == nullptr || state->placement == placement) {
        return false;
    }
    GGML_ASSERT(state->records == nullptr && "metalium: a Q8_0 / Q4_0 KV cache is not split over chips");
    // values written under the former placement carry over
    tt::tt_metal::distributed::MeshDevice * device = state->cache->device();
    write_staged_rows(*state);
    std::vector<bfloat16> image = state->mirror_dirty ? std::move(state->mirror) : cache_host_values(*state);
    drop_kv_pending(*state);
    state->cache.reset();
    state->placement = placement;
    state->geometry = metalium_kv_held_geometry(state->image, placement, {device->shape()[0], device->shape()[1]});
    state->cache = make_cache(device, *state, std::move(image));
    return true;
}

std::shared_ptr<MetaliumKvCacheState> metalium_kv_state(const ggml_tensor * tensor) {
    const ggml_tensor_extra_metalium * meta = leaf_extra(tensor);
    return meta != nullptr && meta->leaf_kind == ggml_metalium_leaf_kind::kv ? meta->kv_cache : nullptr;
}

bool metalium_kv_update_of(const ggml_tensor * node, ggml_metalium_kv_update * update) {
    if (node == nullptr || node->op != GGML_OP_SET_ROWS) {
        return false;
    }
    const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(node->src[2]);
    return state != nullptr && ggml_metalium_kv_update_of(node, metalium_kv_leaf_geometry(*state, ggml_metalium_storage_leaf(node->src[2])),
        update) == ggml_metalium_kv_result::valid;
}

const ggml_tensor * metalium_kv_root(const ggml_tensor * tensor) {
    if (tensor != nullptr && tensor->op == GGML_OP_SET_ROWS) {
        return metalium_kv_update_of(tensor, nullptr) ? ggml_metalium_storage_leaf(tensor->src[2]) : nullptr;
    }
    return metalium_kv_state(tensor) != nullptr ? ggml_metalium_storage_leaf(tensor) : nullptr;
}

const ggml_tensor * metalium_rs_root(const ggml_tensor * tensor) {
    const ggml_tensor * leaf = ggml_metalium_storage_leaf(tensor);
    return metalium_leaf_kind(leaf) == ggml_metalium_leaf_kind::store ? leaf : nullptr;
}

const ggml_tensor * metalium_state_root(const ggml_tensor * tensor) {
    const ggml_tensor * root = metalium_kv_root(tensor);
    return root != nullptr ? root : metalium_rs_root(tensor);
}

static ggml_metalium_arch_switch metalium_kv_general_switch() {
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_KV_GENERAL");
    return setting;
}

bool metalium_kv_general_on(const ggml_metalium_admission & admission) {
    return ggml_metalium_arch_switch_on(metalium_kv_general_switch(), ggml_metalium_arch_path::kv_general, admission);
}

ggml_metalium_arch_switch metalium_kv_fused_switch() {
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_KV_FUSED");
    return setting;
}

static_assert(ttggml::KV_PAIR_WRITE_MAX_ROWS == GGML_METALIUM_KV_PAIR_WRITE_MAX_ROWS, "the pair writer's row limit");

// GGML_METALIUM_KV_SINGLE_WRITE (default on): a multi-token write into a cache no pair takes runs as one kv_pair_write
// program over its one cache; 0 keeps the per-token writer.
static bool metalium_kv_single_write_on() {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_KV_SINGLE_WRITE", true);
    return on;
}

ggml_metalium_arch_switch metalium_kv_pair_write_switch() {
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_KV_PAIR_WRITE");
    return setting;
}

metalium_kv_writer_limits metalium_kv_writer_limits_for(const tt::tt_metal::IDevice & device) {
    const auto grid = device.compute_with_storage_grid_size();
    const ggml_metalium_admission & admission = metalium_device_admission(&device);
    const auto * mesh = dynamic_cast<const tt::tt_metal::distributed::MeshDevice *>(&device);
    const bool quantized = device.arch() == tt::ARCH::BLACKHOLE && (mesh == nullptr || mesh->num_devices() == 1);
    return {metalium_l1_budget_bytes(device), static_cast<uint32_t>(grid.x * grid.y), metalium_kv_general_switch(), &admission,
        quantized};
}

const char * metalium_kv_root_refusal(const ggml_metalium_kv_root_geometry & root, ggml_type type, const metalium_kv_writer_limits & limits) {
    if (ttggml::kv_quant_type(type)) {
        if (!limits.quantized) {
            return "a Q8_0 or Q4_0 cache is held on one Blackhole chip only";
        }
        if (root.layout != ggml_metalium_kv_layout::token_major) {
            return "a Q8_0 or Q4_0 V cache is read by flash attention only (-fa on)";
        }
        if (root.head_dim % 32 != 0 || root.capacity % 32 != 0) {
            return "a Q8_0 or Q4_0 cache needs head_dim and capacity in multiples of 32";
        }
        return nullptr;
    }
    if (!supported_float_type(type)) {
        return "requires F32, F16 or BF16 root and source types";
    }
    const ggml_metalium_kv_writer_geometry geometry =
        ggml_metalium_kv_writer_geometry_for(root.head_dim, root.head_count, root.stream_count);
    if (geometry.users > limits.grid_cores) {
        return "the writer takes one core per stream and 32-head group, more than the compute grid has";
    }
    if (ggml_metalium_kv_update_l1_bytes(geometry) > limits.l1_budget_bytes) {
        return "the update shard and writer buffers exceed L1 at this head_dim and user count";
    }
    return ggml_metalium_kv_general_refusal(limits.general, limits.admission, root.stream_count, geometry, root.head_dim);
}

const char * metalium_kv_update_refusal(const ggml_tensor * node, const ggml_metalium_kv_root_geometry & root,
        const metalium_kv_writer_limits & limits) {
    const ggml_metalium_kv_result result = ggml_metalium_kv_update_of(node, root, nullptr);
    if (result != ggml_metalium_kv_result::valid) {
        return ggml_metalium_kv_result_name(result);
    }
    if (ggml_metalium_storage_leaf(node->src[1]) == nullptr) {
        return "the ids are computed: the writer decodes them from their host values at graph entry";
    }
    if (ttggml::kv_quant_type(node->src[2]->type)) {
        return supported_float_type(node->src[0]->type) ? metalium_kv_root_refusal(root, node->src[2]->type, limits)
                                                        : "a Q8_0 or Q4_0 cache takes F32, F16 or BF16 rows";
    }
    return metalium_kv_root_refusal(root, node->src[2]->type, limits);
}

const char * metalium_kv_fused_pair_refusal(const ggml_cgraph * cgraph, int first, int second) {
    GGML_ASSERT(cgraph != nullptr && 0 <= first && first < second && second < cgraph->n_nodes);
    const ggml_tensor * nodes[2] = {cgraph->nodes[first], cgraph->nodes[second]};
    ggml_metalium_kv_update updates[2]{};
    const MetaliumKvCacheState * states[2] = {};
    const MetaliumKvPositionInput * inputs[2] = {};
    for (int i = 0; i < 2; ++i) {
        if (!metalium_kv_update_of(nodes[i], &updates[i])) {
            return "not a SET_ROWS into a KV root";
        }
        states[i] = metalium_kv_state(nodes[i]).get();
        const auto * index_meta = static_cast<const ggml_tensor_extra_metalium *>(nodes[i]->src[1]->extra);
        if (index_meta == nullptr || index_meta->kv_position == nullptr) {
            return "the ids were not decoded at graph entry";
        }
        inputs[i] = index_meta->kv_position.get();
    }
    const ggml_metalium_kv_root_geometry & a = updates[0].root;
    const ggml_metalium_kv_root_geometry & b = updates[1].root;
    if (updates[0].tokens == 1 || updates[1].tokens == 1) {
        return "a one-token write takes the decode writer";
    }
    if (states[0] == states[1]) {
        return "two writers of one root";
    }
    if (states[0]->records != nullptr || states[1]->records != nullptr) {
        return "a Q8_0 or Q4_0 cache takes its own writer";
    }
    if (a.head_dim != b.head_dim || a.head_count != b.head_count || a.capacity != b.capacity || a.stream_count != b.stream_count) {
        return "the two caches differ in geometry";
    }
    if (a.head_dim % 32 != 0) {
        return "the op takes a head_dim that is a multiple of 32";
    }
    if (a.capacity % 32 != 0) {
        return "the op takes a capacity that is a multiple of 32";
    }
    if (updates[0].tokens != updates[1].tokens) {
        return "the writers differ in row count";
    }
    if (inputs[0]->positions != inputs[1]->positions || inputs[0]->streams != inputs[1]->streams) {
        return "the writers disagree on the positions";
    }
    for (int i = first + 1; i < second; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_SET_ROWS) {
            return "another SET_ROWS sits between the two writers";
        }
        if (!ggml_metalium_node_computes(node)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const MetaliumKvCacheState * read = metalium_kv_state(node->src[s]).get();
            if (read != nullptr && (read == states[0] || read == states[1])) {
                return "a reader of the cache sits between the two writers";
            }
        }
    }
    return nullptr;
}

bool metalium_upload_kv_tensor(
        tt::tt_metal::distributed::MeshDevice * device,
        ggml_tensor * tensor,
        const void * data,
        size_t offset,
        size_t size) {
    const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(tensor);
    const ggml_tensor * root = ggml_metalium_storage_leaf(tensor);
    if (state == nullptr || offset != 0 || size != ggml_nbytes(root) || !ggml_metalium_kv_plan_view(tensor, state->image).flat) {
        return false;
    }
    if (state->records != nullptr) {
        metalium_write_kv_range(device, tensor, data, offset, size);
        state->decode_position.reset();
        state->update_count = 0;
        return true;
    }
    // The alias bytes are the root's own ggml image; the upload takes the token-major image of it.
    upload_cache_values(device, *state, ggml_metalium_kv_token_major_image(state->image,
        host_cache_values(root->type, data, static_cast<size_t>(ggml_nelements(root)))));
    drop_kv_pending(*state);
    std::fill(state->valid_rows.begin(), state->valid_rows.end(), true);
    state->decode_position.reset();
    state->update_count = 0;
    return true;
}

void metalium_read_kv_range(const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(tensor);
    GGML_ASSERT(state != nullptr && data != nullptr);
    if (size == 0) {
        return;
    }
    if (state->records != nullptr) {
        const size_t at = quant_root_offset(tensor, offset, size);
        const std::vector<uint8_t> bytes = ttggml::kv_quant_records_read(*state->records, state->type, quant_rows(*state), quant_width(*state));
        std::memcpy(data, bytes.data() + at, size);
        return;
    }
    // The covering token rows or elements, then the range's bytes out of them.
    std::vector<bfloat16> values;
    uint64_t skip = 0;
    if (state->image.layout == ggml_metalium_kv_layout::token_major) {
        const ggml_metalium_kv_row_range rows = ggml_metalium_kv_plan_rows(tensor, state->image, offset, size);
        GGML_ASSERT(rows.ok);
        write_staged_rows(*state);
        values = cache_row_values(*state, rows.first, rows.count);
        skip = rows.skip;
    } else {
        const ggml_metalium_kv_element_range elements = ggml_metalium_kv_plan_elements(tensor, state->image, offset, size);
        GGML_ASSERT(elements.ok);
        const std::vector<bfloat16> & mirror = kv_mirror(state);
        values.reserve(elements.count);
        for (uint64_t i = 0; i < elements.count; ++i) {
            values.push_back(mirror[ggml_metalium_kv_token_major_index(state->image, elements.first + i)]);
        }
        skip = elements.skip;
    }
    std::vector<std::byte> bytes(values.size() * ggml_type_size(tensor->type));
    store_cache_values(tensor->type, values.data(), values.size(), bytes.data());
    GGML_ASSERT(skip + size <= bytes.size());
    std::memcpy(data, bytes.data() + skip, size);
}

void metalium_write_kv_range(
        tt::tt_metal::distributed::MeshDevice * device,
        const ggml_tensor * tensor,
        const void * data,
        size_t offset,
        size_t size) {
    std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(tensor);
    GGML_ASSERT(state != nullptr && device != nullptr && data != nullptr);
    if (size == 0) {
        return;
    }
    if (state->records != nullptr) {
        // The whole image round trip: the records of one row hold other rows' bits.
        const size_t at = quant_root_offset(tensor, offset, size);
        std::vector<uint8_t> bytes = ttggml::kv_quant_records_read(*state->records, state->type, quant_rows(*state), quant_width(*state));
        std::memcpy(bytes.data() + at, data, size);
        ttggml::kv_quant_records_write(*state->records, state->type, quant_rows(*state), quant_width(*state), bytes.data());
        quant_mark_rows(*state, at, size);
        return;
    }
    std::shared_ptr<MetaliumKvCacheState> previous;
    {
        std::lock_guard<std::mutex> lock(g_kv_pending_mutex);
        previous = g_kv_staging.lock();
        g_kv_staging = state;
    }
    if (previous != nullptr && previous != state) {
        write_staged_rows(*previous);
    }
    const ggml_type type = tensor->type;
    const size_t type_size = ggml_type_size(type);
    const size_t width = static_cast<size_t>(state->image.head_dim) * state->image.head_count;
    if (state->image.layout == ggml_metalium_kv_layout::token_major) {
        const ggml_metalium_kv_row_range rows = ggml_metalium_kv_plan_rows(tensor, state->image, offset, size);
        GGML_ASSERT(rows.ok);
        std::vector<std::byte> bytes(static_cast<size_t>(rows.count) * width * type_size);
        if (rows.skip != 0 || size != bytes.size()) {
            // Part of a row: the covering rows' values first.
            write_staged_rows(*state);
            store_cache_values(type, cache_row_values(*state, rows.first, rows.count).data(), rows.count * width, bytes.data());
        }
        std::memcpy(bytes.data() + rows.skip, data, size);
        std::vector<bfloat16> values = host_cache_values(type, bytes.data(), rows.count * width);
        if (cache_pages_addressable(*state)) {
            track_kv_pending(state);
            state->staged_rows.emplace_back(rows.first, std::move(values));
        } else {
            // A multi-device mesh: one whole-image round trip.
            const auto start = std::chrono::steady_clock::now();
            std::vector<bfloat16> image = cache_host_values(*state);
            std::copy(values.begin(), values.end(), image.begin() + static_cast<size_t>(rows.first) * width);
            upload_cache_values(device, *state, std::move(image));
            g_kv_state_writes.whole_images += 1;
            g_kv_state_writes.ms += elapsed_ms(start);
            g_kv_whole_images_total += 1;
        }
        std::fill(state->valid_rows.begin() + rows.first, state->valid_rows.begin() + rows.first + rows.count, true);
        return;
    }
    const ggml_metalium_kv_element_range elements = ggml_metalium_kv_plan_elements(tensor, state->image, offset, size);
    GGML_ASSERT(elements.ok);
    std::vector<bfloat16> & mirror = kv_mirror(state);
    std::vector<std::byte> bytes(elements.count * type_size);
    if (elements.skip != 0 || size != bytes.size()) {
        // Part of an element: the covering elements' values first.
        std::vector<bfloat16> current;
        for (uint64_t i = 0; i < elements.count; ++i) {
            current.push_back(mirror[ggml_metalium_kv_token_major_index(state->image, elements.first + i)]);
        }
        store_cache_values(type, current.data(), current.size(), bytes.data());
    }
    std::memcpy(bytes.data() + elements.skip, data, size);
    const std::vector<bfloat16> patch = host_cache_values(type, bytes.data(), elements.count);
    for (uint64_t i = 0; i < elements.count; ++i) {
        const uint64_t index = ggml_metalium_kv_token_major_index(state->image, elements.first + i);
        mirror[index] = patch[i];
        state->valid_rows[index / width] = true;
    }
    state->mirror_dirty = true;
    state->mirror_device = device;
}

void metalium_kv_flush_pending() {
    std::vector<std::shared_ptr<MetaliumKvCacheState>> pending;
    {
        std::lock_guard<std::mutex> lock(g_kv_pending_mutex);
        for (const std::weak_ptr<MetaliumKvCacheState> & weak : g_kv_pending) {
            if (std::shared_ptr<MetaliumKvCacheState> state = weak.lock()) {
                state->pending_tracked = false;
                pending.push_back(std::move(state));
            }
        }
        g_kv_pending.clear();
        g_kv_staging.reset();
    }
    for (const std::shared_ptr<MetaliumKvCacheState> & state : pending) {
        write_staged_rows(*state);
        if (state->mirror_dirty) {
            // The mirror is the token-major image the upload takes.
            upload_cache_values(state->mirror_device, *state, std::move(state->mirror));
        }
        drop_kv_pending(*state);
    }
    const kv_state_write_counts & writes = g_kv_state_writes;
    if (writes.roots != 0 || writes.whole_images != 0) {
        metalium_log(GGML_LOG_LEVEL_DEBUG,
            "Metalium: KV state write: {} roots, {} row runs, {} rows, {} tile spans, {} whole images, {:.1f} ms",
            writes.roots, writes.runs, writes.rows, writes.spans, writes.whole_images, writes.ms);
        g_kv_state_writes = {};
    }
}

// Test hook: tile row spans and whole-image round trips of the ranged writes since process start.
extern "C" void ggml_backend_metalium_kv_state_write_totals(size_t * tile_spans, size_t * whole_images);
extern "C" void ggml_backend_metalium_kv_state_write_totals(size_t * tile_spans, size_t * whole_images) {
    *tile_spans = g_kv_tile_spans_total;
    *whole_images = g_kv_whole_images_total;
}

static uint64_t g_kv_allocation_epoch = 0;

void metalium_kv_next_allocation_epoch() {
    ++g_kv_allocation_epoch;
}

uint64_t metalium_kv_allocation_epoch() {
    return g_kv_allocation_epoch;
}

const MetaliumKvPositionInput * metalium_kv_bound_writer(const MetaliumKvCacheState * state) {
    return state != nullptr && state->decode_position != nullptr &&
            state->decode_allocation_epoch == g_kv_allocation_epoch
        ? state->decode_position.get() : nullptr;
}

const char * metalium_kv_binding_state(const MetaliumKvCacheState * state) {
    if (state == nullptr || state->decode_position == nullptr) {
        return "none";
    }
    return state->decode_allocation_epoch == g_kv_allocation_epoch ? "current" : "stale";
}

MetaliumKvGraphPlan metalium_kv_graph_plan(const ggml_cgraph * cgraph) {
    MetaliumKvGraphPlan plan;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            plan.attention_nodes.push_back({i, ggml_backend_metalium_attention_signature(node, nullptr)});
            continue;
        }
        ggml_metalium_kv_update update{};
        if (!metalium_kv_update_of(node, &update)) {
            continue;
        }
        const ggml_metalium_kv_root_geometry & root = update.root;
        const ggml_tensor * heads = metalium_kv_update_heads(node, update);
        if (metalium_is_lazy_alias(heads)) {
            heads = nullptr;
        }
        // One user (one stream, one tile row of heads) at one token; head_dim % 32 == 0 so the RoPE writes a tile-aligned row.
        const ggml_metalium_kv_writer_geometry geometry =
            ggml_metalium_kv_writer_geometry_for(root.head_dim, root.head_count, root.stream_count);
        std::optional<tt::tt_metal::MemoryConfig> placement;
        const bool quantized = ttggml::kv_quant_type(node->src[2]->type);
        if (heads != nullptr && !quantized && metalium_honors_memory_config(heads) && update.tokens == 1 && root.head_dim % 32 == 0 &&
                geometry.users == 1) {
            placement = metalium_kv_update_input_memory_config(geometry, root.head_dim, 1, 1);
        }
        plan.writers.push_back({i, update, heads, std::move(placement), 0, 0});
    }
    // Readers of every head tensor a writer may place, counted in one walk; a head tensor is no lazy alias.
    struct head_uses {
        int32_t direct = 0;
        int32_t readers = 0;
    };
    std::unordered_map<const ggml_tensor *, head_uses> uses;
    for (const MetaliumKvGraphPlan::writer & writer : plan.writers) {
        if (writer.placement.has_value()) {
            uses.emplace(writer.heads, head_uses{});
        }
    }
    for (int i = 0; i < cgraph->n_nodes && !uses.empty(); ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        const bool alias = metalium_is_lazy_alias(node);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * source = node->src[s];
            if (source == nullptr) {
                continue;
            }
            if (const auto it = uses.find(source); it != uses.end()) {
                ++it->second.direct;
            }
            if (alias) {
                continue;
            }
            while (metalium_is_lazy_alias(source)) {
                source = lazy_parent(source);
            }
            if (const auto it = uses.find(source); it != uses.end()) {
                ++it->second.readers;
            }
        }
    }
    for (MetaliumKvGraphPlan::writer & writer : plan.writers) {
        if (writer.placement.has_value()) {
            writer.direct_uses = uses.at(writer.heads).direct;
            writer.readers = uses.at(writer.heads).readers;
        }
    }
    return plan;
}

namespace {

// A KV writer of this pass: its node, its root's state and its decoded ids.
struct kv_writer {
    int node;
    MetaliumKvCacheState * state;
    const MetaliumKvPositionInput * input;
};

// Decode the host ids of `ids` into `input` and upload its index pages: the per-token writer's [steps, users] table
// and, for a multi-token update, the fused writer's physical rows. Returns the reason a payload is not one the writer
// takes, nullptr when it is.
const char * decode_ids(MetaliumKvPositionInput & input, const ggml_tensor * ids, tt::tt_metal::distributed::MeshDevice * mesh) {
    const ggml_tensor_extra_metalium * storage = leaf_extra(ids);
    const size_t bytes = ggml_nbytes(ids);
    if (storage == nullptr || !ggml_is_contiguous(ids) || ids->view_offs + bytes > storage->set_bytes.size()) {
        static thread_local std::string why;
        const ggml_tensor * leaf = ggml_metalium_storage_leaf(ids);
        why = fmt::format("the ids have no host values (a whole set_tensor of their leaf): ids '{}' {} B at {}, leaf '{}' extra {} "
                          "set_bytes {} deferred {} unread {}", ids->name, bytes, ids->view_offs, leaf != nullptr ? leaf->name : "-",
                          storage != nullptr, storage != nullptr ? storage->set_bytes.size() : 0,
                          storage != nullptr ? storage->deferred_input.size() : 0, storage != nullptr && storage->unread_input);
        return why.c_str();
    }
    ggml_metalium_kv_decoded_positions decoded;
    const ggml_metalium_kv_result result =
        ggml_metalium_kv_decode_positions(input.update, ids->type, storage->set_bytes.data() + ids->view_offs, bytes, &decoded);
    if (result != ggml_metalium_kv_result::valid) {
        return ggml_metalium_kv_result_name(result);
    }
    input.writer = ggml_metalium_kv_plan_writer(input.update, decoded);
    input.all_rows_current = false;
    input.positions = std::move(decoded.positions);
    input.streams = std::move(decoded.streams);
    input.stream_count = decoded.stream_count;
    metalium_upload_index_page(mesh, input.writer.index, ttnn::Shape({input.writer.steps, input.writer.users}), input.tensor);
    const uint32_t tokens = static_cast<uint32_t>(input.positions.size());
    // The pair writer's index pages, one per call (pair_writers takes the same chunk rows).
    const uint32_t chunk_rows = ggml_metalium_kv_fused_chunk_rows(metalium_kv_pair_write_switch(), metalium_device_admission(mesh));
    input.rows.resize(tokens > 1 ? (tokens + chunk_rows - 1) / chunk_rows : 0);
    for (uint32_t chunk = 0; chunk < input.rows.size(); ++chunk) {
        const uint32_t begin = chunk * chunk_rows;
        const uint32_t end = std::min(tokens, begin + chunk_rows);
        std::vector<int32_t> rows(end - begin);
        for (uint32_t i = begin; i < end; ++i) {
            rows[i - begin] = static_cast<int32_t>(ggml_metalium_kv_row(input.streams[i], input.positions[i], input.update.root.capacity));
        }
        metalium_upload_index_page(mesh, std::move(rows), ttnn::Shape({1, end - begin}), input.rows[chunk]);
    }
    return nullptr;
}

// Decode each writer's ids once per ids tensor and bind each one-row-per-selected-stream writer as its root's decode
// writer: the decode routes read its [1, users] position page through the root's page (decode_positions), which holds
// this pass's values before any node runs unless another writer released it. A payload the writer cannot take fails
// the graph.
enum ggml_status bind_writers(const ggml_cgraph * cgraph, const MetaliumKvGraphPlan & plan, tt::tt_metal::distributed::MeshDevice * mesh,
        std::vector<kv_writer> & writers) {
    std::vector<const MetaliumKvPositionInput *> decoded;
    for (const MetaliumKvGraphPlan::writer & writer : plan.writers) {
        ggml_tensor * node = cgraph->nodes[writer.node];
        const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(node);
        auto * index_meta = static_cast<ggml_tensor_extra_metalium *>(node->src[1]->extra);
        GGML_ASSERT(state != nullptr && index_meta != nullptr && node->extra != nullptr);
        std::shared_ptr<MetaliumKvPositionInput> & input = index_meta->kv_position;
        const char * refusal = nullptr;
        if (input == nullptr) {
            input = std::make_shared<MetaliumKvPositionInput>();
            input->update = writer.update;
        } else if (!same_position_schema(input->update, writer.update)) {
            // the writer bound last runs; one whose heads group otherwise (a tensor-parallel shadow) plans positions again
            const ggml_metalium_kv_root_geometry & a = input->update.root, & b = writer.update.root;
            if (a.layout == b.layout && a.capacity == b.capacity && a.stream_count == b.stream_count &&
                input->update.tokens == writer.update.tokens) {
                input->update = writer.update;
            } else {
                refusal = "its ids also feed a write into a cache of another geometry";
            }
        }
        if (refusal == nullptr && std::find(decoded.begin(), decoded.end(), input.get()) == decoded.end()) {
            refusal = decode_ids(*input, node->src[1], mesh);
            decoded.push_back(input.get());
        }
        if (refusal != nullptr) {
            metalium_log(GGML_LOG_LEVEL_ERROR, "Metalium KV write '{}' into '{}' refused: {}", node->name, metalium_kv_root(node)->name, refusal);
            return GGML_STATUS_FAILED;
        }
        if (state->records != nullptr && !input->all_rows_current) {
            std::vector<int32_t> rows(input->positions.size());
            for (size_t i = 0; i < rows.size(); ++i) {
                rows[i] = static_cast<int32_t>(ggml_metalium_kv_row(input->streams[i], input->positions[i], input->update.root.capacity));
            }
            const ttnn::Shape shape({1, static_cast<uint32_t>(rows.size())});
            if (input->all_rows != nullptr && input->all_rows->logical_shape() != shape) {
                input->all_rows.reset();
            }
            metalium_upload_index_page(mesh, std::move(rows), shape, input->all_rows);
            input->all_rows_current = true;
        }
        if (input->writer.steps == 1) {
            const MetaliumKvPositionInput * bound = metalium_kv_bound_writer(state.get());
            state->decode_position = input;
            state->decode_allocation_epoch = g_kv_allocation_epoch;
            switch (ggml_metalium_kv_position_page_for(bound != nullptr && bound != input.get(),
                        state->decode_positions != nullptr, input->tensor != nullptr,
                        state->decode_positions == input->tensor)) {
                case ggml_metalium_kv_position_page::keep:
                    break;
                case ggml_metalium_kv_position_page::release:
                    metalium_log_once(fmt::format(
                        "kv cache update: a second decode writer of root '{}' under one allocation: the root holds "
                        "no position page, its decode readers read the bound writer's (a reset moves it under a "
                        "captured reader)",
                        metalium_kv_root(node)->name));
                    state->decode_positions.reset();
                    break;
                case ggml_metalium_kv_position_page::adopt:
                    state->decode_positions = input->tensor;
                    break;
                case ggml_metalium_kv_position_page::copy_into_root:
                    GGML_ASSERT(input->tensor->logical_shape() == state->decode_positions->logical_shape() &&
                        input->tensor->dtype() == state->decode_positions->dtype() &&
                        input->tensor->layout() == state->decode_positions->layout());
                    ttnn::copy(*input->tensor, *state->decode_positions);
                    input->tensor = state->decode_positions;
                    break;
            }
        } else {
            state->decode_position = nullptr;
        }
        static_cast<ggml_tensor_extra_metalium *>(node->extra)->kv_fused = nullptr;
        writers.push_back({writer.node, state.get(), input.get()});
    }
    return GGML_STATUS_SUCCESS;
}

void place_head_tensors(const ggml_cgraph * cgraph, const MetaliumKvGraphPlan & plan) {
    // A head tensor whose producer honors memory_config and whose only reader is a one-token writer is placed in the
    // writer's shard, and the writer frees the shard after reading it. The reader count covers the whole graph this split
    // was cut from (splits share use counts): a reader in another split, or the host via OUTPUT, would read a freed tensor.
    for (const MetaliumKvGraphPlan::writer & writer : plan.writers) {
        if (writer.heads == nullptr || writer.heads->extra == nullptr) {
            continue;
        }
        auto * meta = static_cast<ggml_tensor_extra_metalium *>(writer.heads->extra);
        bool placed = false;
        if (!g_kv_update_relay_forced.load() && writer.placement.has_value() &&
                (writer.heads->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && writer.readers == 1) {
            const size_t slot = ggml_hash_find(&cgraph->visited_hash_set, writer.heads);
            const int32_t graph_uses = slot != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, slot)
                ? cgraph->use_counts[slot]
                : writer.direct_uses;
            placed = graph_uses == writer.direct_uses;
        }
        if (!placed) {
            meta->memory_config.reset();
        } else if (meta->memory_config != writer.placement) {
            meta->memory_config = writer.placement;
        }
    }
}

// Pair multi-token writers onto the fused op where the switch (or the kv_fused_default path) and the row count admit
// it: a writer with the SET_ROWS just before it, the later node issuing the write. Unpaired writers keep the
// per-token path; the reason is logged once per row count.
void pair_writers(const ggml_cgraph * cgraph, const std::vector<kv_writer> & writers, const ggml_metalium_device_facts & device) {
    const ggml_metalium_admission & admission = ggml_metalium_facts_admission(device);
    const char * const switch_refusal = ggml_metalium_kv_fused_refusal(metalium_kv_fused_switch(), admission);
    const uint32_t chunk_rows = ggml_metalium_kv_fused_chunk_rows(metalium_kv_pair_write_switch(), admission);
    std::vector<const char *> unpaired(writers.size(), "no multi-token writer next to it in this split");
    std::vector<bool> paired(writers.size(), false);
    uint32_t fused_rows = 0;
    uint32_t fused_layers = 0;
    uint32_t fused_chunks = 0;
    for (size_t w = 1; w < writers.size(); ++w) {
        const uint32_t rows = static_cast<uint32_t>(writers[w].input->positions.size());
        if (paired[w - 1] || rows == 1 || writers[w - 1].input->positions.size() == 1) {
            continue;
        }
        const char * refusal = switch_refusal != nullptr
            ? switch_refusal
            : ggml_metalium_kv_fused_rows_refusal(admission, rows, chunk_rows);
        if (refusal == nullptr) {
            refusal = metalium_kv_fused_pair_refusal(cgraph, writers[w - 1].node, writers[w].node);
        }
        if (refusal != nullptr) {
            unpaired[w - 1] = unpaired[w] = refusal;
            continue;
        }
        auto fused = std::make_shared<MetaliumKvFusedWrite>();
        fused->first = cgraph->nodes[writers[w - 1].node];
        fused->second = cgraph->nodes[writers[w].node];
        fused->rows = rows;
        fused->chunk_rows = chunk_rows;
        fused->chunks = (rows + chunk_rows - 1) / chunk_rows;
        static_cast<ggml_tensor_extra_metalium *>(fused->first->extra)->kv_fused = fused;
        static_cast<ggml_tensor_extra_metalium *>(fused->second->extra)->kv_fused = fused;
        paired[w - 1] = paired[w] = true;
        fused_rows = std::max(fused_rows, rows);
        ++fused_layers;
        fused_chunks += fused->chunks;
    }
    for (size_t w = 0; w < writers.size(); ++w) {
        const size_t rows = writers[w].input->positions.size();
        if (paired[w] || rows == 1) {
            continue;
        }
        metalium_log_once(fmt::format("kv cache update: a {}-row write keeps the per-token writer: {}", rows, unpaired[w]));
    }
    // rows= is the largest pair's row count.
    if (fused_layers != 0 && metalium_kv_trace_enabled()) {
        metalium_log(GGML_LOG_LEVEL_INFO, "METALIUM_KV fused update rows={} layers={} chunks={}", fused_rows, fused_layers, fused_chunks);
    }
}

// A leaf's values on the host for ggml_metalium_follow_decode_mask: a host buffer's data, the upload shadow of a marked
// float leaf, or an index leaf's last whole write.
bool decode_mask_leaf_values(const ggml_tensor * leaf, std::vector<float> & values) {
    const size_t n = static_cast<size_t>(ggml_nelements(leaf));
    const auto convert = [&](const void * data) {
        values.resize(n);
        switch (leaf->type) {
            case GGML_TYPE_F32: std::memcpy(values.data(), data, n * sizeof(float)); return true;
            case GGML_TYPE_F16: ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t *>(data), values.data(), static_cast<int64_t>(n)); return true;
            case GGML_TYPE_I32:
                for (size_t i = 0; i < n; ++i) {
                    values[i] = static_cast<float>(static_cast<const int32_t *>(data)[i]);
                }
                return true;
            default: return false;
        }
    };
    if (leaf->buffer != nullptr && ggml_backend_buffer_is_host(leaf->buffer) && leaf->data != nullptr) {
        return ggml_is_contiguous(leaf) && convert(leaf->data);
    }
    const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(leaf->extra);
    if (meta == nullptr) {
        return false;
    }
    if (leaf->type == GGML_TYPE_F32 || leaf->type == GGML_TYPE_F16) {
        if (!meta->attention_mask || meta->attention_mask_shadow.size() != n) {
            return false;
        }
        values = meta->attention_mask_shadow;
        return true;
    }
    return leaf->type == GGML_TYPE_I32 && meta->set_bytes.size() == ggml_nbytes(leaf) && convert(meta->set_bytes.data());
}

} // namespace

bool metalium_rows_values(const ggml_tensor * rows, std::vector<int32_t> & values) {
    if (rows == nullptr || rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows)) {
        return false;
    }
    const size_t n = static_cast<size_t>(ggml_nelements(rows));
    const void * data = nullptr;
    if (rows->buffer != nullptr && ggml_backend_buffer_is_host(rows->buffer)) {
        data = rows->data;
    } else if (const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(rows->extra);
               meta != nullptr && meta->set_bytes.size() == ggml_nbytes(rows)) {
        data = meta->set_bytes.data();
    }
    if (data == nullptr) {
        return false;
    }
    values.resize(n);
    std::memcpy(values.data(), data, n * sizeof(int32_t));
    return true;
}

namespace {

// What one pass's proof of the nodes over K/V rows produced: the pages of each mask and the paged call's inputs, so
// readers of one mask plan and upload once.
struct rows_pass_inputs {
    std::map<std::pair<const ggml_tensor *, uint32_t>, ggml_metalium_rows_pages> plans;
    std::set<std::tuple<const ggml_tensor *, uint32_t, uint32_t, uint32_t>> tables;
    std::set<const ggml_tensor *> masks;
};

// How a node over K/V rows (src[5], ggml_flash_attn_ext_rows) runs, recorded on its mask (rows_pass). Prompt over one
// run of rows from a tile boundary: prefill SDPA over those rows of K and V; any other prompt: prefill SDPA over the
// mask laid out at the rows. One token over rows [0, n): the node without the rows (`dense`, proven on the decode
// routes); any other token, or `paged` asked: the paged decode call with page table and mask rows written here. Every
// row the list shows must be populated. A list or mask without host values fails the graph.
enum ggml_status prove_rows(const ggml_tensor * node, const ggml_metalium_attention_signature & sig,
        const std::vector<kv_writer> & writers, tt::tt_metal::distributed::MeshDevice * mesh, rows_pass_inputs & made,
        bool paged, bool & dense) {
    dense = false;
    const ggml_tensor * mask = node->src[3];
    auto * mask_meta = static_cast<ggml_tensor_extra_metalium *>(mask->extra);
    const uint32_t n_rows = sig.kv_rows_len;
    const uint32_t slices = sig.streams;
    const uint32_t tokens = sig.q_tokens;
    std::vector<int32_t> rows;
    const char * missing = mask_meta == nullptr ? "the mask is not held by this backend"
        : !metalium_rows_values(node->src[5], rows) || rows.size() != static_cast<size_t>(n_rows) * slices
            ? "the K/V row lists are not known on the host"
        : mask_meta->attention_mask_shadow.size() != static_cast<size_t>(n_rows) * tokens * slices
            ? "the mask values are not known on the host" : nullptr;
    if (missing != nullptr) {
        metalium_log(GGML_LOG_LEVEL_ERROR, "Metalium attention '{}' over K/V rows refused: {}", node->name, missing);
        return GGML_STATUS_FAILED;
    }
    const std::optional<uint32_t> start = slices == 1 ? ggml_metalium_rows_run_start(rows.data(), n_rows) : std::nullopt;
    if (tokens > 1) {
        const bool run = start.has_value() && *start % GGML_METALIUM_ROWS_PAGE_ROWS == 0 && *start + n_rows <= sig.kv_len;
        mask_meta->rows_pass = run ? ggml_metalium_rows_pass::run : ggml_metalium_rows_pass::dense_mask;
        mask_meta->rows_param = run ? *start / GGML_METALIUM_ROWS_PAGE_ROWS : 0;
        return GGML_STATUS_SUCCESS;
    }
    if (!paged && start == std::optional<uint32_t>(0u)) {
        mask_meta->rows_pass = ggml_metalium_rows_pass::dense;
        mask_meta->rows_param = 0;
        dense = true;
        return GGML_STATUS_SUCCESS;
    }
    const std::vector<float> & shadow = mask_meta->attention_mask_shadow;
    if (sig.k_device_kv) {
        for (const ggml_tensor * operand : {node->src[1], node->src[2]}) {
            const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(operand);
            GGML_ASSERT(state != nullptr && state->geometry.stream_count == 1);
            std::vector<bool> populated = state->valid_rows;
            for (const kv_writer & writer : writers) {
                if (writer.state != state.get()) {
                    continue;
                }
                for (size_t token = 0; token < writer.input->positions.size(); ++token) {
                    populated[ggml_metalium_kv_row(writer.input->streams[token], writer.input->positions[token],
                        state->geometry.capacity)] = true;
                }
            }
            for (size_t i = 0; i < rows.size(); ++i) {
                const bool hidden = std::isinf(shadow[i]) && shadow[i] < 0.0f;
                if (rows[i] >= 0 && !hidden && (static_cast<size_t>(rows[i]) >= populated.size() || !populated[rows[i]])) {
                    metalium_log(GGML_LOG_LEVEL_ERROR, "Metalium attention '{}' over K/V rows refused: row {} of slice {} is shown and not populated in {}",
                        node->name, rows[i], i / n_rows, operand == node->src[1] ? "K" : "V");
                    return GGML_STATUS_FAILED;
                }
            }
        }
    }
    const uint32_t head_pages = ggml_metalium_rows_head_pages(sig);
    auto known = made.plans.find({mask, head_pages});
    if (known == made.plans.end()) {
        const char * reason = nullptr;
        std::optional<ggml_metalium_rows_pages> plan = ggml_metalium_rows_pages_for(rows.data(), shadow.data(), n_rows, slices,
            /*kv_heads=*/1, head_pages, sig.scale, &reason);
        if (!plan.has_value()) {
            metalium_log(GGML_LOG_LEVEL_ERROR, "Metalium attention '{}' over K/V rows refused: {}", node->name, reason);
            return GGML_STATUS_FAILED;
        }
        known = made.plans.emplace(std::make_pair(mask, head_pages), std::move(*plan)).first;
    }
    const ggml_metalium_rows_pages & plan = known->second;
    const uint32_t pages = plan.pages;
    // The one-KV-head plan's table spread over the node's KV heads: user s * kv_heads + h reads head h's pages.
    if (made.tables.insert({mask, sig.kv_heads, head_pages, pages}).second) {
        std::vector<int32_t> table(static_cast<size_t>(slices) * sig.kv_heads * pages);
        for (uint32_t b = 0; b < slices; ++b) {
            for (uint32_t h = 0; h < sig.kv_heads; ++h) {
                for (uint32_t j = 0; j < pages; ++j) {
                    table[(static_cast<size_t>(b) * sig.kv_heads + h) * pages + j] =
                        static_cast<int32_t>(h * head_pages) + plan.page_table[static_cast<size_t>(b) * pages + j];
                }
            }
        }
        const std::array<uint32_t, 4> key{slices, sig.kv_heads, head_pages, pages};
        metalium_upload_index_page(mesh, std::move(table), ttnn::Shape({slices * sig.kv_heads, pages}),
            mask_meta->rows_page_tables[key]);
        mask_meta->rows_read.push_back({false, key});
    }
    if (made.masks.insert(mask).second) {
        std::vector<bfloat16> values;
        values.reserve(plan.mask.size());
        for (const float value : plan.mask) {
            values.emplace_back(value);
        }
        metalium_upload_bf16_rows(mesh, std::move(values), ttnn::Shape({slices, 1, 1, pages * GGML_METALIUM_ROWS_PAGE_ROWS}),
            mask_meta->rows_masks[{slices, pages}]);
        mask_meta->rows_read.push_back({true, {slices, 0, 0, pages}});
    }
    mask_meta->rows_pass = ggml_metalium_rows_pass::paged;
    mask_meta->rows_param = pages;
    return GGML_STATUS_SUCCESS;
}

// How each decode FLASH_ATTN_EXT of the pass runs, from its mask's host shadow, recorded on the mask
// (ggml_tensor_extra_metalium::decode_pass). An attention node no device route takes fails the graph.
enum ggml_status prove_attention(const ggml_cgraph * cgraph, const MetaliumKvGraphPlan & plan, const std::vector<kv_writer> & writers,
        const ggml_metalium_attention_switches & switches, const ggml_metalium_device_facts & device,
        tt::tt_metal::distributed::MeshDevice * mesh) {
    // A mark left by an earlier pass must not count.
    for (const MetaliumKvGraphPlan::attention_node & attention : plan.attention_nodes) {
        const ggml_tensor * mask = cgraph->nodes[attention.node]->src[3];
        if (mask != nullptr && mask->extra != nullptr) {
            auto * mask_meta = static_cast<ggml_tensor_extra_metalium *>(mask->extra);
            mask_meta->decode_pass = ggml_metalium_decode_pass::causal;
            mask_meta->decode_window = 0;
            mask_meta->decode_host_reason = nullptr;
            mask_meta->decode_host_stream = -1;
            mask_meta->decode_mask_readback = false;
            mask_meta->rows_pass = ggml_metalium_rows_pass::none;
            mask_meta->rows_param = 0;
            mask_meta->rows_read.clear();
            if (mask->op != GGML_OP_NONE) {
                // A computed mask's values, followed from its uploaded leaves this pass.
                mask_meta->attention_mask_shadow.clear();
                std::vector<float> values;
                if (ggml_metalium_follow_decode_mask(mask, decode_mask_leaf_values, values)) {
                    mask_meta->attention_mask_shadow = std::move(values);
                }
            }
        }
    }
    // Mask row b is stream s0 + b of the node's streams. Both roots need writers bound under the current allocation epoch
    // that write one row P_b in each stream. Routes, in order:
    //  - causal kernel: every row is one run of zeros ending on its P_b and the runs show one sliding window
    //    (ggml_metalium_decode_window_of), or none; a window needs GGML_METALIUM_DECODE_WINDOW and an L1 fit;
    //  - static explicit-mask call: a window wrapped around a bounded cache, same switch, capacity geometry, no MLA node;
    //  - explicit-mask lowering: every row a 0/-inf shadow showing its P_b; a sink needs the window switch, an MLA node
    //    (causal only) is excluded, and several streams need decode_explicit_streams;
    //  - otherwise the CPU from read-back operands, untraced, with the reason on the mask.
    // A mask with no host values (or a computed mask whose pass would run on the CPU) runs the prefill SDPA over its device
    // copy (device_mask), or reads the mask back at run time (decode_mask_readback). A visible row no write has populated
    // refuses the graph. A softcap node is not proven (its lowering adds the mask on the device, so the pass stays
    // trace-eligible). A mask's rows are analysed once, by its first reader.
    struct mask_analysis {
        const ggml_tensor * mask;
        std::vector<std::optional<ggml_metalium_decode_run>> run;   // per mask row: its run of zeros
        std::vector<std::optional<ggml_metalium_explicit_decode_mask_summary>> visible;   // per mask row
        std::vector<const char *> reason;   // per mask row: why it has no summary
    };
    std::vector<mask_analysis> analyses;
    // This graph's rows as (state, row), sorted; taken when a proof first reads a row past a stream's valid prefix.
    std::vector<std::pair<uintptr_t, uint32_t>> written_rows;
    // The nodes over K/V rows: the pass's paged inputs, and the one-token nodes proven without the rows.
    rows_pass_inputs rows_made;
    std::vector<std::pair<const ggml_tensor *, ggml_metalium_attention_signature>> rows_dense;
    // The root has the n_kv rows the mask spans in `stream` and data in every row [0, last]: written before this graph or
    // by one of its writers. A summarised mask row shows [first_visible, last_visible] only.
    const auto populated_through = [&](MetaliumKvCacheState * state, uint32_t stream, int64_t n_kv, int64_t last) {
        const uint32_t capacity = state->geometry.capacity;
        if (capacity < n_kv || stream >= state->geometry.stream_count ||
                state->valid_rows.size() < static_cast<size_t>(capacity) * state->geometry.stream_count) {
            return false;
        }
        if (state->valid_prefix.size() != state->geometry.stream_count) {
            state->valid_prefix.assign(state->geometry.stream_count, 0);
        }
        uint32_t & prefix = state->valid_prefix[stream];
        const uint32_t base = ggml_metalium_kv_row(stream, 0, capacity);
        while (prefix < capacity && state->valid_rows[base + prefix]) {
            ++prefix;
        }
        if (static_cast<int64_t>(prefix) <= last && written_rows.empty()) {
            for (const kv_writer & writer : writers) {
                for (size_t token = 0; token < writer.input->positions.size(); ++token) {
                    written_rows.emplace_back(reinterpret_cast<uintptr_t>(writer.state), ggml_metalium_kv_row(
                        writer.input->streams[token], writer.input->positions[token], writer.state->geometry.capacity));
                }
            }
            std::sort(written_rows.begin(), written_rows.end());
        }
        for (int64_t row = prefix; row <= last; ++row) {
            const uint32_t cell = base + static_cast<uint32_t>(row);
            const std::pair<uintptr_t, uint32_t> key{reinterpret_cast<uintptr_t>(state), cell};
            if (!state->valid_rows[cell] && !std::binary_search(written_rows.begin(), written_rows.end(), key)) {
                return false;
            }
        }
        return true;
    };
    for (const MetaliumKvGraphPlan::attention_node & attention : plan.attention_nodes) {
        const ggml_tensor * node = cgraph->nodes[attention.node];
        std::shared_ptr<MetaliumKvCacheState> k_state = metalium_kv_state(node->src[1]);
        std::shared_ptr<MetaliumKvCacheState> v_state = metalium_kv_state(node->src[2]);
        ggml_metalium_attention_signature sig = attention.signature;
        // Only a Metalium buffer creates root state, so its presence is the residency the route reads. A window program that
        // does not fit L1 takes the explicit-mask lowering.
        sig.k_device_kv = k_state != nullptr;
        sig.v_device_kv = v_state != nullptr;
        sig.device = device;
        if (sig.kv_rows && ggml_metalium_attention_route_for(sig, switches) == ggml_metalium_attention_route::rows) {
            // A one-token list of rows [0, n) is proven as the node without the rows on the causal kernel; any other pass over
            // rows is decided here, and a dense one the kernel does not take goes paged after the loop.
            const ggml_metalium_attention_signature dense_sig = ggml_metalium_rows_dense_signature(sig);
            const bool kernel = ggml_metalium_attention_route_for(dense_sig, switches) == ggml_metalium_attention_route::decode_causal;
            bool dense = false;
            if (const enum ggml_status status = prove_rows(node, sig, writers, mesh, rows_made, !kernel, dense);
                    status != GGML_STATUS_SUCCESS) {
                return status;
            }
            if (!dense) {
                continue;
            }
            rows_dense.push_back({node, sig});
            sig = dense_sig;
        }
        // Prefill nodes are never proven.
        const ggml_metalium_attention_route route = ggml_metalium_attention_route_for(sig, switches);
        if (route == ggml_metalium_attention_route::cpu) {
            // supports_op judged the node on its own operands; conflicting uses of a root elsewhere left it plain memory.
            metalium_log(GGML_LOG_LEVEL_ERROR, "Metalium attention '{}' refused: no device route over the caches as the graph holds them", node->name);
            return GGML_STATUS_FAILED;
        }
        if (route != ggml_metalium_attention_route::decode_causal) {
            continue;
        }
        const uint32_t streams = sig.streams;
        const uint32_t first_stream = sig.kv_stream_start;
        const bool several_streams = sig.kv_stream_count > 1;

        // Bound under the current allocation epoch, by this split or an earlier one.
        const MetaliumKvPositionInput * k_writer = metalium_kv_bound_writer(k_state.get());
        const MetaliumKvPositionInput * v_writer = metalium_kv_bound_writer(v_state.get());
        const ggml_tensor * mask = node->src[3];
        auto * mask_meta = static_cast<ggml_tensor_extra_metalium *>(mask->extra);
        const int64_t n_kv = mask->ne[0];
        // Filled by one full set_tensor into the mask marked at buffer_init_tensor; a view, a device-computed or a partially
        // written mask has none.
        const bool shadow_present = mask_meta != nullptr &&
            mask_meta->attention_mask_shadow.size() == static_cast<size_t>(n_kv) * streams;
        static const std::vector<float> no_shadow;
        const std::vector<float> & shadow = shadow_present ? mask_meta->attention_mask_shadow : no_shadow;
        // The K writer's row in the stream of mask row b, -1 when it writes none there.
        const auto written = [&](uint32_t b) -> int64_t {
            return k_writer != nullptr && b < k_writer->streams.size() && k_writer->streams[b] == first_stream + b
                ? k_writer->positions[b] : -1;
        };
        // The causal kernel attends up to the position it reads on the device, so only a run the writers end that does not
        // wrap takes it; a wrapped window takes the static call, and a run the writers do not end takes the explicit-mask
        // lowering.
        auto known = std::find_if(analyses.begin(), analyses.end(), [&](const mask_analysis & a) { return a.mask == mask; });
        if (shadow_present && known == analyses.end()) {
            mask_analysis a{mask, {}, {}, std::vector<const char *>(streams, nullptr)};
            a.run.resize(streams);
            a.visible.resize(streams);
            const int64_t row_ne[GGML_MAX_DIMS] = {n_kv, 1, 1, 1};
            for (uint32_t b = 0; b < streams; ++b) {
                a.run[b] = ggml_metalium_decode_mask_run(shadow.data() + b * n_kv, n_kv);
                const std::vector<float> values(shadow.begin() + b * n_kv, shadow.begin() + (b + 1) * n_kv);
                a.visible[b] = ggml_metalium_analyze_explicit_decode_mask(values, row_ne, &a.reason[b]);
            }
            known = analyses.insert(analyses.end(), std::move(a));
        }
        // Read only with the shadow present: mask row b's run where the writers end it, wrapping or not.
        const auto ended = [&](uint32_t b) { return ggml_metalium_decode_run_ending(known->run[b], written(b), n_kv); };
        const auto kernel_set = [&](uint32_t b) -> std::optional<ggml_metalium_decode_run> {
            const std::optional<ggml_metalium_decode_run> run = ended(b);
            return run.has_value() && run->first <= run->last ? run : std::nullopt;
        };
        const auto row_summary = [&](uint32_t b, const char ** reason) {
            if (reason != nullptr) {
                *reason = known->reason[b];
            }
            return known->visible[b];
        };
        // Every row summarised and both roots populated through its last visible row: no visible row is a hole.
        const auto rows_populated = [&]() {
            for (uint32_t b = 0; b < streams; ++b) {
                const std::optional<ggml_metalium_explicit_decode_mask_summary> & visible = known->visible[b];
                if (!visible.has_value() || !populated_through(k_state.get(), first_stream + b, n_kv, visible->last_visible) ||
                        !populated_through(v_state.get(), first_stream + b, n_kv, visible->last_visible)) {
                    return false;
                }
            }
            return true;
        };

        // The explicit-mask lowering presents each stream's n_kv rows to sdpa_decode in k chunks; the causal route only checked
        // the capacity, so a node falling through is checked here.
        const ggml_metalium_decode_mask_reject geometry = ggml_metalium_explicit_decode_geometry_reject(
            sig.kv_head_dim, sig.q_heads, sig.kv_heads, sig.q_tokens, n_kv);

        // The prefill SDPA over the device copy of the mask: correct for any mask values.
        const bool device_mask = mask_meta != nullptr &&
            ggml_metalium_attention_route_for(sig, switches, nullptr, /*mask_path=*/true) == ggml_metalium_attention_route::prefill;
        if (!shadow_present && device_mask) {
            mask_meta->decode_pass = ggml_metalium_decode_pass::device_mask;
            continue;
        }
        if (!shadow_present && mask_meta != nullptr) {
            // No host values before the pass (op the follow does not take, or uploaded in parts) and no prefill lowering: the node
            // reads its mask back when it runs and takes the explicit-mask lowering, or the CPU. The causal kernel is never taken
            // without values.
            bool covered = k_writer != nullptr && k_writer->streams.size() == streams;
            for (uint32_t b = 0; covered && b < streams; ++b) {
                covered = written(b) >= 0;
            }
            const char * host = nullptr;
            if (k_writer == nullptr || v_writer == nullptr) {
                host = "the root has no one-token writer in this graph";
            } else if (k_writer->positions != v_writer->positions || k_writer->streams != v_writer->streams) {
                host = "the K and V writers disagree on the position";
            } else if (!covered) {
                host = "a stream of the node has no row written in this graph";
            } else if (sig.v_prefix_of_k) {
                host = "the MLA decode op runs causal only: the mask values are not known on the host";
            } else if (geometry != ggml_metalium_decode_mask_reject::NONE) {
                host = ggml_metalium_decode_mask_reject_name(geometry);
            } else if (node->src[4] != nullptr &&
                       !ggml_metalium_decode_window_on(switches.decode_window, ggml_metalium_facts_admission(device))) {
                host = "attention sinks on the explicit-mask lowering require GGML_METALIUM_DECODE_WINDOW";
            }
            if (host == nullptr && several_streams) {
                ggml_metalium_decode_explicit_streams_admitted(switches.decode_explicit_streams,
                    ggml_metalium_facts_admission(device), &host);
            }
            mask_meta->decode_pass = host != nullptr ? ggml_metalium_decode_pass::host : ggml_metalium_decode_pass::explicit_mask;
            mask_meta->decode_window = 0;
            mask_meta->decode_host_reason = host;
            mask_meta->decode_host_stream = -1;
            mask_meta->decode_mask_readback = true;
            metalium_log_once(fmt::format("decode attention: the values of mask '{}' ({}) are not known on the host before "
                "the pass; the node reads them back and runs the explicit-mask lowering or the CPU", mask->name, ggml_op_desc(mask)));
            continue;
        }

        const char * refusal = nullptr;
        const char * host = nullptr;
        const char * role = "K";
        int64_t hole = -1;
        uint32_t row = 0;  // the mask row the verdict names
        bool causal = false;
        bool wrapped = false;  // the static call takes a window wrapped around the cache
        uint32_t window = 0;  // the sliding window of the causal kernel or the static call
        bool row_verdict = false;  // a host verdict about mask row `row`, not about the writers
        if (!shadow_present) {
            refusal = "the mask values were not captured at upload";
        } else if (!rows_populated()) {
            // A row is populated by an earlier write or a writer of this graph; every visible row needs data.
            auto populated_rows = [&](const MetaliumKvCacheState * state) {
                std::vector<bool> rows = state->valid_rows;
                for (const kv_writer & writer : writers) {
                    if (writer.state != state) {
                        continue;
                    }
                    for (size_t token = 0; token < writer.input->positions.size(); ++token) {
                        rows[ggml_metalium_kv_row(writer.input->streams[token], writer.input->positions[token],
                            state->geometry.capacity)] = true;
                    }
                }
                return rows;
            };
            const std::vector<bool> k_rows = populated_rows(k_state.get());
            const std::vector<bool> v_rows = populated_rows(v_state.get());
            for (uint32_t b = 0; b < streams && hole < 0; ++b) {
                const float * values = shadow.data() + b * n_kv;
                for (int64_t j = 0; j < n_kv && hole < 0; ++j) {
                    const uint32_t cell = ggml_metalium_kv_row(first_stream + b, static_cast<uint32_t>(j), k_state->geometry.capacity);
                    if (!(std::isinf(values[j]) && std::signbit(values[j])) && (!k_rows[cell] || !v_rows[cell])) {
                        hole = j;
                        row = b;
                        role = k_rows[cell] ? "V" : "K";
                    }
                }
            }
            if (hole >= 0) {
                refusal = "a visible row is not populated";
            }
        }
        if (refusal == nullptr) {
            bool covered = k_writer != nullptr && k_writer->streams.size() == streams;
            for (uint32_t b = 0; covered && b < streams; ++b) {
                covered = written(b) >= 0;
            }
            if (k_writer == nullptr || v_writer == nullptr) {
                role = k_writer == nullptr ? "K" : "V";
                host = "the root has no one-token writer in this graph";
            } else if (k_writer->positions != v_writer->positions || k_writer->streams != v_writer->streams) {
                host = "the K and V writers disagree on the position";
            } else if (!covered) {
                host = "a stream of the node has no row written in this graph";
            } else {
                while (row < streams && kernel_set(row).has_value()) {
                    ++row;
                }
                if (row == streams) {
                    std::vector<ggml_metalium_decode_run> runs;
                    for (uint32_t b = 0; b < streams; ++b) {
                        runs.push_back(*kernel_set(b));
                    }
                    const std::optional<uint32_t> shown = ggml_metalium_decode_window_of(runs, n_kv);
                    causal = shown == 0u || (shown.has_value() &&
                        ggml_metalium_decode_window_on(switches.decode_window, ggml_metalium_facts_admission(device)) &&
                        ggml_metalium_causal_program_fits(sig, /*window=*/true));
                    window = causal ? *shown : 0;
                    // Off the kernel, the verdicts below name the first row that starts past row 0.
                    row = 0;
                    while (!causal && runs[row].first == 0) {
                        ++row;
                    }
                } else {
                    // A window wrapped around the cache: every row a run the writers end, one wrapping past the last row, the runs showing
                    // one W. The static call presents every row of the cache, so its geometry is the capacity's; MLA is causal only.
                    std::vector<ggml_metalium_decode_run> runs;
                    bool wraps = false;
                    for (uint32_t b = 0; b < streams && ended(b).has_value(); ++b) {
                        runs.push_back(*ended(b));
                        wraps = wraps || runs.back().first > runs.back().last;
                    }
                    const uint32_t capacity = k_state->geometry.capacity;
                    const std::optional<uint32_t> shown =
                        runs.size() == streams && wraps ? ggml_metalium_decode_window_of(runs, n_kv) : std::nullopt;
                    wrapped = shown.has_value() && !sig.v_prefix_of_k && n_kv <= capacity &&
                        ggml_metalium_decode_window_on(switches.decode_window, ggml_metalium_facts_admission(device)) &&
                        ggml_metalium_explicit_decode_geometry_reject(sig.kv_head_dim, sig.q_heads, sig.kv_heads, 1, capacity) ==
                            ggml_metalium_decode_mask_reject::NONE;
                    window = wrapped ? *shown : 0;
                }
            }
            if (host == nullptr && !causal && !wrapped) {
                // `row` is where the node leaves the causal kernel; a rule about the node names that row. The explicit-mask lowering
                // runs every stream, so every row must be one it takes; a rule about a row names the first row that breaks it.
                row_verdict = true;
                for (uint32_t b = 0; host == nullptr && b < streams; ++b) {
                    const char * analysis = nullptr;
                    const int64_t position = written(b);
                    if (!row_summary(b, &analysis).has_value()) {
                        host = analysis;
                        row = b;
                    } else if (position >= n_kv || shadow[b * n_kv + position] != 0.0f) {
                        host = "the mask hides the row the writers fill";
                        row = b;
                    }
                }
                if (host == nullptr) {
                    if (sig.v_prefix_of_k) {
                        host = "the MLA decode op runs causal only: the mask is not the set the kernel attends from the written row";
                    } else if (geometry != ggml_metalium_decode_mask_reject::NONE) {
                        host = ggml_metalium_decode_mask_reject_name(geometry);
                    } else if (node->src[4] != nullptr &&
                               !ggml_metalium_decode_window_on(switches.decode_window, ggml_metalium_facts_admission(device))) {
                        host = "attention sinks on the explicit-mask lowering require GGML_METALIUM_DECODE_WINDOW";
                    }
                }
                // Over several streams the lowering is the decode_explicit_streams path, asked last so it is marked taken only for a
                // pass that runs it. When refused, `host` names the switch or the device verdict.
                if (host == nullptr && several_streams) {
                    ggml_metalium_decode_explicit_streams_admitted(switches.decode_explicit_streams,
                        ggml_metalium_facts_admission(device), &host);
                }
            }
        }
        if (refusal != nullptr) {
            const std::optional<ggml_metalium_decode_run> run = shadow_present ? ended(row) : std::nullopt;
            const std::optional<ggml_metalium_explicit_decode_mask_summary> visible =
                shadow_present ? row_summary(row, nullptr) : std::nullopt;
            metalium_log(GGML_LOG_LEVEL_ERROR,
                "Metalium decode attention refused: {} (role {}, mode {}, P={}, writer={}, k_binding={}, v_binding={}, epoch={}, n_kv={}, visible={}, first_hole={}{})",
                refusal,
                role,
                !run.has_value() ? "explicit" : run->first > run->last ? "wrapped_window" : run->first > 0 ? "causal_window" : "plain_causal",
                run.has_value() ? run->last : -1,
                written(row),
                metalium_kv_binding_state(k_state.get()),
                metalium_kv_binding_state(v_state.get()),
                g_kv_allocation_epoch,
                n_kv,
                visible.has_value() ? static_cast<int64_t>(visible->visible_count) : -1,
                hole,
                several_streams ? fmt::format(", stream={}", first_stream + row) : std::string());
            return GGML_STATUS_FAILED;
        }
        if (host != nullptr && device_mask && mask->op != GGML_OP_NONE) {
            // A computed mask (a KV-shared layer's mask gathered to the output rows) runs on the device over the computed mask
            // rather than on the CPU.
            mask_meta->decode_pass = ggml_metalium_decode_pass::device_mask;
            continue;
        }
        mask_meta->decode_pass = host != nullptr ? ggml_metalium_decode_pass::host
            : causal ? ggml_metalium_decode_pass::causal
            : wrapped ? ggml_metalium_decode_pass::explicit_static
            : ggml_metalium_decode_pass::explicit_mask;
        mask_meta->decode_window = host == nullptr && (causal || wrapped) ? window : 0;
        mask_meta->decode_host_reason = host;
        mask_meta->decode_host_stream = host != nullptr && row_verdict ? static_cast<int32_t>(first_stream + row) : -1;
    }
    // A node over rows [0, n) runs without the rows only on the causal kernel (traced); otherwise the paged call runs.
    for (const auto & [node, sig] : rows_dense) {
        const auto * mask_meta = static_cast<const ggml_tensor_extra_metalium *>(node->src[3]->extra);
        if (mask_meta->decode_pass == ggml_metalium_decode_pass::causal) {
            continue;
        }
        bool dense = false;
        if (const enum ggml_status status = prove_rows(node, sig, writers, mesh, rows_made, /*paged=*/true, dense);
                status != GGML_STATUS_SUCCESS) {
            return status;
        }
    }

    return GGML_STATUS_SUCCESS;
}

} // namespace

enum ggml_status metalium_kv_prepare_graph(
        const ggml_cgraph * cgraph,
        const ggml_metalium_attention_switches & switches,
        const ggml_metalium_device_facts & device,
        tt::tt_metal::distributed::MeshDevice * mesh,
        const MetaliumKvGraphPlan * kept) {
    std::optional<MetaliumKvGraphPlan> taken;
    if (kept == nullptr) {
        taken = metalium_kv_graph_plan(cgraph);
    }
    const MetaliumKvGraphPlan & plan = kept != nullptr ? *kept : *taken;
    std::vector<kv_writer> writers;
    writers.reserve(plan.writers.size());
    if (const enum ggml_status bound = bind_writers(cgraph, plan, mesh, writers); bound != GGML_STATUS_SUCCESS) {
        return bound;
    }
    metalium_host_step("kv_bind");
    place_head_tensors(cgraph, plan);
    metalium_host_step("kv_heads");
    pair_writers(cgraph, writers, device);
    metalium_host_step("kv_pair");
    if (const enum ggml_status proven = prove_attention(cgraph, plan, writers, switches, device, mesh); proven != GGML_STATUS_SUCCESS) {
        return proven;
    }
    metalium_host_step("kv_prove");
    for (const kv_writer & writer : writers) {
        for (size_t token = 0; token < writer.input->positions.size(); ++token) {
            const uint32_t row = ggml_metalium_kv_row(writer.input->streams[token], writer.input->positions[token],
                writer.state->geometry.capacity);
            writer.state->valid_rows[row] = true;
        }
        ++writer.state->update_count;
    }
    return GGML_STATUS_SUCCESS;
}

void metalium_kv_finish_graph(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_SET_ROWS || node->extra == nullptr) {
            continue;
        }
        const auto * fused = static_cast<const ggml_tensor_extra_metalium *>(node->extra)->kv_fused.get();
        GGML_ASSERT((fused == nullptr || fused->first_update == nullptr) &&
            "a paired KV write left its update parked: the issuing node did not run in this split");
    }
}

void metalium_kv_fail_graph(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_SET_ROWS || node->extra == nullptr) {
            continue;
        }
        if (MetaliumKvFusedWrite * fused = static_cast<const ggml_tensor_extra_metalium *>(node->extra)->kv_fused.get()) {
            fused->first_update.reset();
        }
    }
}

const char * metalium_kv_trace_exclusion_reason(const ggml_cgraph * cgraph, const MetaliumKvGraphPlan & plan) {
    for (const MetaliumKvGraphPlan::writer & writer : plan.writers) {
        const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(cgraph->nodes[writer.node]->extra);
        // The quantized writer reads its rows from a device page the pass rewrites in place.
        const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(cgraph->nodes[writer.node]);
        if (writer.update.tokens != 1 && (meta == nullptr || meta->kv_fused == nullptr) && (state == nullptr || state->records == nullptr)) {
            return "a multi-token K/V write on the per-token writer";
        }
    }
    for (const MetaliumKvGraphPlan::attention_node & attention : plan.attention_nodes) {
        const ggml_tensor * mask = cgraph->nodes[attention.node]->src[3];
        if (mask == nullptr || mask->extra == nullptr) {
            continue;
        }
        const auto * mask_meta = static_cast<const ggml_tensor_extra_metalium *>(mask->extra);
        const ggml_metalium_decode_pass pass = mask_meta->decode_pass;
        if (mask_meta->rows_pass == ggml_metalium_rows_pass::dense_mask) {
            return "a prompt attention over K/V rows under a mask laid out on the host";
        }
        if (mask_meta->rows_pass != ggml_metalium_rows_pass::paged && mask_meta->rows_pass != ggml_metalium_rows_pass::run &&
                (pass == ggml_metalium_decode_pass::explicit_mask || pass == ggml_metalium_decode_pass::host)) {
            return "an explicit-mask or host decode attention pass";
        }
    }
    return nullptr;
}

std::vector<ggml_metalium_decode_lowering> metalium_kv_decode_lowerings(const ggml_cgraph * cgraph, const MetaliumKvGraphPlan & plan) {
    std::vector<ggml_metalium_decode_lowering> lowerings;
    lowerings.reserve(plan.attention_nodes.size());
    for (const MetaliumKvGraphPlan::attention_node & attention : plan.attention_nodes) {
        const ggml_tensor * mask = cgraph->nodes[attention.node]->src[3];
        const auto * mask_meta = mask != nullptr ? static_cast<const ggml_tensor_extra_metalium *>(mask->extra) : nullptr;
        lowerings.push_back(mask_meta != nullptr
            ? ggml_metalium_decode_lowering{mask_meta->decode_pass, mask_meta->decode_window, mask_meta->rows_pass, mask_meta->rows_param}
            : ggml_metalium_decode_lowering{});
    }
    return lowerings;
}

namespace {

// A write into a Q8_0 / Q4_0 root: its source rows as [1, 1, T, width] tiles in DRAM, quantized on the device. Under
// `rotation` (llama's attention rotation the source went through, kvq_rotated_write) the rows are rotated here from the
// rotation's input.
void quant_write(ggml_backend_metalium_context * ctx, ggml_tensor * node, const ggml_metalium_kv_update & update,
        MetaliumKvCacheState & state, const MetaliumKvPositionInput & input, const ggml_tensor * rotation) {
    GGML_ASSERT(input.all_rows != nullptr && input.positions.size() == update.tokens && state.owning_device == ctx->device);
    const uint32_t width = quant_width(state);
    const ttnn::Shape shape({1, 1, update.tokens, width});
    const ggml_tensor * source = node->src[0];
    if (rotation != nullptr) {
        // the rotation's input in ggml's order: the innermost tensor under its reshapes
        source = rotation->src[1];
        while (source->op == GGML_OP_RESHAPE) {
            source = source->src[0];
        }
    }
    ttnn::Tensor rows = *realize_ggml_view(source);
    if (rotation != nullptr && update.tokens == 1) {
        // one token: rotated and quantized in one program from the source's rows or head rows
        ttnn::Tensor rot = *realize_ggml_view(rotation->src[0]);
        const uint32_t n = static_cast<uint32_t>(rotation->src[0]->ne[0]);
        const auto & src_shape = rows.logical_shape();
        const bool form = src_shape.rank() == 4 && src_shape[0] == 1 && src_shape[1] == 1 &&
            ((src_shape[2] == 1 && src_shape[3] == width) || (src_shape[3] == n && src_shape[2] * n == width && src_shape[2] <= 32));
        if (!form || rows.layout() != tt::tt_metal::Layout::TILE || !rows.memory_config().is_dram() || rows.is_sharded()) {
            rows = ttnn::to_memory_config(ttnn::reshape(rows, shape), ttnn::DRAM_MEMORY_CONFIG);
        }
        if (rows.dtype() != tt::tt_metal::DataType::BFLOAT16 && rows.dtype() != tt::tt_metal::DataType::FLOAT32) {
            rows = ttnn::typecast(rows, tt::tt_metal::DataType::FLOAT32);
        }
        const ttnn::DeviceComputeKernelConfig config = make_matmul_compute_kernel_config(ctx->device, rot.dtype(),
            rotation->src[0], false, ggml_metalium_matmul_requested_prec(rotation));
        if (rot.dtype() != rows.dtype()) {
            rot = ttnn::typecast(rot, rows.dtype());
        }
        ttggml::kvq_rotate_write(rows, rot, *input.all_rows, *state.records, state.type, width, quant_rows(state),
            config.math_fidelity, config.fp32_dest_acc_en);
        if (metalium_kv_trace_enabled()) {
            metalium_log(GGML_LOG_LEVEL_INFO,
                "METALIUM_KV update layout=1 tokens=1 op=kvq_rotate_write type={} source={} {} rotation={} fidelity={} fp32_acc={} address={}",
                ggml_type_name(state.type), rows.logical_shape(), rows.dtype(), rot.dtype(), config.math_fidelity,
                config.fp32_dest_acc_en, state.records->buffer()->address());
        }
        return;
    }
    if (rows.logical_shape() != shape) {
        rows = ttnn::reshape(rows, shape);
    }
    if (rows.dtype() != tt::tt_metal::DataType::BFLOAT16 && rows.dtype() != tt::tt_metal::DataType::FLOAT32) {
        rows = ttnn::typecast(rows, tt::tt_metal::DataType::FLOAT32);
    }
    rows = ttggml::tile_rows_scatter_operand(rows);
    if (rotation != nullptr) {
        rows = metalium_rotate_rows(ctx, rows, rotation);
    }
    ttggml::kv_quant_write(rows, *input.all_rows, *state.records, state.type, width, quant_rows(state));
    if (metalium_kv_trace_enabled()) {
        metalium_log(GGML_LOG_LEVEL_INFO, "METALIUM_KV update layout=1 tokens={} op=kv_quant_write type={} rotated={} address={}",
            update.tokens, ggml_type_name(state.type), rotation != nullptr, state.records->buffer()->address());
    }
}

} // namespace

bool metalium_execute_kv_rotated_update(ggml_backend_metalium_context * ctx, ggml_tensor * node, const ggml_tensor * rotation) {
    ggml_metalium_kv_update update{};
    const std::shared_ptr<MetaliumKvCacheState> state = ctx != nullptr && metalium_kv_update_of(node, &update) ? metalium_kv_state(node) : nullptr;
    const auto * index_meta = state != nullptr ? static_cast<const ggml_tensor_extra_metalium *>(node->src[1]->extra) : nullptr;
    GGML_ASSERT(state != nullptr && state->records != nullptr && index_meta != nullptr && index_meta->kv_position != nullptr &&
        "metalium: a rotated K/V write goes into a Q8_0 / Q4_0 root");
    quant_write(ctx, node, update, *state, *index_meta->kv_position, rotation);
    static_cast<ggml_tensor_extra_metalium *>(node->extra)->tensor.reset();
    return true;
}

bool metalium_execute_kv_update(ggml_backend_metalium_context * ctx, ggml_tensor * node) {
    ggml_metalium_kv_update update{};
    if (ctx == nullptr || ctx->device == nullptr || !metalium_kv_update_of(node, &update)) {
        return false;
    }
    // the ids were decoded and a decode writer bound by metalium_kv_prepare_graph
    const std::shared_ptr<MetaliumKvCacheState> state_handle = metalium_kv_state(node);
    auto * node_meta = static_cast<ggml_tensor_extra_metalium *>(node->extra);
    const auto * index_meta = static_cast<const ggml_tensor_extra_metalium *>(node->src[1]->extra);
    GGML_ASSERT(node_meta != nullptr && index_meta != nullptr && index_meta->kv_position != nullptr &&
        (state_handle->cache != nullptr || state_handle->records != nullptr));
    MetaliumKvCacheState & state = *state_handle;
    const MetaliumKvPositionInput & input = *index_meta->kv_position;
    if (state.records != nullptr) {
        quant_write(ctx, node, update, state, input, nullptr);
        node_meta->tensor.reset();
        return true;
    }
    const ggml_metalium_kv_writer_plan & plan = input.writer;
    const ggml_metalium_kv_root_geometry & root = update.root;
    const ggml_metalium_kv_writer_geometry geometry =
        ggml_metalium_kv_writer_geometry_for(root.head_dim, root.head_count, root.stream_count);
    GGML_ASSERT(input.positions.size() == update.tokens && plan.users == geometry.users && input.tensor != nullptr &&
        state.owning_device == ctx->device && (plan.steps != 1 || state.decode_position == index_meta->kv_position));
    const auto grid = ctx->device->compute_with_storage_grid_size();
    // The paired writer takes a one-stream head tensor head-major where the attn_heads_kv path does.
    const char * heads_kv_refusal = nullptr;
    const bool head_major_ok = node_meta->kv_fused != nullptr && input.stream_count == 1 &&
        ggml_metalium_attn_heads_kv_admits(metalium_attn_heads_kv_switch(), ctx->dev_ctx->admission, &heads_kv_refusal);
    canonical_update_result canonical_result = cache_typed_update(node, update, input, geometry, grid.x, grid.y, state, head_major_ok);
    if (canonical_result.head_major) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::attn_heads_kv);
    }
    if (root.stream_count != 1 || geometry.head_groups != 1 || root.head_dim % 32 != 0) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::kv_general);
    }
    if (node_meta->kv_fused != nullptr) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::kv_fused_default);
    }
    const uint32_t address = state.cache->buffer()->address();
    const uint32_t token_count = update.tokens;
    if (node_meta->kv_fused != nullptr) {
        // The fused pair writer: the first node parks its typed update, the second packs both and issues one
        // indexed_fused_update_cache call per chunk of GGML_METALIUM_KV_FUSED_CHUNK_ROWS rows over both caches
        // ([streams, heads, capacity, head_dim]). The update is [1, T, heads, head_dim] in source order, the order of the index
        // pages.
        MetaliumKvFusedWrite & fused = *node_meta->kv_fused;
        GGML_ASSERT((node == fused.first || node == fused.second) && fused.rows == token_count &&
            input.rows.size() == fused.chunks);
        // A head-major update (attn_heads_kv) stays [1, heads, T, head_dim], the packed input's order.
        const ttnn::Shape row_shape({1, token_count, root.head_count, root.head_dim});
        const bool rows_head_major = canonical_result.head_major;
        ttnn::Tensor rows = rows_head_major || canonical_result.tensor.logical_shape() == row_shape
            ? std::move(canonical_result.tensor)
            : ttnn::reshape(canonical_result.tensor, row_shape, ttnn::DRAM_MEMORY_CONFIG);
        if (node == fused.first) {
            fused.first_update = std::make_shared<ttnn::Tensor>(std::move(rows));
            fused.first_source = canonical_result.source;
            fused.first_head_major = rows_head_major;
        } else {
            const std::shared_ptr<MetaliumKvCacheState> first_state = metalium_kv_state(fused.first);
            const auto * first_index = static_cast<const ggml_tensor_extra_metalium *>(fused.first->src[1]->extra);
            GGML_ASSERT(first_state != nullptr && fused.first_update != nullptr && first_index != nullptr &&
                first_index->kv_position != nullptr);
            const ttnn::Tensor & first_cache = *first_state->cache;
            const uint32_t first_address = first_cache.buffer()->address();
            const MetaliumKvPositionInput & first_input = *first_index->kv_position;
            // The op asks the first cache's TensorTopology label of the second cache and both updates. A tensor placed alike under
            // another label takes the first cache's; where one places its tensor otherwise, both writes take the per-token writer.
            // A pair split by head (GGML_METALIUM_TP) holds each chip's heads whatever the labels say: the updates take the first
            // cache's label and the index pages stay replicated over the mesh.
            const bool by_head = state.placement != ggml_metalium_split_state{} && first_state->placement == state.placement;
            if (by_head) {
                // A re-placed cache carries its upload's split dim (2), not the heads dim; both caches hold each chip's heads, so both
                // take the heads dim's label.
                for (MetaliumKvCacheState * held : {first_state.get(), &state}) {
                    const tt::tt_metal::TensorTopology & topology = held->cache->tensor_topology();
                    ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement> placements = topology.placements();
                    bool moved = false;
                    for (auto & placement : placements) {
                        auto * shard = std::get_if<tt::tt_metal::distributed::MeshMapperConfig::Shard>(&placement);
                        if (shard != nullptr && shard->dim != 1 && shard->dim != 3) {
                            shard->dim = 1;
                            moved = true;
                        }
                    }
                    if (moved) {
                        held->cache->update_tensor_topology(
                            tt::tt_metal::TensorTopology(topology.distribution_shape(), placements, topology.mesh_coords()));
                    }
                }
            }
            const tt::tt_metal::TensorTopology label = first_cache.tensor_topology();
            const bool label_replicated = std::all_of(label.placements().begin(), label.placements().end(), [](const auto & p) {
                return std::holds_alternative<tt::tt_metal::distributed::MeshMapperConfig::Replicate>(p);
            });
            const bool label_heads = std::all_of(label.placements().begin(), label.placements().end(), [](const auto & p) {
                const auto * shard = std::get_if<tt::tt_metal::distributed::MeshMapperConfig::Shard>(&p);
                return shard == nullptr || shard->dim == 1 || shard->dim == 3;
            });
            bool placed = same_placement(state.cache->tensor_topology(), label) && (by_head
                ? label_heads
                : same_placement(fused.first_update->tensor_topology(), label) && same_placement(rows.tensor_topology(), label));
            for (const std::shared_ptr<ttnn::Tensor> & index : input.rows) {
                const tt::tt_metal::TensorTopology & pages = index->tensor_topology();
                placed = placed && (by_head
                    ? std::all_of(pages.placements().begin(), pages.placements().end(), [](const auto & p) {
                          return std::holds_alternative<tt::tt_metal::distributed::MeshMapperConfig::Replicate>(p);
                      }) && (label_replicated || pages.distribution_shape() == label.distribution_shape()) &&
                      pages.mesh_coords() == label.mesh_coords()
                    : same_placement(pages, label));
            }
            if (!placed) {
                metalium_log_once(fmt::format(
                    "kv cache update: a K/V pair of {} rows places its caches, updates or index pages otherwise than "
                    "its first cache's mesh topology; both writes take the per-token writer", token_count));
                const ttnn::Shape canonical_shape({input.stream_count, token_count / input.stream_count, root.head_count, root.head_dim});
                const auto token_major = [](const ttnn::Tensor & update, bool head_major) {
                    return head_major ? ttnn::transpose(update, 1, 2) : update;
                };
                // Device-read positions: a captured pass replays the index pages it rewrites.
                write_steps(*first_state, ttnn::reshape(token_major(*fused.first_update, fused.first_head_major), canonical_shape),
                    first_input, false, grid, fused.first_source);
                write_steps(state, ttnn::reshape(token_major(rows, rows_head_major), canonical_shape), input, false, grid,
                    canonical_result.source);
            } else {
                const auto take_label = [&](ttnn::Tensor & tensor) {
                    if (tensor.tensor_topology() != label) {
                        tensor.update_tensor_topology(label);
                    }
                };
                take_label(*state.cache);
                for (uint32_t chunk = 0; chunk < fused.chunks; ++chunk) {
                    const uint32_t begin = chunk * fused.chunk_rows;
                    const uint32_t end = std::min(token_count, begin + fused.chunk_rows);
                    // The op's packed input [1, heads, rows, head_dim] BF16 TILE: the chunk's rows cut on dim 1 (a batch dim of the tiled
                    // pages, so no tile alignment), tiled, then heads and rows swapped. The transpose is this call's own tensor, so it
                    // takes the label. A head-major update is that input already, cut on dim 2 (256-row chunks start on a tile row).
                    const auto packed = [&](const ttnn::Tensor & whole, bool head_major) {
                        if (head_major) {
                            ttnn::Tensor part = fused.chunks == 1
                                ? whole
                                : ttnn::slice(
                                    whole,
                                    ttsl::SmallVector<uint32_t>{0, 0, begin, 0},
                                    ttsl::SmallVector<uint32_t>{1, root.head_count, end, root.head_dim},
                                    ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
                            take_label(part);
                            return part;
                        }
                        ttnn::Tensor part = fused.chunks == 1
                            ? whole
                            : ttnn::slice(
                                whole,
                                ttsl::SmallVector<uint32_t>{0, begin, 0, 0},
                                ttsl::SmallVector<uint32_t>{1, end, root.head_count, root.head_dim},
                                ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
                        if (part.layout() != tt::tt_metal::Layout::TILE) {
                            part = ttnn::tilize_with_zero_padding(part);
                        }
                        ttnn::Tensor result = ttnn::transpose(part, 1, 2);
                        take_label(result);
                        return result;
                    };
                    ttnn::Tensor & index = *input.rows[chunk];
                    GGML_ASSERT(index.logical_shape() == ttnn::Shape({1, end - begin}));
                    if (!by_head || label_replicated) {
                        take_label(index);
                    }
                    const ttnn::Tensor first_rows = packed(*fused.first_update, fused.first_head_major);
                    const ttnn::Tensor second_rows = packed(rows, rows_head_major);
                    // The kv_pair_write path (one call over all rows) where its program takes these operands; the reference op
                    // otherwise, which reads an index page of any of these lengths whole as well.
                    if (fused.chunk_rows > GGML_METALIUM_KV_FUSED_CHUNK_ROWS &&
                        ttggml::kv_pair_write_refusal(first_cache, first_rows, *state.cache, second_rows, index) == nullptr) {
                        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::kv_pair_write);
                        ttggml::kv_pair_write(first_cache, first_rows, *state.cache, second_rows, index);
                    } else {
                        // The reference op takes at most GGML_METALIUM_KV_FUSED_CHUNK_ROWS rows a call: a longer call's rows
                        // and index page are cut on tile-row boundaries.
                        const uint32_t call_rows = end - begin;
                        for (uint32_t at = 0; at < call_rows; at += GGML_METALIUM_KV_FUSED_CHUNK_ROWS) {
                            const uint32_t stop = std::min(call_rows, at + GGML_METALIUM_KV_FUSED_CHUNK_ROWS);
                            const bool whole = at == 0 && stop == call_rows;
                            const auto cut = [&](const ttnn::Tensor & t) {
                                return whole ? t : ttnn::slice(t, ttsl::SmallVector<uint32_t>{0, 0, at, 0},
                                    ttsl::SmallVector<uint32_t>{1, root.head_count, stop, root.head_dim}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
                            };
                            ttnn::Tensor part_index = whole ? index : ttnn::slice(index, ttsl::SmallVector<uint32_t>{0, at},
                                ttsl::SmallVector<uint32_t>{1, stop}, ttsl::SmallVector<uint32_t>{1, 1});
                            ttnn::Tensor part_first = cut(first_rows), part_second = cut(second_rows);
                            if (!whole) {
                                if (!by_head || label_replicated) {
                                    take_label(part_index);
                                }
                                take_label(part_first);
                                take_label(part_second);
                            }
                            auto [first_written, second_written] = ttnn::experimental::indexed_fused_update_cache(
                                first_cache, part_first, *state.cache, part_second, part_index);
                            GGML_ASSERT(first_written.buffer()->address() == first_address &&
                                second_written.buffer()->address() == address);
                        }
                    }
                }
                if (metalium_kv_trace_enabled()) {
                    const auto line = [&](const MetaliumKvPositionInput & written, uint32_t written_address, const char * source) {
                        metalium_log(GGML_LOG_LEVEL_INFO,
                            "METALIUM_KV update layout={} tokens={} streams={} users={} position_source=device_int32 address={} host_kv_bytes=0 op=indexed_fused rows={} chunks={} source={}",
                            static_cast<uint32_t>(written.update.root.layout), token_count, written.stream_count, geometry.users,
                            written_address, token_count, fused.chunks, source);
                    };
                    line(first_input, first_address, fused.first_source);
                    line(input, address, canonical_result.source);
                }
            }
            fused.first_update.reset();
        }
        node_meta->tensor.reset();
        return true;
    }
    const ttnn::Tensor canonical = std::move(canonical_result.tensor);
    // A multi-token write no pair took (a K cache with no V partner: MLA) runs as kv_pair_write's program over its one cache,
    // a call per index page, in place of a paged_update_cache call per token (GGML_METALIUM_KV_SINGLE_WRITE=0 keeps those).
    // Only where the fused writers are on: with GGML_METALIUM_KV_FUSED=0 every write stays on the reference op.
    if (token_count > 1 && !input.rows.empty() && metalium_kv_single_write_on() && state.placement == ggml_metalium_split_state{} &&
        !canonical_result.head_major && ggml_metalium_kv_fused_refusal(metalium_kv_fused_switch(), ctx->dev_ctx->admission) == nullptr) {
        const ttnn::Shape row_shape({1, token_count, root.head_count, root.head_dim});
        ttnn::Tensor rows = canonical.logical_shape() == row_shape ? canonical : ttnn::reshape(canonical, row_shape, ttnn::DRAM_MEMORY_CONFIG);
        if (rows.layout() != tt::tt_metal::Layout::TILE) {
            rows = ttnn::tilize_with_zero_padding(rows);
        }
        // the program's input [1, heads, rows, head_dim]: one head is a reshape of the same tiles' rows, more a transpose
        rows = root.head_count == 1
            ? ttnn::reshape(rows, ttnn::Shape({1, 1, token_count, root.head_dim}))
            : ttnn::transpose(rows, 1, 2);
        uint32_t begin = 0;
        bool takes = rows.logical_shape()[2] == token_count;
        std::vector<std::pair<ttnn::Tensor, const ttnn::Tensor *>> calls;
        for (const std::shared_ptr<ttnn::Tensor> & index : input.rows) {
            if (!takes) {
                break;
            }
            const uint32_t n = index->logical_shape()[-1];
            ttnn::Tensor part = input.rows.size() == 1
                ? rows
                : ttnn::slice(rows, ttsl::SmallVector<uint32_t>{0, 0, begin, 0},
                      ttsl::SmallVector<uint32_t>{1, root.head_count, begin + n, root.head_dim}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
            takes = same_placement(part.tensor_topology(), state.cache->tensor_topology()) &&
                same_placement(index->tensor_topology(), state.cache->tensor_topology()) &&
                ttggml::kv_pair_write_refusal(*state.cache, part, *state.cache, part, *index) == nullptr;
            calls.emplace_back(std::move(part), index.get());
            begin += n;
        }
        if (takes && begin == token_count) {
            for (const auto & [part, index] : calls) {
                ttggml::kv_single_write(*state.cache, part, *index);
            }
            GGML_ASSERT(state.cache->buffer()->address() == address);
            if (metalium_kv_trace_enabled()) {
                metalium_log(GGML_LOG_LEVEL_INFO,
                    "METALIUM_KV update layout={} tokens={} streams={} users={} position_source=device_int32 address={} host_kv_bytes=0 op=kv_single_write calls={} source={}",
                    static_cast<uint32_t>(root.layout), token_count, input.stream_count, geometry.users, address, calls.size(),
                    canonical_result.source);
            }
            node_meta->tensor.reset();
            return true;
        }
        metalium_log_once(fmt::format("kv cache update: a {}-row single-cache write keeps the per-token writer (placement, "
            "index pages or operands kv_pair_write's program refuses)", token_count));
    }
    // One user reads its position from the device tensor at one token, else from the checked host vector; several users
    // read every step's index page from the device tensor.
    write_steps(state, canonical, input, geometry.users == 1 && token_count != 1, grid,
        canonical_result.source);
    node_meta->tensor.reset();
    // The placed head tensor has no other reader: drop the producer's copy so the L1 shard is freed before the next
    // program is issued.
    if (geometry.users == 1 && token_count == 1 && metalium_kv_update_input_placed(canonical.tensor_spec(), 1)) {
        const ggml_tensor * heads = metalium_kv_update_heads(node, update);
        auto * heads_meta = heads != nullptr ? static_cast<ggml_tensor_extra_metalium *>(heads->extra) : nullptr;
        if (heads_meta != nullptr && heads_meta->memory_config.has_value()) {
            heads_meta->tensor.reset();
        }
    }
    return true;
}


const ttnn::Tensor & metalium_kv_values(MetaliumKvCacheState & state, uint32_t rows, uint32_t first_stream, uint32_t streams) {
    if (state.records == nullptr) {
        return *state.cache;
    }
    GGML_ASSERT(state.scratch != nullptr);
    const ttnn::Tensor & out = *state.scratch->slots[state.scratch->next];
    state.scratch->next ^= 1;
    if (rows != 0 && streams != 0) {
        ttggml::kv_quant_read(*state.records, out, state.type, rows, first_stream, streams);
    }
    if (metalium_kv_trace_enabled()) {
        metalium_log(GGML_LOG_LEVEL_INFO, "METALIUM_KV read op=kv_quant_read type={} rows={} streams={}+{} slot={}",
            ggml_type_name(state.type), rows, first_stream, streams, state.scratch->next ^ 1);
    }
    return out;
}

std::shared_ptr<ttnn::Tensor> metalium_realize_kv_view(const ggml_tensor * tensor) {
    auto state = metalium_kv_state(tensor);
    if (state == nullptr || (state->cache == nullptr && state->records == nullptr) || tensor == nullptr) {
        return nullptr;
    }
    const ggml_metalium_kv_view_plan plan = ggml_metalium_kv_plan_view(tensor, metalium_kv_leaf_geometry(*state, ggml_metalium_storage_leaf(tensor)));
    // A head_dim window is realized by its K-shift RoPE alone (ggml_backend_metalium_rope).
    if (!plan.ok || plan.start[GGML_METALIUM_KV_AXIS_DIM] != 0) {
        return nullptr;
    }
    const ttnn::Tensor & cache = plan.flat
        ? metalium_kv_values(*state, state->geometry.capacity, 0, state->geometry.stream_count)
        : metalium_kv_values(*state, plan.start[GGML_METALIUM_KV_AXIS_TOKEN] + plan.length[GGML_METALIUM_KV_AXIS_TOKEN],
              plan.start[GGML_METALIUM_KV_AXIS_STREAM], plan.length[GGML_METALIUM_KV_AXIS_STREAM]);

    if (plan.flat) {
        // The alias bytes are the root bytes: canonical [S,H,T,D] -> [S,T,H,D] (token-major) or [S,H,D,T] (transposed V), then
        // the alias shape with TTNN dim j = ggml dim 3-j.
        ttnn::Tensor flat = state->geometry.layout == ggml_metalium_kv_layout::token_major
            ? ttnn::transpose(cache, 1, 2)
            : ttnn::transpose(cache, 2, 3);
        flat = ttnn::reshape(flat, ttnn::Shape({
            static_cast<uint32_t>(tensor->ne[3]),
            static_cast<uint32_t>(tensor->ne[2]),
            static_cast<uint32_t>(tensor->ne[1]),
            static_cast<uint32_t>(tensor->ne[0])}));
        return std::make_shared<ttnn::Tensor>(std::move(flat));
    }

    const std::array<uint32_t, 4> shape = cache.logical_shape().to_array_4D();
    ttsl::SmallVector<uint32_t> begins;
    ttsl::SmallVector<uint32_t> ends;
    bool partial = false;
    for (int axis = 0; axis < 4; ++axis) {
        begins.push_back(plan.start[axis]);
        ends.push_back(plan.start[axis] + plan.length[axis]);
        partial = partial || plan.start[axis] != 0 || plan.length[axis] != shape[axis];
    }
    ttnn::Tensor view = partial
        ? ttnn::slice(cache, begins, ends, ttsl::SmallVector<uint32_t>{1, 1, 1, 1})
        : cache;

    // TTNN dim j carries ggml dim 3-j; size-1 ggml dims take the unclaimed axes in order.
    ttsl::SmallVector<int64_t> order;
    bool used[4] = {};
    for (int j = 0; j < 4; ++j) {
        const int axis = plan.axis_of_ggml_dim[3 - j];
        order.push_back(axis);
        if (axis >= 0) {
            used[axis] = true;
        }
    }
    bool identity = true;
    for (int j = 0, axis = 0; j < 4; ++j) {
        if (order[j] < 0) {
            while (used[axis]) {
                ++axis;
            }
            used[axis] = true;
            order[j] = axis;
        }
        identity = identity && order[j] == j;
    }
    if (!identity) {
        view = ttnn::permute(view, order);
    }
    return std::make_shared<ttnn::Tensor>(std::move(view));
}

void metalium_clear_kv_cache(MetaliumKvCacheState & state) {
    if (state.records != nullptr) {
        ttggml::kv_quant_records_write(*state.records, state.type, quant_rows(state), quant_width(state), nullptr);
    } else {
        ttnn::copy(ttnn::zeros_like(*state.cache), *state.cache);
    }
    drop_kv_pending(state);
    std::fill(state.valid_rows.begin(), state.valid_rows.end(), false);
    std::fill(state.valid_prefix.begin(), state.valid_prefix.end(), 0);
    state.decode_position.reset();
    state.update_count = 0;
}

const ggml_tensor * metalium_kv_update_heads(const ggml_tensor * node, const ggml_metalium_kv_update & update) {
    const ggml_tensor * heads = ggml_metalium_kv_write_heads(node);
    if (heads == nullptr || heads->ne[0] != update.root.head_dim) {
        return nullptr;
    }
    for (const ggml_tensor * alias = node->src[0]; alias != heads; alias = alias->src[0]) {
        if (!whole_alias(alias)) {
            return nullptr;
        }
    }
    return heads;
}

const char * metalium_kv_update_tiled_refusal(const ggml_tensor * node, const ggml_metalium_kv_update & update, bool paired) {
    if (metalium_kv_update_heads(node, update) == nullptr) {
        return "the rows are not the bytes of a [head_dim, heads, T] head tensor (a padded or copied row, a source that computes)";
    }
    const ggml_metalium_kv_root_geometry & root = update.root;
    const ggml_metalium_kv_writer_geometry geometry = ggml_metalium_kv_writer_geometry_for(root.head_dim, root.head_count, root.stream_count);
    if (geometry.users == 1) {
        return nullptr;
    }
    if (root.head_dim % 32 != 0) {
        return "several users at a head_dim off the tile multiple: the per-token writer copies the padded row, so the tiles' pad columns would reach the cache where the relay's tilize writes zeros";
    }
    if (!paired && geometry.head_groups != 1 && geometry.heads_per_user % 32 != 0) {
        return "the per-token writer cuts the heads into groups that start off a tile row of the head tensor's tiles";
    }
    return nullptr;
}

extern "C" void ggml_backend_metalium_test_kv_update_relay(bool force);
extern "C" void ggml_backend_metalium_test_kv_update_relay(bool force) {
    g_kv_update_relay_forced = force;
}
