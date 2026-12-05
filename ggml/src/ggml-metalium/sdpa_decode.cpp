// SPDX-License-Identifier: MIT

#include "sdpa_decode.hpp"

#ifndef GGML_BACKEND_DL
#include "ggml-cpu.h"
#endif
#include "ggml-metalium-internal.hpp"
#include "metalium-log.hpp"
#include "kv-cache.hpp"

#include "fmt/base.h"
#include "fmt/format.h"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/operations/data_movement/concat/concat.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/eltwise/unary/unary_composite.hpp"
#include "ttnn/operations/data_movement/permute/permute.hpp"
#include "ttnn/operations/data_movement/repeat/repeat.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/core/to_layout/to_layout_op.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/transformer/sdpa_config.hpp"
#include "ttnn/operations/transformer/sdpa_decode/sdpa_decode.hpp"
#include "ttnn/types.hpp"

#include <tt_stl/small_vector.hpp>

#include <dlfcn.h>

#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace {

// The planned row ranges of `tensor` along `axis` (2 for a cache's sequence
// axis, 3 for the mask's column axis) in its batch `index` along dim 0 (the
// cache stream, 0 for the mask), in plan order. A plan covering the whole axis
// of a one-batch tensor returns the tensor itself.
ttnn::Tensor gather_rows(const ttnn::Tensor & tensor, int axis, uint32_t index,
        const ggml_metalium_explicit_decode_row_plan & plan) {
    const ttnn::Shape & shape = tensor.logical_shape();
    if (shape[0] == 1 && plan.ranges.size() == 1 && plan.ranges[0].begin == 0 && plan.ranges[0].end == shape[axis]) {
        return tensor;
    }
    std::vector<ttnn::Tensor> pieces;
    for (const ggml_metalium_explicit_decode_row_range & range : plan.ranges) {
        ttsl::SmallVector<uint32_t> begin{index, 0, 0, 0};
        ttsl::SmallVector<uint32_t> end{index + 1, shape[1], shape[2], shape[3]};
        begin[axis] = range.begin;
        end[axis] = range.end;
        pieces.push_back(ttnn::slice(tensor, begin, end, ttsl::SmallVector<uint32_t>{1, 1, 1, 1}));
    }
    return pieces.size() == 1 ? pieces[0] : ttnn::concat(pieces, axis);
}

} // namespace

// Validator rules from tt-metal's
// ttnn/cpp/ttnn/operations/transformer/sdpa_decode/device/sdpa_decode_device_operation.cpp.
ttnn::Tensor metalium_sdpa_decode_explicit_mask_device(
        ttnn::IDevice * device,
        const ttnn::Tensor & q_decode,
        const ttnn::Tensor & k_cache,
        const ttnn::Tensor & v_cache,
        uint32_t stream,
        const ttnn::Tensor & mask,
        const ggml_metalium_explicit_decode_row_plan & plan,
        const std::optional<const ttnn::Tensor> & sink,
        float scale) {
    GGML_ASSERT(device != nullptr);
    const ttnn::Shape & q_shape = q_decode.logical_shape();
    const ttnn::Shape & cache_shape = k_cache.logical_shape();
    const ttnn::Shape & mask_shape = mask.logical_shape();
    GGML_ASSERT(q_shape.rank() == 4 && cache_shape.rank() == 4 && mask_shape.rank() == 4);
    const uint32_t query_heads = q_shape[2];
    const uint32_t head_dim = q_shape[3];
    const uint32_t kv_heads = cache_shape[1];
    const uint32_t rows = mask_shape[3];

    // :348-350,364 Q is [1, B, NH, D] with B == 1; :353-360 K/V batch == B: the
    // call presents the rows of one stream; :367-371,386-411 K and V agree with
    // each other and with Q's head dim.
    GGML_ASSERT(q_shape[0] == 1 && q_shape[1] == 1);
    GGML_ASSERT(cache_shape == v_cache.logical_shape());
    GGML_ASSERT(stream < cache_shape[0] && cache_shape[3] == head_dim && cache_shape[2] >= rows);
    GGML_ASSERT(mask_shape[0] == 1 && mask_shape[1] == 1 && mask_shape[2] == 1);
    // BF16 operands (BF8_B/BF4_B also allowed), K/V tiled, BF16 mask; the reader consumes mask tiles, so the mask is tiled.
    GGML_ASSERT(q_decode.dtype() == tt::tt_metal::DataType::BFLOAT16 &&
        k_cache.dtype() == tt::tt_metal::DataType::BFLOAT16 &&
        v_cache.dtype() == tt::tt_metal::DataType::BFLOAT16 &&
        mask.dtype() == tt::tt_metal::DataType::BFLOAT16);
    GGML_ASSERT(k_cache.layout() == tt::tt_metal::Layout::TILE &&
        v_cache.layout() == tt::tt_metal::Layout::TILE &&
        mask.layout() == tt::tt_metal::Layout::TILE);
    // :82-102 Q in DRAM unless height sharded; K and V in DRAM.
    GGML_ASSERT(!q_decode.is_sharded() &&
        q_decode.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM);
    GGML_ASSERT(k_cache.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM &&
        v_cache.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM);
    GGML_ASSERT(ggml_metalium_explicit_decode_geometry_reject(
        head_dim, query_heads, kv_heads, /*query_length=*/1, rows) ==
        ggml_metalium_decode_mask_reject::NONE);
    // Only k chunks holding a visible row reach the kernel (decode_mask.cpp).
    GGML_ASSERT(plan.total_rows > 0 && plan.total_rows <= rows && plan.total_rows % GGML_METALIUM_SDPA_DECODE_K_CHUNK == 0);
    for (const ggml_metalium_explicit_decode_row_range & range : plan.ranges) {
        GGML_ASSERT(range.begin < range.end && range.end <= rows && range.begin % GGML_METALIUM_SDPA_DECODE_K_CHUNK == 0 &&
            range.end % GGML_METALIUM_SDPA_DECODE_K_CHUNK == 0);
    }
    const ttnn::Tensor k_window = gather_rows(k_cache, 2, stream, plan);
    const ttnn::Tensor v_window = gather_rows(v_cache, 2, stream, plan);
    // :118-127 mask head extent must equal Q's; :128-134 mask columns == K rows.
    const ttnn::Tensor mask_window = ttnn::repeat(gather_rows(mask, 3, 0, plan), ttnn::Shape({1, 1, query_heads, 1}));
    GGML_ASSERT(k_window.logical_shape() == ttnn::Shape({1, kv_heads, plan.total_rows, head_dim}));
    GGML_ASSERT(mask_window.logical_shape() == ttnn::Shape({1, 1, query_heads, plan.total_rows}));

    // Whole device grid: max_cores_per_head_batch already bounds the cores per
    // KV head (program factory :194-199), so no smaller grid cap is needed.
    // 32-row chunks (:136-141, :374-383) match the row plan; exact exp.
    const ttnn::operations::transformer::SDPAProgramConfig program_config{
        device->compute_with_storage_grid_size(),
        std::nullopt,
        GGML_METALIUM_SDPA_DECODE_K_CHUNK,
        GGML_METALIUM_SDPA_DECODE_K_CHUNK,
        false,
        16,
    };

    // Full fidelity, exact exp, no fp32 dest accumulation (sdpa_decode.hpp).
    const ttnn::DeviceComputeKernelConfig compute_kernel_config{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = GGML_METALIUM_SDPA_DECODE_FP32_DEST,
        .packer_l1_acc = false,
    };

    // The mask alone defines visibility: is_causal=false and no cur_pos
    // (:111-112, :151). A cur_pos would re-impose causality on physical rows,
    // which is wrong once the bounded cache has wrapped.
    return ttnn::transformer::scaled_dot_product_attention_decode(
        q_decode,
        k_window,
        v_window,
        /*is_causal=*/false,
        std::optional<const ttnn::Tensor>(mask_window),
        /*cur_pos=*/{},
        /*cur_pos_tensor=*/std::nullopt,
        sink,
        scale,
        /*sliding_window_size=*/std::nullopt,
        ttnn::DRAM_MEMORY_CONFIG,
        program_config,
        compute_kernel_config,
        /*share_cache=*/std::nullopt);
}

ttnn::Tensor metalium_sdpa_decode_explicit_mask(
        ggml_backend_metalium_context * ctx,
        const ggml_tensor * q,
        const ttnn::Tensor & k_cache,
        const ttnn::Tensor & v_cache,
        const ggml_tensor * mask,
        const std::vector<float> & mask_values,
        const std::vector<bool> & key_rows_valid,
        const std::vector<bool> & value_rows_valid,
        uint32_t first_stream,
        const std::vector<int32_t> & written_rows,
        const std::optional<const ttnn::Tensor> & sink,
        float scale) {
    GGML_ASSERT(ctx != nullptr && ctx->device != nullptr);
    GGML_ASSERT(q != nullptr && mask != nullptr);
    const uint32_t streams = static_cast<uint32_t>(q->ne[3]);
    GGML_ASSERT(q->ne[1] == 1 && streams >= 1 && written_rows.size() == streams);
    GGML_ASSERT(mask->ne[1] == 1 && mask->ne[2] == 1 && mask->ne[3] == streams);
    const uint32_t head_dim = static_cast<uint32_t>(q->ne[0]);
    const uint32_t query_heads = static_cast<uint32_t>(q->ne[2]);
    const uint32_t rows = static_cast<uint32_t>(mask->ne[0]);
    const ttnn::Shape & cache_shape = k_cache.logical_shape();
    const uint32_t cache_streams = cache_shape[0];
    const uint32_t capacity = cache_shape[2];
    GGML_ASSERT(first_stream + streams <= cache_streams && mask_values.size() == static_cast<size_t>(rows) * streams);

    // Re-derive admission so the lowering is safe from any dispatcher.
    const ggml_metalium_decode_mask_reject geometry = ggml_metalium_explicit_decode_geometry_reject(
        head_dim, query_heads, cache_shape[1], /*query_length=*/1, rows);
    if (geometry != ggml_metalium_decode_mask_reject::NONE) {
        metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium explicit decode geometry rejected: {}",
            ggml_metalium_decode_mask_reject_name(geometry));
        GGML_ABORT("explicit decode geometry violates the TTNN sdpa_decode contract");
    }

    // Canonical Q realizes as [ns, NQ, 1, D]; decode takes [1, B, NQ, D] in DRAM, one stream per call. The mask
    // realizes as [ns, 1, 1, rows], one row per stream.
    ttnn::Tensor q_decode = metalium_attention_kernel_operand(
        ttnn::permute(*realize_ggml_view(q), ttsl::SmallVector<int64_t>{2, 0, 1, 3}), "q", q);
    if (!q_decode.memory_config().is_dram()) {
        q_decode = ttnn::to_memory_config(q_decode, ttnn::DRAM_MEMORY_CONFIG);
    }
    const ttnn::Tensor mask_device = metalium_sdpa_mask(*realize_ggml_view(mask));
    GGML_ASSERT(mask_device.logical_shape() == ttnn::Shape({streams, 1, 1, rows}));

    std::vector<ttnn::Tensor> results;
    for (uint32_t b = 0; b < streams; ++b) {
        const uint32_t stream = first_stream + b;
        const std::vector<float> values(mask_values.begin() + static_cast<size_t>(b) * rows,
            mask_values.begin() + static_cast<size_t>(b + 1) * rows);
        const int64_t row_ne[GGML_MAX_DIMS] = {rows, 1, 1, 1};
        const int64_t written_row = written_rows[b];

        // Populated-mask checks: exact 0/-inf with a visible row, the written row visible,
        // and every visible physical row of the stream live in both caches.
        const std::optional<ggml_metalium_explicit_decode_mask_summary> summary =
            ggml_metalium_analyze_explicit_decode_mask(values, row_ne);
        GGML_ASSERT(summary.has_value() && "explicit decode mask must be 0/-inf with a visible row");
        GGML_ASSERT(written_row >= 0 && written_row < rows && values[written_row] == 0.0f &&
            "explicit decode mask hides the row the writers fill");
        GGML_ASSERT(ggml_metalium_explicit_decode_mask_rows_valid(values, key_rows_valid, value_rows_valid,
                static_cast<size_t>(stream) * capacity) &&
            "explicit decode mask shows a physical row that is not populated in both K and V");

        const ttnn::Tensor q_stream = streams == 1 ? q_decode
            : ttnn::slice(q_decode, ttsl::SmallVector<uint32_t>{0, b, 0, 0},
                ttsl::SmallVector<uint32_t>{1, b + 1, query_heads, head_dim}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
        const ttnn::Tensor mask_stream = streams == 1 ? mask_device
            : ttnn::slice(mask_device, ttsl::SmallVector<uint32_t>{b, 0, 0, 0},
                ttsl::SmallVector<uint32_t>{b + 1, 1, 1, rows}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
        const ggml_metalium_explicit_decode_row_plan plan = ggml_metalium_plan_explicit_decode_rows(values);
        results.push_back(metalium_sdpa_decode_explicit_mask_device(
            ctx->device, q_stream, k_cache, v_cache, stream, mask_stream, plan, sink, scale));

        if (metalium_kv_trace_enabled()) {
            metalium_log(GGML_LOG_LEVEL_INFO,
                "METALIUM_KV attention op=sdpa_decode q={} k={} v={} pos={}{} "
                "mask_mode=explicit mask_visible={} mask_first={} mask_last={} presented_rows={} presented_runs={} sink={} "
                "k_address={} v_address={} host_kv_bytes=0",
                q_stream.logical_shape(), k_cache.logical_shape(), v_cache.logical_shape(),
                written_row,
                cache_streams > 1 ? fmt::format(" streams={} stream={}", cache_streams, stream) : std::string(),
                summary->visible_count, summary->first_visible, summary->last_visible, plan.total_rows,
                plan.ranges.size(), sink.has_value() ? 1 : 0,
                k_cache.buffer()->address(), v_cache.buffer()->address());
        }
    }
    return results.size() == 1 ? results.front() : ttnn::concat(results, 1);
}

ttnn::Tensor metalium_sdpa_decode_window_static(
        ggml_backend_metalium_context * ctx,
        const ggml_tensor * q,
        const ttnn::Tensor & k_cache,
        const ttnn::Tensor & v_cache,
        const ggml_tensor * mask,
        uint32_t first_stream,
        const std::optional<const ttnn::Tensor> & sink,
        float scale) {
    GGML_ASSERT(ctx != nullptr && ctx->device != nullptr && q != nullptr && mask != nullptr);
    const uint32_t streams = static_cast<uint32_t>(q->ne[3]);
    const uint32_t head_dim = static_cast<uint32_t>(q->ne[0]);
    const uint32_t query_heads = static_cast<uint32_t>(q->ne[2]);
    const uint32_t rows = static_cast<uint32_t>(mask->ne[0]);
    const ttnn::Shape & cache_shape = k_cache.logical_shape();
    GGML_ASSERT(cache_shape.rank() == 4 && cache_shape == v_cache.logical_shape());
    const uint32_t users = cache_shape[0];
    const uint32_t kv_heads = cache_shape[1];
    const uint32_t capacity = cache_shape[2];
    GGML_ASSERT(q->ne[1] == 1 && mask->ne[1] == 1 && mask->ne[2] == 1 && mask->ne[3] == streams);
    GGML_ASSERT(first_stream + streams <= users && rows <= capacity && cache_shape[3] == head_dim);
    // The proof refused any other geometry (metalium_kv_prepare_graph): the validator rules of the explicit call at the
    // capacity (K rows and the mask columns a k-chunk multiple, head dim, GQA ratio).
    GGML_ASSERT(ggml_metalium_explicit_decode_geometry_reject(head_dim, query_heads, kv_heads, 1, capacity) ==
        ggml_metalium_decode_mask_reject::NONE);
    GGML_ASSERT(k_cache.dtype() == tt::tt_metal::DataType::BFLOAT16 && v_cache.dtype() == tt::tt_metal::DataType::BFLOAT16 &&
        k_cache.layout() == tt::tt_metal::Layout::TILE && v_cache.layout() == tt::tt_metal::Layout::TILE);

    // Q [ns, NQ, 1, D] realized -> [1, ns, NQ, D] in DRAM (the explicit lowering's form).
    ttnn::Tensor q_decode = metalium_attention_kernel_operand(
        ttnn::permute(*realize_ggml_view(q), ttsl::SmallVector<int64_t>{2, 0, 1, 3}), "q", q);
    if (!q_decode.memory_config().is_dram()) {
        q_decode = ttnn::to_memory_config(q_decode, ttnn::DRAM_MEMORY_CONFIG);
    }
    // The mask [ns, 1, 1, rows] as the device holds it, floored (no -inf reaches the kernel), widened to the capacity
    // with the floor (rows past n_kv are never visible), repeated over the query heads: [ns, 1, NQ, capacity] BF16 tiles.
    // A function of the mask node, the heads and the capacity alone, so it is prepared once per graph pass and read by
    // every node of the pass on this call that reads this mask node (ctx->decode_masks, compute-policy.hpp
    // ggml_metalium_decode_mask_pass): every sliding-window layer of a decode graph reads llama's one window mask.
    const ttnn::Tensor mask_heads = ctx->decode_masks.prepared(mask, query_heads, capacity, [&] {
        ttnn::Tensor mask_device = *realize_ggml_view(mask);
        GGML_ASSERT(mask_device.logical_shape() == ttnn::Shape({streams, 1, 1, rows}));
        if (mask_device.dtype() != tt::tt_metal::DataType::BFLOAT16) {
            mask_device = ttnn::typecast(mask_device, tt::tt_metal::DataType::BFLOAT16);
        }
        ttnn::Tensor mask_floor = ttnn::clamp(mask_device,
            std::optional<std::variant<float, int32_t>>(GGML_METALIUM_DECODE_STATIC_MASK_FLOOR), std::nullopt);
        if (rows < capacity) {
            ttsl::SmallVector<std::array<uint32_t, 2>> padding(4, {0, 0});
            padding.back() = {0, capacity - rows};
            mask_floor = ttnn::pad(mask_floor, padding, GGML_METALIUM_DECODE_STATIC_MASK_FLOOR);
        }
        return ttnn::repeat(mask_floor, ttnn::Shape({1, 1, query_heads, 1}));
    });
    GGML_ASSERT(mask_heads.logical_shape() == ttnn::Shape({streams, 1, query_heads, capacity}));

    // The explicit call's program (32-row chunks, cores per head capped at 16, exact exp, HiFi4: sdpa_decode.hpp).
    const ttnn::operations::transformer::SDPAProgramConfig program_config{
        ctx->device->compute_with_storage_grid_size(),
        std::nullopt,
        GGML_METALIUM_SDPA_DECODE_K_CHUNK,
        GGML_METALIUM_SDPA_DECODE_K_CHUNK,
        false,
        16,
    };
    const ttnn::DeviceComputeKernelConfig compute_kernel_config{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = GGML_METALIUM_SDPA_DECODE_FP32_DEST,
        .packer_l1_acc = false,
    };
    const auto call = [&](const ttnn::Tensor & qq, const ttnn::Tensor & kk, const ttnn::Tensor & vv, const ttnn::Tensor & mm) {
        return ttnn::transformer::scaled_dot_product_attention_decode(
            qq, kk, vv,
            /*is_causal=*/false,
            std::optional<const ttnn::Tensor>(mm),
            /*cur_pos=*/{},
            /*cur_pos_tensor=*/std::nullopt,
            sink,
            scale,
            /*sliding_window_size=*/std::nullopt,
            ttnn::DRAM_MEMORY_CONFIG,
            program_config,
            compute_kernel_config,
            /*share_cache=*/std::nullopt);
    };
    if (first_stream == 0 && streams == users) {
        // One user per cache stream (K batch == Q batch == the mask's batch): the caches as they are, no copy.
        return call(q_decode, k_cache, v_cache, mask_heads);
    }
    // A node over part of the cache's streams: one call per stream over that stream's slice of the caches.
    std::vector<ttnn::Tensor> results;
    results.reserve(streams);
    for (uint32_t b = 0; b < streams; ++b) {
        const uint32_t stream = first_stream + b;
        const ttnn::Tensor q_stream = streams == 1 ? q_decode
            : ttnn::slice(q_decode, ttsl::SmallVector<uint32_t>{0, b, 0, 0},
                ttsl::SmallVector<uint32_t>{1, b + 1, query_heads, head_dim}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
        const ttsl::SmallVector<uint32_t> cache_begin{stream, 0, 0, 0};
        const ttsl::SmallVector<uint32_t> cache_end{stream + 1, kv_heads, capacity, head_dim};
        const ttnn::Tensor k_stream = users == 1 ? k_cache
            : ttnn::slice(k_cache, cache_begin, cache_end, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
        const ttnn::Tensor v_stream = users == 1 ? v_cache
            : ttnn::slice(v_cache, cache_begin, ttsl::SmallVector<uint32_t>{stream + 1, kv_heads, capacity,
                static_cast<uint32_t>(v_cache.logical_shape()[3])}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
        const ttnn::Tensor mask_stream = streams == 1 ? mask_heads
            : ttnn::slice(mask_heads, ttsl::SmallVector<uint32_t>{b, 0, 0, 0},
                ttsl::SmallVector<uint32_t>{b + 1, 1, query_heads, capacity}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
        results.push_back(call(q_stream, k_stream, v_stream, mask_stream));
    }
    return results.size() == 1 ? results.front() : ttnn::concat(results, 1);
}

ttnn::Tensor metalium_sdpa_decode_rows_paged(
        ggml_backend_metalium_context * ctx,
        const ggml_tensor * node,
        const ttnn::Tensor & page_table,
        const ttnn::Tensor & mask_rows,
        uint32_t k_chunk,
        uint32_t max_cores_per_head,
        float scale) {
    GGML_ASSERT(ctx != nullptr && ctx->device != nullptr && node != nullptr && node->src[5] != nullptr);
    const ggml_tensor * q = node->src[0];
    const uint32_t slices = static_cast<uint32_t>(q->ne[3]);
    const uint32_t q_heads = static_cast<uint32_t>(q->ne[2]);
    const uint32_t head_dim = static_cast<uint32_t>(q->ne[0]);
    const uint32_t kv_heads = static_cast<uint32_t>(node->src[1]->ne[2]);
    const uint32_t head_dim_v = static_cast<uint32_t>(node->src[2]->ne[0]);
    GGML_ASSERT(q->ne[1] == 1 && kv_heads != 0 && q_heads % kv_heads == 0);
    const uint32_t group = q_heads / kv_heads;
    const uint32_t users = slices * kv_heads;
    const ttnn::Shape & table_shape = page_table.logical_shape();
    GGML_ASSERT(table_shape.rank() == 2 && table_shape[0] == users);
    const uint32_t width = table_shape[1] * GGML_METALIUM_ROWS_PAGE_ROWS;
    GGML_ASSERT(mask_rows.logical_shape() == ttnn::Shape({slices, 1, 1, width}) && width % k_chunk == 0);

    // K and V as pages of one KV head: [1, KVH, rows, D] tiles viewed as [KVH rows / 32, 1, 32, D].
    const auto pages_of = [&](const ggml_tensor * operand, const char * role) {
        const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(operand);
        ttnn::Tensor heads = state != nullptr
            ? metalium_kv_values(*state, state->geometry.capacity, 0, state->geometry.stream_count)
            : metalium_attention_kernel_operand(*realize_ggml_view(operand), role, operand);
        if (heads.layout() != tt::tt_metal::Layout::TILE) {
            heads = ttnn::to_layout(heads, tt::tt_metal::Layout::TILE);
        }
        if (!heads.memory_config().is_dram() || heads.is_sharded()) {
            heads = ttnn::to_memory_config(heads, ttnn::DRAM_MEMORY_CONFIG);
        }
        const std::array<uint32_t, 4> padded = heads.padded_shape().to_array_4D();
        GGML_ASSERT(padded[0] == 1 && padded[1] == kv_heads && padded[2] % GGML_METALIUM_ROWS_PAGE_ROWS == 0);
        const ttnn::Shape shape({kv_heads * padded[2] / GGML_METALIUM_ROWS_PAGE_ROWS, 1, GGML_METALIUM_ROWS_PAGE_ROWS, padded[3]});
        return heads.reshape(shape, shape);
    };
    const ttnn::Tensor k_pages = pages_of(node->src[1], "k");
    const ttnn::Tensor v_pages = pages_of(node->src[2], "v");

    // q [1, slices, NQ, D] (build_attn_mha's head permute read through, as the causal call) as [1, users, NQ / KVH, D]:
    // ggml's q head h * group + g reads KV head h.
    const bool q_is_head_permute = q->op == GGML_OP_PERMUTE && q->src[0] != nullptr && q->src[0]->ne[2] == 1 &&
        q->op_params[0] == 0 && q->op_params[1] == 2 && q->op_params[2] == 1 && q->op_params[3] == 3;
    ttnn::Tensor q_decode = metalium_attention_kernel_operand(q_is_head_permute
        ? *realize_ggml_view(q->src[0])
        : ttnn::permute(*realize_ggml_view(q), ttsl::SmallVector<int64_t>{2, 0, 1, 3}), "q", q);
    q_decode = ttnn::reshape(q_decode, ttnn::Shape({1, users, group, head_dim}));
    if (!q_decode.memory_config().is_dram()) {
        q_decode = ttnn::to_memory_config(q_decode, ttnn::DRAM_MEMORY_CONFIG);
    }

    const ttnn::Tensor mask_users = ctx->decode_masks.prepared(node->src[3], (kv_heads << 16) | group, width, [&] {
        const ttnn::Tensor tiles = ttnn::repeat(ttnn::to_layout(mask_rows, tt::tt_metal::Layout::TILE),
            ttnn::Shape({1, kv_heads, group, 1}));
        return ttnn::reshape(tiles, ttnn::Shape({users, 1, group, width}));
    });

    const ttnn::operations::transformer::SDPAProgramConfig program_config{
        ctx->device->compute_with_storage_grid_size(),
        std::nullopt,
        k_chunk,
        k_chunk,
        false,
        max_cores_per_head,
    };
    const ttnn::DeviceComputeKernelConfig compute_kernel_config{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = GGML_METALIUM_ROWS_DECODE_FP32_DEST,
        .packer_l1_acc = false,
    };
    const ttnn::Tensor res = ttnn::transformer::paged_scaled_dot_product_attention_decode(
        q_decode,
        k_pages,
        v_pages,
        page_table,
        /*is_causal=*/false,
        std::optional<const ttnn::Tensor>(mask_users),
        /*cur_pos_tensor=*/std::nullopt,
        /*attention_sink=*/std::nullopt,
        scale,
        /*sliding_window_size=*/std::nullopt,
        ttnn::DRAM_MEMORY_CONFIG,
        program_config,
        compute_kernel_config);
    return ttnn::reshape(res, ttnn::Shape({1, slices, q_heads, head_dim_v}));
}

std::vector<float> metalium_flash_attn_host(
        const ggml_tensor * node,
        const std::vector<float> & q,
        ggml_type k_type,
        const void * k_rows,
        ggml_type v_type,
        const void * v_rows,
        const std::vector<float> & mask,
        const std::vector<float> & sinks) {
    GGML_ASSERT(node != nullptr && node->op == GGML_OP_FLASH_ATTN_EXT && k_rows != nullptr && v_rows != nullptr);
    const ggml_tensor * q_view = node->src[0];
    const ggml_tensor * k_view = node->src[1];
    const ggml_tensor * v_view = node->src[2];
    const int64_t head_dim = k_view->ne[0];
    const int64_t rows = k_view->ne[1];
    const int64_t kv_heads = k_view->ne[2];
    const int64_t q_heads = q_view->ne[2];
    const int64_t streams = q_view->ne[3];
    GGML_ASSERT(q_view->ne[0] == head_dim && q_view->ne[1] == 1 && k_view->ne[3] == streams);
    GGML_ASSERT(v_view->ne[0] == head_dim && v_view->ne[1] == rows && v_view->ne[2] == kv_heads && v_view->ne[3] == streams);
    GGML_ASSERT(q.size() == static_cast<size_t>(head_dim * q_heads * streams) && mask.size() == static_cast<size_t>(rows * streams));
    GGML_ASSERT((node->src[4] == nullptr) == sinks.empty() && (sinks.empty() || sinks.size() == static_cast<size_t>(q_heads)));

    // Five leafs (q, the K and V images, the mask, the sinks) and four nodes (three permutes, the attention);
    // the graph's node and leaf arrays are each `graph_size` long, and every object is padded to GGML_MEM_ALIGN.
    constexpr size_t leafs = 5, nodes = 4, graph_size = leafs + nodes;
    const size_t bytes = graph_size * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false) +
        q.size() * sizeof(float) +
        streams * rows * (ggml_row_size(k_type, head_dim * kv_heads) + ggml_row_size(v_type, head_dim * kv_heads)) +
        streams * rows * sizeof(ggml_fp16_t) + sinks.size() * sizeof(float) +
        static_cast<size_t>(head_dim * q_heads * streams) * sizeof(float) + (graph_size + 1) * GGML_MEM_ALIGN;
    ggml_context * ctx = ggml_init({bytes, nullptr, false});
    GGML_ASSERT(ctx != nullptr);
    // The row images as build_attn_mha's views: q [D, NQ, 1, ns] and the token-major rows [D, KVH, rows, ns],
    // each permuted (0, 2, 1, 3) into the node's operand order; the CPU kernel reads the mask [rows, 1, 1, ns]
    // as F16 and takes the K and V types independently (the dot through K's vec_dot, V through its to_float).
    ggml_tensor * q_rows = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, q_heads, 1, streams);
    ggml_tensor * k_image = ggml_new_tensor_4d(ctx, k_type, head_dim, kv_heads, rows, streams);
    ggml_tensor * v_image = ggml_new_tensor_4d(ctx, v_type, head_dim, kv_heads, rows, streams);
    ggml_tensor * mask_row = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, rows, 1, 1, streams);
    ggml_tensor * sink_row = sinks.empty() ? nullptr : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, q_heads);
    std::memcpy(q_rows->data, q.data(), ggml_nbytes(q_rows));
    std::memcpy(k_image->data, k_rows, ggml_nbytes(k_image));
    std::memcpy(v_image->data, v_rows, ggml_nbytes(v_image));
    ggml_fp32_to_fp16_row(mask.data(), static_cast<ggml_fp16_t *>(mask_row->data), rows * streams);
    if (sink_row != nullptr) {
        std::memcpy(sink_row->data, sinks.data(), ggml_nbytes(sink_row));
    }
    float params[3];
    std::memcpy(params, node->op_params, sizeof(params));
    ggml_tensor * attention = ggml_flash_attn_ext(ctx,
        ggml_permute(ctx, q_rows, 0, 2, 1, 3),
        ggml_permute(ctx, k_image, 0, 2, 1, 3),
        ggml_permute(ctx, v_image, 0, 2, 1, 3),
        mask_row, params[0], params[1], params[2]);
    std::memcpy(attention->op_params, node->op_params, sizeof(node->op_params));
    if (sink_row != nullptr) {
        ggml_flash_attn_ext_add_sinks(attention, sink_row);
    }
    GGML_ASSERT(attention->ne[0] == head_dim && attention->ne[1] == q_heads && attention->ne[2] == 1 && attention->ne[3] == streams);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, graph_size, false);
    ggml_build_forward_expand(graph, attention);
    // GGML_DEFAULT_N_THREADS (4) on a threadpool built for this call; ggml-cpu's split-KV path (an F16 or F32
    // pair with rows >= 512) cuts the rows into one chunk per thread, so the result is the CPU backend's
    // at -t 4 and differs in the last bits from another thread count.
#ifdef GGML_BACKEND_DL
    // A GGML_BACKEND_DL module does not link ggml-cpu (another module, loaded RTLD_LOCAL). It takes the host's
    // CPU backend from the registry in libggml, which the host loads first. Its default thread count is the same.
    using init_by_type_fn = ggml_backend_t (*)(enum ggml_backend_dev_type, const char *);
    static const auto init_by_type = reinterpret_cast<init_by_type_fn>(dlsym(RTLD_DEFAULT, "ggml_backend_init_by_type"));
    GGML_ASSERT(init_by_type != nullptr && "the host's libggml is not in the global symbol scope");
    ggml_backend_t cpu = init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu != nullptr && "the host has no CPU backend");
    const ggml_status status = ggml_backend_graph_compute(cpu, graph);
    ggml_backend_free(cpu);
#else
    ggml_cplan plan = ggml_graph_plan(graph, GGML_DEFAULT_N_THREADS, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    const ggml_status status = ggml_graph_compute(graph, &plan);
#endif
    GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    std::vector<float> result(static_cast<size_t>(ggml_nelements(attention)));
    std::memcpy(result.data(), attention->data, ggml_nbytes(attention));
    ggml_free(ctx);
    return result;
}
