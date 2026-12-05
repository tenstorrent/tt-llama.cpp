// SPDX-License-Identifier: MIT

// A one-row MUL_MAT whose activation flattens S rows (and its narrow sibling) as one matmul of the S rows over the
// weight's stream-block store and a fold of the diagonal blocks (the stream_block_matmul path, compiler.cpp
// StreamBlockMatmulLowering and SiblingMatmulLowering).

#include "ggml-metalium-internal.hpp"
#include "trace_anchor_release.hpp"
#include "compute-policy.hpp"
#include "tile_pages_copy.hpp"

#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include <fmt/format.h>

namespace {

using tt::tt_metal::DataType;
using tt::tt_metal::Layout;

// [1, 1, S x Np, K / S] from a [1, 1, Np, K] store: block s holds K-group s of every row, so row s of the activation
// times block s is that group's share of every output column.
ttnn::Tensor stream_block_build_store(const ttnn::Tensor & source, uint32_t groups) {
    using namespace tt::tt_metal;
    const auto padded = source.padded_shape().to_array_4D();
    const uint32_t k_tiles = padded[3] / tt::constants::TILE_WIDTH;
    ttnn::Tensor store = ttnn::create_device_tensor(
        TensorSpec(ttnn::Shape({1, 1, groups * padded[2], padded[3] / groups}),
                   TensorLayout(source.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        source.device());
    // the [N tiles, S] grid of K-group runs to the [S, N tiles] grid
    ttggml::copy_tile_blocks_transposed(source, store, padded[2] / tt::constants::TILE_HEIGHT, groups, k_tiles / groups);
    return store;
}

// [1, 1, 1, S x 32]: 1 at s x 32 + s. Times the product's blocks stacked as tile rows ([S x 32, Np]) it sums row s of
// block s over s into row 0.
ttnn::Tensor stream_block_build_fold(uint32_t groups, tt::tt_metal::distributed::MeshDevice * device) {
    using namespace tt::tt_metal;
    std::vector<float> values(static_cast<size_t>(groups) * tt::constants::TILE_HEIGHT, 0.0f);
    for (uint32_t s = 0; s < groups; ++s) {
        values[static_cast<size_t>(s) * tt::constants::TILE_HEIGHT + s] = 1.0f;
    }
    const TensorSpec spec(ttnn::Shape({1u, 1u, 1u, groups * tt::constants::TILE_HEIGHT}),
                          TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    return ttnn::Tensor::from_vector(std::move(values), spec, device);
}

} // namespace

void ggml_metalium_stream_block_matmul(ggml_backend_metalium_context * ctx, ggml_tensor * wide, ggml_tensor * narrow) {
    auto apart = [&]() {
        if (narrow != nullptr) {
            ggml_metalium_sibling_matmul(ctx, wide, narrow);
        } else {
            ggml_metalium_run_mul_mat(ctx, wide);
        }
    };
    const int64_t groups64 = ggml_metalium_stream_block_groups(wide);
    if (groups64 == 0 || (narrow != nullptr && (narrow->src[1] != wide->src[1] || ggml_metalium_stream_block_groups(narrow) != groups64))) {
        apart();
        return;
    }
    const uint32_t groups = static_cast<uint32_t>(groups64);
    const std::shared_ptr<ttnn::Tensor> * wide_upload = ggml_metalium_sibling_upload(wide->src[0]);
    const std::shared_ptr<ttnn::Tensor> * narrow_upload = narrow != nullptr ? ggml_metalium_sibling_upload(narrow->src[0]) : nullptr;
    bool plain_results = ctx->tp_f32_results == nullptr || ctx->tp_f32_results->count(wide) == 0;
    plain_results &= ggml_metalium_swiglu_matmul_boundary_for(ctx->dev_ctx->admission, wide, wide->src[1]) ==
        ggml_metalium_swiglu_matmul_boundary::ordinary;
    if (narrow != nullptr) {
        plain_results &= ctx->tp_f32_results == nullptr || ctx->tp_f32_results->count(narrow) == 0;
        plain_results &= ggml_metalium_swiglu_matmul_boundary_for(ctx->dev_ctx->admission, narrow, wide->src[1]) ==
            ggml_metalium_swiglu_matmul_boundary::ordinary;
    }
    if (wide_upload == nullptr || (narrow != nullptr && narrow_upload == nullptr) || !plain_results ||
        (narrow != nullptr && ((*wide_upload)->padded_shape()[-2] != static_cast<uint32_t>(wide->src[0]->ne[1]) ||
                               ggml_metalium_sibling_dtype_rank((*narrow_upload)->dtype()) >
                                   ggml_metalium_sibling_dtype_rank((*wide_upload)->dtype())))) {
        apart();
        return;
    }
    // the S rows as the source holds them: [1, 1, S, K / S] in one tile row, read in place
    const ggml_tensor * rows_node = wide->src[1]->src[0];
    const ttnn::Tensor rows = *realize_ggml_view(rows_node);
    const auto a = rows.padded_shape().to_array_4D();
    if (rows.layout() != Layout::TILE || rows.is_sharded() || a[0] != 1 || a[1] != 1 ||
        a[2] != tt::constants::TILE_HEIGHT || rows.logical_shape()[-2] != groups ||
        a[3] != static_cast<uint32_t>(rows_node->ne[0]) || rows.tensor_spec().tile().get_height() != tt::constants::TILE_HEIGHT) {
        apart();
        return;
    }
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(wide->src[0]->extra);
    const bool built = meta->stream_block != nullptr && meta->stream_block_fold != nullptr &&
        meta->stream_block_from[0].lock() == *wide_upload &&
        (narrow == nullptr ? meta->stream_block_from[1].expired() : meta->stream_block_from[1].lock() == *narrow_upload) &&
        meta->stream_block->padded_shape()[-1] * groups == (*wide_upload)->padded_shape()[-1];
    if (!built) {
        if (ggml_metalium_trace_capturing() || ggml_metalium_trace_anchor_holds(meta)) {
            apart();
            return;
        }
        metalium_log_once(fmt::format("stream-block matmul: a [{} x {}] {} weight{} stored as {} K-groups of {}",
                                      wide->src[0]->ne[1], wide->src[0]->ne[0], ggml_type_name(wide->src[0]->type),
                                      narrow != nullptr ? fmt::format(" and a [{} x {}] {} sibling", narrow->src[0]->ne[1],
                                                                      narrow->src[0]->ne[0], ggml_type_name(narrow->src[0]->type))
                                                        : std::string(),
                                      groups, rows_node->ne[0]));
        if (narrow != nullptr) {
            const ttnn::Tensor merged = ggml_metalium_sibling_build_store(**wide_upload, **narrow_upload);
            meta->stream_block = std::make_shared<ttnn::Tensor>(stream_block_build_store(merged, groups));
            meta->stream_block_from[1] = *narrow_upload;
        } else {
            meta->stream_block = std::make_shared<ttnn::Tensor>(stream_block_build_store(**wide_upload, groups));
            meta->stream_block_from[1].reset();
        }
        meta->stream_block_fold = std::make_shared<ttnn::Tensor>(stream_block_build_fold(groups, (*wide_upload)->device()));
        meta->stream_block_from[0] = *wide_upload;
        meta->store_generation = ggml_metalium_next_store_generation();
    }
    const ttnn::Tensor & store = *meta->stream_block;
    const uint32_t block_rows = store.padded_shape()[-2] / groups;   // Np: the weight rows of one block, whole tiles
    // the blocks: row s of the activation times every block; FP32 partials, so the fold adds them at full width
    const ttnn::DeviceComputeKernelConfig compute_config = make_matmul_compute_kernel_config(
        ctx->device, store.dtype(), wide->src[0], false, ggml_metalium_matmul_requested_prec(wide));
    const ttnn::Tensor blocks = ttnn::operations::matmul::matmul(
        rows, store, false, true, ttnn::DRAM_MEMORY_CONFIG, DataType::FLOAT32,
        make_decode_matmul_program_config(rows, store, DataType::FLOAT32, std::nullopt, compute_config, ttnn::DRAM_MEMORY_CONFIG),
        std::nullopt, compute_config);
    // [1, 1, 32, S x Np] is one tile row, so its pages are those of the blocks stacked as S tile rows of [S x 32, Np]
    const ttnn::Shape stacked({1, 1, groups * tt::constants::TILE_HEIGHT, block_rows});
    const ttnn::Tensor stacked_blocks = ttnn::experimental::view(blocks, stacked, stacked);
    // the fold reads row s of tile row s only; the other rows of the blocks are the activation's padding times the weight
    const ttnn::Tensor product = ttnn::operations::matmul::matmul(
        *meta->stream_block_fold, stacked_blocks, false, false, ttnn::DRAM_MEMORY_CONFIG, rows.dtype(), std::nullopt,
        std::nullopt,
        ttnn::WormholeComputeKernelConfig{.math_fidelity = tt::tt_metal::MathFidelity::HiFi4, .math_approx_mode = false,
                                          .fp32_dest_acc_en = true, .packer_l1_acc = false});
    auto window = [&](uint32_t first, uint32_t count) {
        if (first == 0 && count == block_rows) {
            return product;
        }
        return ttnn::slice(product, ttsl::SmallVector<uint32_t>{0, 0, 0, first},
                           ttsl::SmallVector<uint32_t>{1, 1, 1, first + count}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    };
    const uint32_t n_wide = static_cast<uint32_t>(wide->ne[0]);
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(wide->extra),
                               reshape_tt_tensor_into_ggml(window(0, n_wide), wide));
    if (narrow != nullptr) {
        ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(narrow->extra),
                                   reshape_tt_tensor_into_ggml(window(n_wide, static_cast<uint32_t>(narrow->ne[0])), narrow));
    }
}
