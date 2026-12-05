// SPDX-License-Identifier: MIT

// Two MUL_MATs of one activation as one matmul over their weights' merged store (the sibling_matmul_merge path,
// compiler.cpp SiblingMatmulLowering).

#include "ggml-metalium-internal.hpp"
#include "trace_anchor_release.hpp"
#include "compute-policy.hpp"
#include "tile_pages_copy.hpp"

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include <fmt/format.h>

using tt::tt_metal::DataType;

// The formats a narrow upload may be cast up to the wide one's without loss, narrowest first; -1 for any other.
int ggml_metalium_sibling_dtype_rank(DataType dtype) {
    switch (dtype) {
        case DataType::BFLOAT4_B: return 0;
        case DataType::BFLOAT8_B: return 1;
        case DataType::BFLOAT16:  return 2;
        case DataType::FLOAT32:   return 3;
        default:                  return -1;
    }
}

// A weight leaf's [1, 1, N, K] upload when it is held as one interleaved DRAM TILE tensor and no other store.
const std::shared_ptr<ttnn::Tensor> * ggml_metalium_sibling_upload(const ggml_tensor * weight) {
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(weight->extra);
    if (meta == nullptr || meta->tensor == nullptr || meta->gguf != nullptr || meta->is_expert_stack() ||
        meta->is_dram_sharded() || meta->is_split_k() || meta->is_row_folded() || meta->is_tp_split()) {
        return nullptr;
    }
    const ttnn::Tensor & t = *meta->tensor;
    const auto padded = t.padded_shape().to_array_4D();
    if (t.storage_type() != ttnn::StorageType::DEVICE || t.layout() != tt::tt_metal::Layout::TILE || t.is_sharded() ||
        t.memory_config().buffer_type() != tt::tt_metal::BufferType::DRAM || ggml_metalium_sibling_dtype_rank(t.dtype()) < 0 ||
        padded[0] != 1 || padded[1] != 1 || padded[3] != static_cast<uint32_t>(weight->ne[0])) {
        return nullptr;
    }
    return &meta->tensor;
}

// [1, 1, N + n, K] in the wide upload's dtype: the wide upload's tile pages, then the narrow one's.
ttnn::Tensor ggml_metalium_sibling_build_store(const ttnn::Tensor & wide, const ttnn::Tensor & narrow) {
    using namespace tt::tt_metal;
    const ttnn::Tensor narrow_cast = narrow.dtype() == wide.dtype() ? narrow : ttnn::typecast(narrow, wide.dtype());
    const auto wide_padded = wide.padded_shape().to_array_4D();
    const auto narrow_padded = narrow_cast.padded_shape().to_array_4D();
    const uint32_t n_wide = wide.logical_shape()[-2];
    const uint32_t n_narrow = narrow_cast.logical_shape()[-2];
    ttnn::Tensor store = ttnn::create_device_tensor(
        TensorSpec(ttnn::Shape({1, 1, n_wide + n_narrow, wide_padded[3]}),
                   TensorLayout(wide.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        wide.device());
    const uint32_t k_tiles = wide_padded[3] / tt::constants::TILE_WIDTH;
    const uint32_t wide_pages = wide_padded[2] / tt::constants::TILE_HEIGHT * k_tiles;
    const uint32_t narrow_pages = narrow_padded[2] / tt::constants::TILE_HEIGHT * k_tiles;
    ttggml::copy_tile_pages(wide, 0, store, 0, wide_pages);
    ttggml::copy_tile_pages(narrow_cast, 0, store, wide_pages, narrow_pages);
    return store;
}

void ggml_metalium_sibling_matmul(ggml_backend_metalium_context * ctx, ggml_tensor * wide, ggml_tensor * narrow) {
    auto apart = [&]() {
        ggml_metalium_run_mul_mat(ctx, wide);
        ggml_metalium_run_mul_mat(ctx, narrow);
    };
    const ggml_tensor * x = wide->src[1];
    const std::shared_ptr<ttnn::Tensor> * wide_upload = ggml_metalium_sibling_upload(wide->src[0]);
    const std::shared_ptr<ttnn::Tensor> * narrow_upload = ggml_metalium_sibling_upload(narrow->src[0]);
    const bool plain_results = (ctx->tp_f32_results == nullptr ||
                                (ctx->tp_f32_results->count(wide) == 0 && ctx->tp_f32_results->count(narrow) == 0)) &&
        ggml_metalium_swiglu_matmul_boundary_for(ctx->dev_ctx->admission, wide, x) == ggml_metalium_swiglu_matmul_boundary::ordinary &&
        ggml_metalium_swiglu_matmul_boundary_for(ctx->dev_ctx->admission, narrow, x) == ggml_metalium_swiglu_matmul_boundary::ordinary;
    if (wide_upload == nullptr || narrow_upload == nullptr || !plain_results ||
        ggml_metalium_sibling_dtype_rank((*narrow_upload)->dtype()) > ggml_metalium_sibling_dtype_rank((*wide_upload)->dtype())) {
        apart();
        return;
    }
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(wide->src[0]->extra);
    const bool built = meta->sibling_merged != nullptr && meta->sibling_merged_from[0].lock() == *wide_upload &&
        meta->sibling_merged_from[1].lock() == *narrow_upload;
    if (!built) {
        if (ggml_metalium_trace_capturing() || ggml_metalium_trace_anchor_holds(meta)) {
            apart();
            return;
        }
        metalium_log_once(fmt::format("sibling matmuls: a [{} x {}] {} weight and a [{} x {}] {} one merged into one store",
                                      wide->src[0]->ne[1], wide->src[0]->ne[0], ggml_type_name(wide->src[0]->type),
                                      narrow->src[0]->ne[1], narrow->src[0]->ne[0], ggml_type_name(narrow->src[0]->type)));
        meta->sibling_merged = std::make_shared<ttnn::Tensor>(ggml_metalium_sibling_build_store(**wide_upload, **narrow_upload));
        meta->sibling_merged_from[0] = *wide_upload;
        meta->sibling_merged_from[1] = *narrow_upload;
        meta->store_generation = ggml_metalium_next_store_generation();
    }
    const ttnn::Tensor input = *realize_ggml_view(x);
    const auto a = input.padded_shape().to_array_4D();
    if (input.layout() != tt::tt_metal::Layout::TILE || input.is_sharded() || a[0] != 1 || a[1] != 1 ||
        a[2] != tt::constants::TILE_HEIGHT || a[3] != static_cast<uint32_t>(x->ne[0])) {
        apart();
        return;
    }
    const ttnn::Tensor & store = *meta->sibling_merged;
    const ttnn::DeviceComputeKernelConfig compute_config = make_matmul_compute_kernel_config(
        ctx->device, store.dtype(), wide->src[0], false, ggml_metalium_matmul_requested_prec(wide));
    const ttnn::Tensor product = ttnn::operations::matmul::matmul(
        input, store, false, true, ttnn::DRAM_MEMORY_CONFIG, std::nullopt,
        make_decode_matmul_program_config(input, store, std::nullopt, std::nullopt, compute_config, ttnn::DRAM_MEMORY_CONFIG),
        std::nullopt, compute_config);
    const uint32_t rows = product.logical_shape()[-2];
    const uint32_t n_wide = static_cast<uint32_t>(wide->ne[0]);
    const uint32_t n_narrow = static_cast<uint32_t>(narrow->ne[0]);
    auto window = [&](uint32_t first, uint32_t count) {
        return ttnn::slice(product, ttsl::SmallVector<uint32_t>{0, 0, 0, first},
                           ttsl::SmallVector<uint32_t>{1, 1, rows, first + count}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    };
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(wide->extra),
                               reshape_tt_tensor_into_ggml(window(0, n_wide), wide));
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(narrow->extra),
                               reshape_tt_tensor_into_ggml(window(n_wide, n_narrow), narrow));
}
