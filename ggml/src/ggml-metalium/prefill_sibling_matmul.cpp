// SPDX-License-Identifier: MIT

// Two MUL_MATs of one activation of two or more tile rows, one of them no wider than a tile, as one matmul over their
// weights' merged store (the prefill_sibling_matmul path, compiler.cpp PrefillSiblingMatmulLowering): a hyper-connection
// module's down and inject projections of its flat norm in a prefill. Apart, the narrow program reads the whole
// activation for one tile column of output; merged, it is one more tile column of the wide program.

#include "ggml-metalium-internal.hpp"
#include "trace_anchor_release.hpp"
#include "compute-policy.hpp"

#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include <fmt/format.h>

void ggml_metalium_prefill_sibling_matmul(ggml_backend_metalium_context * ctx, ggml_tensor * wide, ggml_tensor * narrow) {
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
    const ttnn::Tensor input = *realize_ggml_view(x);
    const auto a = input.padded_shape().to_array_4D();
    if (input.layout() != tt::tt_metal::Layout::TILE || input.is_sharded() ||
        input.memory_config().buffer_type() != tt::tt_metal::BufferType::DRAM || a[0] != 1 || a[1] != 1 ||
        a[2] < 2 * tt::constants::TILE_HEIGHT || a[3] != static_cast<uint32_t>(x->ne[0])) {
        apart();
        return;
    }
    // the decode merge's store (ggml_metalium_sibling_matmul): the same pages whatever the activation's rows
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(wide->src[0]->extra);
    const bool built = meta->sibling_merged != nullptr && meta->sibling_merged_from[0].lock() == *wide_upload &&
        meta->sibling_merged_from[1].lock() == *narrow_upload;
    if (!built) {
        if (ggml_metalium_trace_capturing() || ggml_metalium_trace_anchor_holds(meta)) {
            apart();
            return;
        }
        metalium_log_once(fmt::format("prefill sibling matmuls: a [{} x {}] {} weight and a [{} x {}] {} one merged into one store",
                                      wide->src[0]->ne[1], wide->src[0]->ne[0], ggml_type_name(wide->src[0]->type),
                                      narrow->src[0]->ne[1], narrow->src[0]->ne[0], ggml_type_name(narrow->src[0]->type)));
        meta->sibling_merged = std::make_shared<ttnn::Tensor>(ggml_metalium_sibling_build_store(**wide_upload, **narrow_upload));
        meta->sibling_merged_from[0] = *wide_upload;
        meta->sibling_merged_from[1] = *narrow_upload;
        meta->store_generation = ggml_metalium_next_store_generation();
    }
    const ttnn::Tensor & store = *meta->sibling_merged;
    const ttnn::DeviceComputeKernelConfig compute_config = make_matmul_compute_kernel_config(
        ctx->device, store.dtype(), wide->src[0], false, ggml_metalium_matmul_requested_prec(wide));
    // as the node's own prefill matmul: a BFLOAT16 activation read as BFLOAT8_B where prefill_act_bf8 runs, the result in
    // the activation's dtype
    const std::optional<ttnn::Tensor> input_bf8 = ggml_metalium_prefill_act_bf8(input);
    const ttnn::Tensor & in = input_bf8.has_value() ? *input_bf8 : input;
    const std::optional<tt::tt_metal::DataType> out_dtype = input_bf8.has_value()
        ? std::optional<tt::tt_metal::DataType>(input.dtype()) : std::nullopt;
    const ttnn::Tensor product = ttnn::operations::matmul::matmul(
        in, store, false, true, ttnn::DRAM_MEMORY_CONFIG, out_dtype,
        ggml_metalium_prefill_matmul_program_config(in, store, out_dtype, compute_config, ttnn::DRAM_MEMORY_CONFIG),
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
