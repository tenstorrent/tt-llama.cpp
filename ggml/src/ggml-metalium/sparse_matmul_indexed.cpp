// SPDX-License-Identifier: MIT

#include "sparse_matmul_indexed.hpp"

#include <cstdio>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/operations/matmul/device/sparse/sparse_matmul_device_operation.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "config.hpp"

#ifdef GGML_METALIUM_HAVE_SPARSE_MATMUL_INDICES
namespace {

// ttnn's operation with create_output_tensors leaving out the fill
struct IndexedSparseMatmulDeviceOperation : ttnn::prim::SparseMatmulDeviceOperation {
    static tensor_return_value_t create_output_tensors(const operation_attributes_t & attributes, const tensor_args_t & args) {
        tensor_return_value_t out;
        for (const tt::tt_metal::TensorSpec & spec : compute_output_specs(attributes, args)) {
            out.emplace_back(ttnn::create_device_tensor(spec, args.input_tensors.at(0).device()));
        }
        return out;
    }
};

}  // namespace

ttnn::Tensor metalium_indexed_sparse_matmul(const ttnn::Tensor & a, const ttnn::Tensor & stack, const ttnn::Tensor & sparsity,
    const ttnn::operations::matmul::MatmulProgramConfig & config, bool a_sparse, std::optional<tt::tt_metal::DataType> dtype,
    const ttnn::DeviceComputeKernelConfig & compute, const ttnn::Tensor & indices, const std::optional<ttnn::Tensor> & bias)
{
    static const bool no_fill = ggml_metalium_env_flag("GGML_METALIUM_SPARSE_NO_FILL", true);
    // GGML_METALIUM_SPARSE_PLAN_LOG=1 (diagnosis): each distinct call's program config once on stderr
    static const bool plan_log = ggml_metalium_env_flag("GGML_METALIUM_SPARSE_PLAN_LOG", false);
    if (plan_log) {
        if (const auto * c = std::get_if<ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig>(&config)) {
            static std::mutex log_mutex;
            static std::set<std::string> said;
            const std::string line = fmt::format("Metalium sparse plan: a {} {} stack {} {} slots {} grid {}x{} in0_block_w {} "
                "out_subblock {}x{} out_block {}x{} per_core {}x{} mcast_in0 {}", a.logical_shape(), a.dtype(), stack.logical_shape(),
                stack.dtype(), indices.logical_volume(), c->compute_with_storage_grid_size.x, c->compute_with_storage_grid_size.y,
                c->in0_block_w, c->out_subblock_h, c->out_subblock_w, c->out_block_h, c->out_block_w, c->per_core_M, c->per_core_N,
                c->mcast_in0);
            std::lock_guard<std::mutex> lock(log_mutex);
            if (said.insert(line).second) {
                fprintf(stderr, "%s\n", line.c_str());
            }
        }
    }
    if (!no_fill) {
        return ttnn::sparse_matmul(a, stack, sparsity, config, std::nullopt, a_sparse, true, std::nullopt, dtype, compute,
                                   std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, indices, bias);
    }
    auto [params, inputs] = ttnn::prim::sparse_matmul_build_operation_args(a, stack, sparsity, std::nullopt, std::nullopt, a_sparse,
        true, std::nullopt, dtype, config, compute, std::nullopt, std::nullopt, std::nullopt, std::nullopt, indices, bias);
    TT_FATAL(params.use_indices && params.prefetcher_pipes.empty(), "metalium_indexed_sparse_matmul: an indexed sparse_matmul");
    return ttnn::device_operation::launch<IndexedSparseMatmulDeviceOperation>(params, inputs).at(0);
}
#endif
