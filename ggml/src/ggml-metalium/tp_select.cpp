// SPDX-License-Identifier: MIT

#include "tp_select.hpp"

#include "tt-metalium/bfloat16.hpp"
#include "ttnn/distributed/api.hpp"
#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include <vector>

namespace {

// Chip c's [C, C / chips] matrix: output column p * w + j reads input column p * C / pieces + c * w + j, w the chip's
// share of one piece.
std::vector<bfloat16> select_matrix(uint32_t C, uint32_t pieces, uint32_t chips, uint32_t chip) {
    const uint32_t out = C / chips, w = C / pieces / chips;
    std::vector<bfloat16> m(static_cast<size_t>(C) * out, bfloat16(0.0f));
    for (uint32_t p = 0; p < pieces; ++p) {
        for (uint32_t j = 0; j < w; ++j) {
            m[static_cast<size_t>(p * (C / pieces) + chip * w + j) * out + p * w + j] = bfloat16(1.0f);
        }
    }
    return m;
}

} // namespace

std::optional<ttnn::Tensor> metalium_tp_select_partition(metalium_tp_select_cache & cache, const ttnn::Tensor & input,
                                                         uint32_t pieces, uint32_t axis, bool capturing) {
    using namespace tt::tt_metal;
    ttnn::MeshDevice * mesh = input.device();
    const auto shape = input.logical_shape().to_array_4D();
    const uint32_t chips = mesh->shape()[axis];
    const uint32_t C = shape[3];
    if (input.dtype() != DataType::BFLOAT16 || input.layout() != Layout::TILE || shape[0] != 1 || shape[1] != 1 || pieces == 0 ||
        chips < 2 || C % (pieces * chips) != 0) {
        return std::nullopt;
    }
    std::shared_ptr<ttnn::Tensor> & select = cache[{C, pieces, axis}];
    if (select == nullptr) {
        if (capturing) {
            return std::nullopt;
        }
        const uint32_t out = C / chips;
        const TensorSpec spec(ttnn::Shape({1u, 1u, C, out}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
        std::vector<ttnn::Tensor> hosts;
        for (const auto & coord : distributed::MeshCoordinateRange(mesh->shape())) {
            hosts.push_back(ttnn::Tensor::from_vector(select_matrix(C, pieces, chips, coord[axis]), spec));
        }
        select = std::make_shared<ttnn::Tensor>(ttnn::distributed::from_host_shards(hosts, mesh->shape(), 0).to_device(mesh));
    }
    const ttnn::DeviceComputeKernelConfig config = ttnn::init_device_compute_kernel_config(
        mesh->arch(), std::nullopt, MathFidelity::HiFi4, /*default_approx_mode=*/false, /*default_fp32_acc=*/true,
        /*default_l1_acc=*/false);
    return ttnn::operations::matmul::matmul(input, *select, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt,
                                            config);
}
