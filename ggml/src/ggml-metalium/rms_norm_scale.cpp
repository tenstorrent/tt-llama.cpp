// SPDX-License-Identifier: MIT

// The constant weight row of a weight-less RMS norm scaled by a constant, SCALE(RMS_NORM(x), c) (the rms_norm_scale path,
// compiler.cpp RmsNormScaleLowering): the norm reads c as its weight, one program instead of the norm and the scale.

#include "ggml-metalium-internal.hpp"

#include <cstring>
#include <map>
#include <tuple>

namespace {

// [1, 1, 1, n] FLOAT32 TILE rows of c, zero padded; built once per device, width and c on an eager call, then read by every
// pass and trace (never freed: the device outlives static destructors).
using RowKey = std::tuple<const void *, uint32_t, uint32_t>;

std::map<RowKey, std::shared_ptr<ttnn::Tensor>> & rows() {
    static auto * held = new std::map<RowKey, std::shared_ptr<ttnn::Tensor>>();
    return *held;
}

} // namespace

std::shared_ptr<ttnn::Tensor> ggml_metalium_rms_norm_scale_row(tt::tt_metal::distributed::MeshDevice * device, uint32_t n, float c) {
    uint32_t bits = 0;
    std::memcpy(&bits, &c, sizeof(bits));
    const RowKey key{device, n, bits};
    auto & held = rows();
    const auto it = held.find(key);
    if (it != held.end()) {
        return it->second;
    }
    if (ggml_metalium_trace_capturing()) {
        return nullptr;
    }
    using namespace tt::tt_metal;
    const TensorSpec spec(ttnn::Shape({1u, 1u, 1u, n}),
                          TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    auto tensor = std::make_shared<ttnn::Tensor>(ttnn::Tensor::from_vector(std::vector<float>(n, c), spec, device));
    held.emplace(key, tensor);
    return tensor;
}
