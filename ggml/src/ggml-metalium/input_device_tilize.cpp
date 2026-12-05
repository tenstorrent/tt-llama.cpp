// SPDX-License-Identifier: MIT

// GGML_METALIUM_INPUT_DEVICE_TILIZE=1: a step input written in place into the tile tensor a captured trace reads
// (metalium_write_input_in_place) goes up as its rows and is tilized on the device into that tensor, as a fresh upload is
// (metalium_upload_tilized), instead of tilized on the host by ttnn::Tensor::from_span, which is slow for a prefill's
// FP32 embedding rows.

#include "ggml-metalium-internal.hpp"
#include "compute-policy.hpp"

#include <ttnn/operations/data_movement/copy/copy.hpp>

#include <fmt/format.h>

#include <cstdlib>
#include <cstring>

namespace {

using tt::tt_metal::DataType;
using tt::tt_metal::Layout;

// GGML_METALIUM_INPUT_DEVICE_TILIZE: unset follows the input_device_tilize verdict.
ggml_metalium_arch_switch switch_setting() {
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_INPUT_DEVICE_TILIZE");
    return setting;
}

} // namespace

bool ggml_metalium_write_input_tilized_on_device(const ttnn::Tensor & host, ttnn::Tensor & device, DataType final_type) {
    if (switch_setting() == ggml_metalium_arch_switch::off || host.storage_type() == ttnn::StorageType::DEVICE || host.layout() != Layout::ROW_MAJOR ||
        host.dtype() != final_type || (final_type != DataType::FLOAT32 && final_type != DataType::BFLOAT16) ||
        host.logical_shape().rank() != 4 || device.storage_type() != ttnn::StorageType::DEVICE ||
        device.dtype() != final_type || device.layout() != Layout::TILE || device.logical_shape() != host.logical_shape() ||
        device.memory_config().memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED ||
        device.memory_config().buffer_type() != tt::tt_metal::BufferType::DRAM) {
        return false;
    }
    const size_t bytes = host.logical_shape().volume() * (final_type == DataType::FLOAT32 ? 4 : 2);
    const tt::tt_metal::TensorSpec tiles(host.logical_shape(), tt::tt_metal::TensorLayout(final_type,
                                         tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    if (!ggml_metalium_input_device_tilize_admits(bytes) || device.tensor_spec() != tiles) {
        return false;
    }
    {
        // the input is written as a node's program is: the path's mark counts here
        const ggml_metalium_node_dispatch_scope counted;
        const char * refusal = nullptr;
        if (!ggml_metalium_input_device_tilize_path_admits(switch_setting(), metalium_device_admission(device.device()), &refusal)) {
            return false;
        }
    }
    const ttnn::Tensor tiled = metalium_upload_tilized(device.device(), {host}, final_type);
    if (tiled.tensor_spec() != device.tensor_spec()) {
        return false;
    }
    metalium_log_once(fmt::format("input device tilize: step inputs of {} B and more written in place are tilized on the device",
                                  ggml_metalium_input_device_tilize_min_bytes));
    ttnn::copy(tiled, device);
    return true;
}
