// SPDX-License-Identifier: MIT

#include "ccl.hpp"

#include "ggml-impl.h"
#include "config.hpp"

#include "ttnn/operations/ccl/all_gather/all_gather.hpp"
#include "ttnn/operations/ccl/all_reduce/all_reduce.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/mesh_partition/mesh_partition.hpp"
#include "ttnn/operations/ccl/reduce_scatter/reduce_scatter.hpp"
#include <fmt/format.h>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <ttnn/operations/core/to_layout/to_layout_op.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>

#include <algorithm>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace {

// A collective whose program (and its GlobalSemaphores) is in its mesh's program cache.
struct metalium_ccl_built {
    const ttnn::MeshDevice * mesh;
    ggml_metalium_ccl_call call;
    tt::tt_metal::TensorSpec spec;
};

std::mutex g_metalium_ccl_mutex;
std::vector<metalium_ccl_built> g_metalium_ccl_built;

// The FLOAT32 sum over `axis` of `input`'s addends, whole on every chip. ttnn's reduce_scatter and all_reduce add on the FPU,
// whose source registers keep 10 mantissa bits of a FLOAT32 addend. Instead every chip gathers the axis's addends on the
// batch dim `stack` (0 or 1: never padded) and sums them with ttnn::add, which adds two FLOAT32 tensors on the SFPU.
ttnn::Tensor metalium_ccl_sum_f32(const ttnn::Tensor & input, uint32_t axis, int32_t stack) {
    const uint32_t chips = input.device()->shape()[axis];
    const ttnn::Tensor gathered = ttnn::all_gather(input, stack, axis);
    const std::array<uint32_t, 4> in = input.logical_shape().to_array_4D();
    ttsl::SmallVector<uint32_t> begins{0, 0, 0, 0}, ends{in[0], in[1], in[2], in[3]};
    const ttsl::SmallVector<uint32_t> step{1, 1, 1, 1};
    ttnn::Tensor sum;
    for (uint32_t chip = 0; chip < chips; chip++) {
        begins[stack] = chip * in[stack];
        ends[stack] = begins[stack] + in[stack];
        const ttnn::Tensor addend = ttnn::slice(gathered, begins, ends, step);
        sum = chip == 0 ? addend : ttnn::add(sum, addend);
    }
    return sum;
}

} // namespace

std::array<metalium_mesh_axis, 2> metalium_mesh_axes(const ttnn::MeshDevice & mesh) {
    std::array<metalium_mesh_axis, 2> axes;
    const ttnn::MeshShape & shape = mesh.shape();
    for (uint32_t axis = 0; axis < 2; axis++) {
        axes[axis].chips = shape[axis];
        if (shape[axis] < 2) {
            continue;
        }
        axes[axis].wraps = ttnn::ccl::is_axis_wrap_wired(mesh, axis);
        size_t links = std::numeric_limits<size_t>::max();
        for (uint32_t line = 0; line < shape[1 - axis]; line++) {
            links = std::min(links, tt::tt_fabric::experimental::get_number_of_available_routing_planes(mesh, axis, line));
        }
        axes[axis].links = static_cast<uint32_t>(links);
    }
    return axes;
}

ttnn::Tensor metalium_ccl(
        const ttnn::Tensor & input,
        const ggml_metalium_ccl_call & call,
        const ggml_metalium_split_state & state,
        bool capturing) {
    ttnn::MeshDevice * mesh = input.device();
    const ttnn::MeshShape & shape = mesh->shape();
    if (const char * refusal = ggml_metalium_ccl_refusal(call, state, {shape[0], shape[1]})) {
        GGML_ABORT("Metalium: %s over axis %u, dim %d, on a %ux%u mesh: %s", ggml_metalium_ccl_op_name(call.op),
            call.axis, call.dim, shape[0], shape[1], refusal);
    }
    const tt::tt_metal::TensorSpec & spec = input.tensor_spec();
    const auto same = [&](const metalium_ccl_built & built) {
        return built.mesh == mesh && built.call.op == call.op && built.call.axis == call.axis &&
            built.call.dim == call.dim && built.call.partial_sum == call.partial_sum && built.spec == spec;
    };
    if (capturing) {
        std::lock_guard<std::mutex> lock(g_metalium_ccl_mutex);
        if (std::none_of(g_metalium_ccl_built.begin(), g_metalium_ccl_built.end(), same)) {
            GGML_ABORT("Metalium: %s over axis %u, dim %d, input %s: first call inside a trace capture; run it once "
                "eagerly before the capture", ggml_metalium_ccl_op_name(call.op), call.axis, call.dim,
                fmt::format("{}", spec.logical_shape()).c_str());
        }
    }
    // GGML_METALIUM_CCL_L1_LOG=1: at a collective's first call for a shape, the lowest live L1 address before and after it
    // (its program's GlobalSemaphores are L1 buffers; trace-l1-guard.hpp).
    static const bool l1_log = ggml_metalium_env_flag("GGML_METALIUM_CCL_L1_LOG");
    bool first_call = false;
    if (l1_log && !capturing) {
        std::lock_guard<std::mutex> lock(g_metalium_ccl_mutex);
        first_call = std::none_of(g_metalium_ccl_built.begin(), g_metalium_ccl_built.end(), same);
    }
    const std::optional<tt::tt_metal::DeviceAddr> l1_before = first_call ? mesh->lowest_occupied_compute_l1_address() : std::nullopt;
    const bool exact = input.dtype() == tt::tt_metal::DataType::FLOAT32 &&
        call.partial_sum != ggml_metalium_partial_sum::fp32_fpu;
    ttnn::Tensor output;
    if (call.op == ggml_metalium_ccl_op::all_gather) {
        output = ttnn::all_gather(input, call.dim, call.axis);
    } else if (call.op == ggml_metalium_ccl_op::all_reduce) {
        output = exact ? metalium_ccl_sum_f32(input, call.axis, 0) : ttnn::all_reduce(input, call.axis);
    } else if (!exact) {
        output = ttnn::reduce_scatter(input, call.dim, call.axis);
    } else {
        // each chip keeps its slice of `call.dim` of the sum (through ROW_MAJOR when the slice is not whole tiles)
        const std::array<uint32_t, 4> in = input.logical_shape().to_array_4D();
        output = metalium_ccl_sum_f32(input, call.axis, call.dim == 0 ? 1 : 0);
        const std::array<uint32_t, 2> tile = input.tensor_spec().tile().get_tile_shape();
        const bool whole_tiles = input.layout() != tt::tt_metal::Layout::TILE || call.dim < 2 ||
            (in[call.dim] / shape[call.axis]) % tile[call.dim - 2] == 0;
        output = whole_tiles
            ? ttnn::mesh_partition(output, call.dim, call.axis)
            : ttnn::to_layout(ttnn::mesh_partition(ttnn::to_layout(output, tt::tt_metal::Layout::ROW_MAJOR), call.dim,
                call.axis), tt::tt_metal::Layout::TILE);
    }
    if (first_call) {
        const std::optional<tt::tt_metal::DeviceAddr> l1_after = mesh->lowest_occupied_compute_l1_address();
        const auto text = [](std::optional<tt::tt_metal::DeviceAddr> a) { return a ? fmt::format("{:#x}", *a) : std::string("none"); };
        fmt::println(stderr, "Metalium CCL L1: first {} over axis {}, input {}: lowest live L1 {} -> {}{}", ggml_metalium_ccl_op_name(call.op),
            call.axis, fmt::format("{}", spec.logical_shape()), text(l1_before), text(l1_after),
            l1_after != l1_before ? " (moved)" : "");
    }
    if (!capturing) {
        std::lock_guard<std::mutex> lock(g_metalium_ccl_mutex);
        if (std::none_of(g_metalium_ccl_built.begin(), g_metalium_ccl_built.end(), same)) {
            g_metalium_ccl_built.push_back({mesh, call, spec});
        }
    }
    return output;
}

void metalium_ccl_forget(const ttnn::MeshDevice * mesh) {
    std::lock_guard<std::mutex> lock(g_metalium_ccl_mutex);
    g_metalium_ccl_built.erase(std::remove_if(g_metalium_ccl_built.begin(), g_metalium_ccl_built.end(),
        [&](const metalium_ccl_built & built) { return built.mesh == mesh; }), g_metalium_ccl_built.end());
}
