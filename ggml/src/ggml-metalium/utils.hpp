// SPDX-License-Identifier: MIT

#include <unordered_map>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tensor_accessor_args.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"

using CoreSpec = std::variant<tt::tt_metal::CoreCoord, tt::tt_metal::CoreRange, tt::tt_metal::CoreRangeSet>;
tt::tt_metal::CBHandle MakeCircularBuffer(
    tt::tt_metal::Program& program, const CoreSpec& core, tt::CBIndex cb, uint32_t size, uint32_t page_size, tt::DataFormat format);
tt::tt_metal::CBHandle MakeCircularBuffer(tt::tt_metal::Program& program, const CoreSpec& core, tt::CBIndex cb, uint32_t n_tiles, tt::tt_metal::DataType dtype);

tt::tt_metal::KernelHandle CreateMetaliumKernel(
    tt::tt_metal::Program& program,
    const std::string& str, // could be path or actual kenrel
    const CoreSpec& core_spec,
    const std::variant<tt::tt_metal::DataMovementConfig, tt::tt_metal::ComputeConfig>& config);

// A kernel's source as CreateMetaliumKernel finds it, for a program descriptor: {source code, true} for an embedded kernel,
// {file path, false} otherwise (GGML_METALIUM_KERNEL_ROOT and the source tree first, as CreateMetaliumKernel looks).
std::pair<std::string, bool> MetaliumKernelSource(const std::string& name);

// The accessor args of an interleaved buffer without its page size, for a kernel that passes the page size at run time
// (TensorAccessor's third argument). TensorAccessorArgs(buffer) compiles the page size into the kernel, so a buffer sized
// by the token count would build one binary per count.
tt::tt_metal::TensorAccessorArgs RuntimePageSizeAccessorArgs(const tt::tt_metal::Buffer& buffer);

std::string to_string_precise(float value);

template <typename T>
std::optional<T> at_index(const std::vector<T>& vec, size_t index) {
    if (index < vec.size()) {
        return vec[index];
    }
    return std::nullopt;
}
