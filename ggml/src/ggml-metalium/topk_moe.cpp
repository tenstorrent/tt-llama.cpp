// SPDX-License-Identifier: MIT

#include "topk_moe.hpp"

#include <algorithm>
#include <bit>
#include <map>
#include <tuple>
#include <string>
#include <vector>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "config.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace topk_moe_device {

static uint32_t tiles_of(uint32_t n) {
    return (n + 31) / 32;
}

TopkMoeDeviceOperation::program_factory_t TopkMoeDeviceOperation::select_program_factory(
    const operation_attributes_t & /*attrs*/, const tensor_args_t & /*t*/) {
    return program::TopkMoeProgramFactory{};
}

void TopkMoeDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t & a, const tensor_args_t & t) {
    const auto plain_tile = [](const Tensor & x, const char * what) {
        TT_FATAL(x.storage_type() == ttnn::StorageType::DEVICE && x.buffer() != nullptr, "topk_moe: {} must be on device", what);
        TT_FATAL(x.layout() == Layout::TILE && !x.is_sharded(), "topk_moe: {} must be an interleaved TILE tensor", what);
    };
    plain_tile(t.logits, "the logits");
    TT_FATAL(t.logits.dtype() == DataType::FLOAT32 || t.logits.dtype() == DataType::BFLOAT16,
             "topk_moe: the logits are FLOAT32 or BFLOAT16 (got {})", t.logits.dtype());
    const auto shape = t.logits.logical_shape();
    TT_FATAL(shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 && shape[3] == a.experts && shape[2] >= 1,
             "topk_moe: the logits {} are not [1, 1, T, {}]", shape, a.experts);
    TT_FATAL(a.k >= 1 && a.k <= a.experts && a.experts <= topk_moe_max_experts,
             "topk_moe: k {} of {} experts (at most {})", a.k, a.experts, topk_moe_max_experts);
    TT_FATAL(a.groups >= 1 && a.experts % a.groups == 0 && (a.groups == 1 || (a.experts / a.groups >= 2 &&
             a.groups_used >= 1 && a.groups_used <= a.groups && a.k <= a.groups_used * (a.experts / a.groups))),
             "topk_moe: {} groups, {} kept, of {} experts for k {}", a.groups, a.groups_used, a.experts, a.k);
    TT_FATAL(!a.ids_rows_u16 || a.experts <= 65536, "topk_moe: UINT16 ids of {} experts", a.experts);
    TT_FATAL(!a.weights_column || (shape[2] == 1 && a.k <= 32), "topk_moe: column weights of {} rows, k {}", shape[2], a.k);
    if (t.bias.has_value()) {
        plain_tile(*t.bias, "the bias");
        TT_FATAL(t.bias->dtype() == DataType::FLOAT32, "topk_moe: the bias is FLOAT32 (got {})", t.bias->dtype());
        const auto b = t.bias->logical_shape();
        TT_FATAL(b.rank() == 4 && b[0] == 1 && b[1] == 1 && b[2] == 1 && b[3] == a.experts,
                 "topk_moe: the bias {} is not [1, 1, 1, {}]", b, a.experts);
    }
}

void TopkMoeDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t & a, const tensor_args_t & t) {
    validate_on_program_cache_miss(a, t);
}

TopkMoeDeviceOperation::spec_return_value_t TopkMoeDeviceOperation::compute_output_specs(
    const operation_attributes_t & a, const tensor_args_t & t) {
    const ttnn::Shape shape({1, 1, t.logits.logical_shape()[2], a.k});
    const auto spec = [&](DataType type) {
        return TensorSpec(shape, TensorLayout(type, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    };
    spec_return_value_t specs{spec(DataType::UINT32),
        a.weights_column ? TensorSpec(ttnn::Shape({1, 1, a.k, 1}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE),
                                                                                ttnn::DRAM_MEMORY_CONFIG))
                         : spec(DataType::FLOAT32)};
    if (a.ids_rows_u16) {
        specs.emplace_back(shape, TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
    }
    return specs;
}

TopkMoeDeviceOperation::tensor_return_value_t TopkMoeDeviceOperation::create_output_tensors(
    const operation_attributes_t & a, const tensor_args_t & t) {
    tensor_return_value_t out;
    for (const TensorSpec & spec : compute_output_specs(a, t)) {
        out.push_back(create_device_tensor(spec, t.logits.device()));
    }
    return out;
}

ttsl::hash::hash_t TopkMoeDeviceOperation::compute_program_hash(const operation_attributes_t & a, const tensor_args_t & t) {
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<TopkMoeDeviceOperation>, a.experts, a.k, static_cast<uint32_t>(a.gate), a.weight_softmax,
        a.norm, a.norm_add, a.scaled, std::bit_cast<uint32_t>(a.clamp_min), a.groups, a.groups_used, a.ids_rows_u16, a.fast, a.weights_column, t.logits.tensor_spec(),
        t.bias.has_value());
}

namespace program {

static std::vector<uint32_t> runtime_args(const operation_attributes_t & a, const tensor_args_t & t,
                                          const tensor_return_value_t & out, uint32_t first, uint32_t last, bool tail) {
    return {
        (uint32_t) t.logits.buffer()->address(),
        (uint32_t) (t.bias.has_value() ? t.bias->buffer() : t.logits.buffer())->address(),
        (uint32_t) out[0].buffer()->address(),
        (uint32_t) out[1].buffer()->address(),
        first, last, (uint32_t) t.logits.logical_shape()[2],
        std::bit_cast<uint32_t>(a.clamp_min), std::bit_cast<uint32_t>(a.scale), tail ? 1u : 0u,
        (uint32_t) out[a.ids_rows_u16 ? 2 : 0].buffer()->address(),
    };
}

TopkMoeProgramFactory::cached_program_t TopkMoeProgramFactory::create(
    const operation_attributes_t & a, const tensor_args_t & t, tensor_return_value_t & out) {
    Program prog = CreateProgram();

    IDevice * device = t.logits.device();
    const uint32_t rows = t.logits.logical_shape()[2];
    // GGML_METALIUM_TOPK_SPLIT (default 4, 1 off): one row of the fast router without groups forms its approximations on this
    // many cores (each a range of the experts; the first core gathers them and writes the result)
    static const uint32_t split_env = static_cast<uint32_t>(ggml_metalium_env_int("GGML_METALIUM_TOPK_SPLIT", 4, 1, 16));
    const bool fast_bias = a.fast && a.gate == topk_moe_gate::sigmoid && t.bias.has_value() && a.groups == 1;
    const uint32_t split = rows == 1 && fast_bias ? std::max(1u, std::min(split_env, a.experts / 32)) : 1;
    auto [num_cores, all, group_1, group_2, rows_1, rows_2] = split > 1
        ? std::make_tuple(split, num_cores_to_corerangeset(split, device->compute_with_storage_grid_size(), true), CoreRangeSet(),
                          CoreRangeSet(), 1u, 0u)
        : split_work_to_cores(device->compute_with_storage_grid_size(), rows);

    const uint32_t et = tiles_of(a.experts), kt = tiles_of(a.k);
    // the kernel's L1 (topk_moe_dm.cpp): alignment slack, the row windows, x, bias, p, the kept keys, the group scratch,
    // the two output rows, the float weights, zeros, the UINT16 ids row
    // (+ route_row_fast's bias, approximate and exact scores; + the column weights' staged face rows)
    const uint32_t l1_bytes = 64 + 4 * et * 128 + (a.k * 4 + 63) / 64 * 64 + (a.groups * 16 + 63) / 64 * 64 +
        3 * kt * 128 + 2048 + (kt * 64 + 63) / 64 * 64 + (a.fast ? 3 * et * 128 : 0) + (a.weights_column ? 2048 : 0) +
        (split > 1 ? 16 * split : 0);
    CreateCircularBuffer(prog, all, CircularBufferConfig(l1_bytes, {{tt::CBIndex::c_0, tt::DataFormat::UInt32}})
        .set_page_size(tt::CBIndex::c_0, l1_bytes));

    // the softmax's row sum cancels in the normalization unless the k-softmax reads the probabilities or the clamp can
    // bind: the normalized sum is at least the largest probability, which is at least 1 / E (an added epsilon always binds)
    const bool need_sum = a.gate == topk_moe_gate::softmax &&
        (!a.norm || a.weight_softmax || a.norm_add || (float) a.experts * a.clamp_min >= 0.5f);
    std::vector<uint32_t> ct{a.experts, a.k, et, kt, t.logits.dtype() == DataType::BFLOAT16 ? 1u : 0u,
                             static_cast<uint32_t>(a.gate), t.bias.has_value() ? 1u : 0u, a.weight_softmax ? 1u : 0u,
                             a.norm ? (a.norm_add ? 2u : 1u) : 0u, need_sum ? 1u : 0u, a.scaled ? 1u : 0u, a.groups, a.groups_used,
                             a.ids_rows_u16 ? 1u : 0u,
                             a.ids_rows_u16 ? (uint32_t) out[2].buffer()->aligned_page_size() : 0u, a.fast ? 1u : 0u};
    TensorAccessorArgs(*t.logits.buffer()).append_to(ct);
    TensorAccessorArgs(*(t.bias.has_value() ? t.bias->buffer() : t.logits.buffer())).append_to(ct);
    TensorAccessorArgs(*out[0].buffer()).append_to(ct);
    TensorAccessorArgs(*out[1].buffer()).append_to(ct);
    TensorAccessorArgs(*out[a.ids_rows_u16 ? 2 : 0].buffer()).append_to(ct);
    // GGML_METALIUM_TOPK_MOE_ZONES=1: the kernel's phase zones for the device profiler (diagnosis)
    static const bool zones = ggml_metalium_env_flag("GGML_METALIUM_TOPK_MOE_ZONES", false);
    KernelHandle dm = CreateMetaliumKernel(prog, "topk_moe_dm", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = ct,
        .defines = zones ? std::map<std::string, std::string>{{"TOPK_MOE_ZONES", "1"}} : std::map<std::string, std::string>{},
        .named_compile_args = {{"weights_column", a.weights_column ? 1u : 0u}, {"split", split}}});

    const std::vector<CoreCoord> cores = split > 1 ? corerange_to_cores(all, num_cores, true) : corerange_to_cores(all, num_cores);
    if (split > 1) {
        // every core reads the row; the first writes it (and the tail), the others send their ranges to it
        const uint32_t sem = CreateSemaphore(prog, all, 0);
        const CoreCoord root = device->worker_core_from_logical_core(cores.front());
        for (uint32_t c = 0; c < split; c++) {
            std::vector<uint32_t> ra = runtime_args(a, t, out, 0, 1, c == 0);
            ra.insert(ra.end(), {c, static_cast<uint32_t>(root.x), static_cast<uint32_t>(root.y), sem});
            SetRuntimeArgs(prog, dm, cores[c], ra);
        }
        return {std::move(prog), shared_variables_t{dm, cores}};
    }
    uint32_t done = 0;
    for (const CoreCoord & core : cores) {
        const uint32_t here = group_1.contains(core) ? rows_1 : rows_2;
        SetRuntimeArgs(prog, dm, core, runtime_args(a, t, out, done, done + here, done + here == rows));
        done += here;
    }
    return {std::move(prog), shared_variables_t{dm, cores}};
}

void TopkMoeProgramFactory::override_runtime_arguments(
    cached_program_t & cached, const operation_attributes_t & a, const tensor_args_t & t, tensor_return_value_t & out) {
    auto & prog = cached.program;
    const auto & shared = cached.shared_variables;
    for (const CoreCoord & core : shared.cores) {
        auto & ra = GetRuntimeArgs(prog, shared.dm, core);
        const std::vector<uint32_t> fresh = runtime_args(a, t, out, ra[4], ra[5], ra[9] != 0);
        for (size_t i = 0; i < fresh.size(); i++) {
            ra[i] = fresh[i];
        }
    }
}

} // namespace program

} // namespace topk_moe_device

topk_moe_result topk_moe(const Tensor & logits, const std::optional<Tensor> & bias,
                         const topk_moe_device::operation_attributes_t & attributes) {
    std::vector<ttnn::Tensor> out = ttnn::device_operation::detail::launch<topk_moe_device::TopkMoeDeviceOperation>(
        attributes, topk_moe_device::tensor_args_t{logits, bias});
    topk_moe_result result{std::move(out[0]), std::move(out[1]), std::nullopt};
    if (attributes.ids_rows_u16) {
        result.ids_rows_u16 = std::move(out[2]);
    }
    return result;
}

} // namespace ttggml
