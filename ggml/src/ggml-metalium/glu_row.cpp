// SPDX-License-Identifier: MIT

#include "glu_row.hpp"

#include <algorithm>
#include <variant>
#include <vector>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/types.hpp"
#include "config.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace {

constexpr uint32_t side = 32;

struct GluRowDeviceOperation {
    struct operation_attributes_t {
        MemoryConfig output_memory_config;
    };

    struct tensor_args_t {
        const ttnn::Tensor & gate;
        const ttnn::Tensor & up;
    };

    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = ttnn::Tensor;

    struct ProgramFactory {
        struct shared_variables_t {
            KernelHandle reader;
            KernelHandle writer;
            std::vector<CoreCoord> cores;
        };
        using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

        static cached_program_t create(const operation_attributes_t &, const tensor_args_t &, tensor_return_value_t &);
        static void override_runtime_arguments(cached_program_t &, const operation_attributes_t &, const tensor_args_t &,
                                               tensor_return_value_t &);
    };

    using program_factory_t = std::variant<ProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t &, const tensor_args_t &) { return ProgramFactory{}; }

    static void validate_on_program_cache_miss(const operation_attributes_t &, const tensor_args_t & args) {
        const char * reason = ttggml::glu_row_refusal(args.gate, args.up);
        TT_FATAL(reason == nullptr, "glu_row: {}", reason != nullptr ? reason : "");
    }

    static void validate_on_program_cache_hit(const operation_attributes_t & attrs, const tensor_args_t & args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t & attrs, const tensor_args_t & args) {
        return TensorSpec(args.gate.logical_shape(),
                          TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), attrs.output_memory_config));
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t & attrs, const tensor_args_t & args) {
        return ttnn::create_device_tensor(compute_output_specs(attrs, args), args.gate.device());
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t & attrs, const tensor_args_t & args) {
        return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<GluRowDeviceOperation>,
                                                          args.gate.tensor_spec(), args.up.tensor_spec(),
                                                          attrs.output_memory_config);
    }
};

GluRowDeviceOperation::ProgramFactory::cached_program_t GluRowDeviceOperation::ProgramFactory::create(
        const operation_attributes_t &, const tensor_args_t & args, tensor_return_value_t & dst) {
    Program program = CreateProgram();
    IDevice * device = args.gate.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t tiles = args.gate.logical_shape()[-1] / side;
    // at most 16 tiles a core (the operand buffers hold a core's tiles at once)
    uint32_t ncores = std::min(tiles, static_cast<uint32_t>(grid.x * grid.y));
    const uint32_t per = (tiles + ncores - 1) / ncores;
    ncores = (tiles + per - 1) / per;
    const CoreRangeSet all = num_cores_to_corerangeset(ncores, grid, /*row_wise=*/true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all, ncores, /*row_wise=*/true);

    const tt::DataFormat bf16 = tt::DataFormat::Float16_b;
    const uint32_t tile = tt::tile_size(bf16);
    // c_0 gate, c_1 up: the core's tiles at once (one read barrier); c_16 output: two tiles
    for (const uint32_t cb : {0u, 1u}) {
        MakeCircularBuffer(program, all, static_cast<tt::CBIndex>(cb), per * tile, tile, bf16);
    }
    MakeCircularBuffer(program, all, tt::CBIndex::c_16, 2 * tile, tile, bf16);
    std::vector<uint32_t> reader_args;
    TensorAccessorArgs(*args.gate.buffer()).append_to(reader_args);
    TensorAccessorArgs(*args.up.buffer()).append_to(reader_args);
    const KernelHandle reader = CreateMetaliumKernel(program, "glu_row_reader", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_args});
    std::vector<uint32_t> writer_args;
    TensorAccessorArgs(*dst.buffer()).append_to(writer_args);
    const KernelHandle writer = CreateMetaliumKernel(program, "glu_row_writer", all, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_args});
    const KernelHandle compute = CreateMetaliumKernel(program, "glu_row_compute", all, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .math_approx_mode = false, .compile_args = {}});

    for (uint32_t i = 0; i < cores.size(); i++) {
        const uint32_t begin = std::min(i * per, tiles), end = std::min(begin + per, tiles);
        SetRuntimeArgs(program, reader, cores[i], std::vector<uint32_t>{
            (uint32_t) args.gate.buffer()->address(), (uint32_t) args.up.buffer()->address(), begin, end});
        SetRuntimeArgs(program, compute, cores[i], std::vector<uint32_t>{begin, end});
        SetRuntimeArgs(program, writer, cores[i], std::vector<uint32_t>{(uint32_t) dst.buffer()->address(), begin, end});
    }
    return {std::move(program), shared_variables_t{reader, writer, cores}};
}

void GluRowDeviceOperation::ProgramFactory::override_runtime_arguments(
        cached_program_t & cached_program, const operation_attributes_t &, const tensor_args_t & args, tensor_return_value_t & dst) {
    for (const CoreCoord & core : cached_program.shared_variables.cores) {
        auto & r = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.reader, core);
        r[0] = (uint32_t) args.gate.buffer()->address();
        r[1] = (uint32_t) args.up.buffer()->address();
        auto & w = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.writer, core);
        w[0] = (uint32_t) dst.buffer()->address();
    }
}

}  // namespace

const char * ttggml::glu_row_refusal(const ttnn::Tensor & gate, const ttnn::Tensor & up) {
    for (const ttnn::Tensor * t : {&gate, &up}) {
        if (t->storage_type() != ttnn::StorageType::DEVICE || t->buffer() == nullptr || t->layout() != Layout::TILE ||
            t->dtype() != DataType::BFLOAT16 || t->tensor_spec().tile().get_height() != side ||
            (t->is_sharded() && t->memory_config().memory_layout() != TensorMemoryLayout::WIDTH_SHARDED)) {
            return "gate and up are not interleaved or width-sharded BFLOAT16 TILE tensors on the device";
        }
    }
    const ttnn::Shape g = gate.logical_shape();
    const uint32_t cores = gate.device()->compute_with_storage_grid_size().x * gate.device()->compute_with_storage_grid_size().y;
    if (g[-1] / side > 16 * cores) {
        return "more than 16 tiles a core";
    }
    if (g != up.logical_shape() || g.volume() != g[-1] || g[-1] % side != 0 || gate.buffer()->num_pages() != g[-1] / side ||
        up.buffer()->num_pages() != g[-1] / side) {
        return "gate and up are not one row of whole tiles";
    }
    return nullptr;
}

ttnn::Tensor ttggml::glu_row_swiglu(const ttnn::Tensor & gate, const ttnn::Tensor & up, const MemoryConfig & output_memory_config) {
    return ttnn::device_operation::launch<GluRowDeviceOperation>(GluRowDeviceOperation::operation_attributes_t{output_memory_config},
                                                                 GluRowDeviceOperation::tensor_args_t{gate, up});
}
