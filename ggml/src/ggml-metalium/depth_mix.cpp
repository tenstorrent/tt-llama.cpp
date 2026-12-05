// SPDX-License-Identifier: MIT

#include "depth_mix.hpp"

#include <bit>
#include <cstdlib>
#include <vector>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "ggml-metalium-internal.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace {

constexpr uint32_t tile_side = tt::constants::TILE_HEIGHT;

bool dram_tiles(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && t.tensor_spec().tile().get_height() == tile_side &&
        t.tensor_spec().tile().get_width() == tile_side;
}

bool one_tile_row(const ttnn::Shape& s) {
    for (size_t d = 0; d + 2 < s.rank(); ++d) {
        if (s[d] != 1) {
            return false;
        }
    }
    return s.rank() >= 2 && s[-2] >= 1 && s[-2] <= tile_side;
}

} // namespace

const char * depth_mix_operand_refusal(const Tensor& x, const Tensor& q) {
    if (!dram_tiles(x) || !dram_tiles(q)) {
        return "the states and queries must be 32 x 32 tiles, DRAM interleaved";
    }
    if (x.dtype() != DataType::FLOAT32 && x.dtype() != DataType::BFLOAT16) {
        return "the states must be FLOAT32 or BFLOAT16";
    }
    if (q.dtype() != DataType::FLOAT32 && q.dtype() != DataType::BFLOAT16) {
        return "the queries must be FLOAT32 or BFLOAT16";
    }
    const auto xs = x.logical_shape(), qs = q.logical_shape();
    if (!one_tile_row(xs) || !one_tile_row(qs) || xs[-1] != qs[-1] || xs[-1] % tile_side != 0 || xs[-1] == 0) {
        return "the states must be [k, W] and the queries [nq, W], k and nq at most 32, W a multiple of 32";
    }
    return nullptr;
}

const char * depth_mix_inplace_refusal(const std::vector<Tensor>& states, const Tensor& q) {
    if (states.size() < 2 || states.size() > depth_mix_inplace_max_states) {
        return "2 to 16 states";
    }
    const Tensor& s0 = states[0];
    if (s0.dtype() != DataType::FLOAT32 && s0.dtype() != DataType::BFLOAT16) {
        return "the states must be FLOAT32 or BFLOAT16";
    }
    const uint32_t W = s0.logical_shape()[-1];
    for (const Tensor& s : states) {
        if (!dram_tiles(s) || s.dtype() != s0.dtype() || s.logical_shape()[-1] != W || s.logical_shape().volume() != W ||
            s.buffer()->num_pages() != W / tile_side) {
            return "every state must be one row of 32 x 32 tiles, DRAM interleaved, of the first's dtype and width";
        }
    }
    if (!dram_tiles(q) || (q.dtype() != DataType::FLOAT32 && q.dtype() != DataType::BFLOAT16) ||
        !one_tile_row(q.logical_shape()) || q.logical_shape()[-1] != W || W % tile_side != 0) {
        return "the queries must be [nq, W] tiles, DRAM interleaved, nq at most 32";
    }
    return nullptr;
}

namespace depth_mix_device {

namespace {
uint32_t states_of(const tensor_args_t& t) {
    return t.states.empty() ? t.x.logical_shape()[-2] : static_cast<uint32_t>(t.states.size());
}
}  // namespace

DepthMixDeviceOperation::program_factory_t DepthMixDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::DepthMixProgramFactory{};
}

void DepthMixDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = t.states.empty() ? depth_mix_operand_refusal(t.x, t.q) : depth_mix_inplace_refusal(t.states, t.q);
    TT_FATAL(refusal == nullptr && (a.out_dtype == DataType::FLOAT32 || a.out_dtype == DataType::BFLOAT16), "depth_mix: {}",
             refusal ? refusal : "the output must be BFLOAT16 or FLOAT32");
}

void DepthMixDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

DepthMixDeviceOperation::spec_return_value_t DepthMixDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return TensorSpec(ttnn::Shape({1, 1, t.q.logical_shape()[-2], t.x.logical_shape()[-1]}),
                      TensorLayout(a.out_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

DepthMixDeviceOperation::tensor_return_value_t DepthMixDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

// k, nq, scale and eps are runtime arguments: one program per (W, dtypes); in place also per k (one address a state)
ttsl::hash::hash_t DepthMixDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    if (t.states.empty()) {
        return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<DepthMixDeviceOperation>, a.out_dtype,
            t.x.dtype(), t.q.dtype(), t.x.logical_shape()[-1]);
    }
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<DepthMixDeviceOperation>, a.out_dtype,
        t.x.dtype(), t.q.dtype(), t.x.logical_shape()[-1], static_cast<uint32_t>(t.states.size()));
}

namespace program {

namespace {

// The group: the largest divisor of the W / 32 tile columns at most GGML_METALIUM_DEPTH_MIX_CORES (default 12) and the grid
uint32_t group_of(uint32_t w_tiles, uint32_t grid_cores) {
    static const uint32_t cap = [] {
        const char * v = std::getenv("GGML_METALIUM_DEPTH_MIX_CORES");
        const int n = v != nullptr ? std::atoi(v) : 12;
        return static_cast<uint32_t>(n >= 1 ? n : 1);
    }();
    uint32_t g = 1;
    for (uint32_t d = 1; d <= w_tiles && d <= cap && d <= grid_cores; ++d) {
        if (w_tiles % d == 0) {
            g = d;
        }
    }
    return g;
}

// 0 x, 1 q, 2 k, 3 nq, (4 col0, 5 w, 6 m), 7 the number of in-place states n, 8 .. 8 + n - 1 their addresses
void set_reader_operands(std::vector<uint32_t>& r, const tensor_args_t& t) {
    r[0] = static_cast<uint32_t>(t.x.buffer()->address());
    r[1] = static_cast<uint32_t>(t.q.buffer()->address());
    r[2] = states_of(t);
    r[3] = t.q.logical_shape()[-2];
    r[7] = static_cast<uint32_t>(t.states.size());
    for (size_t i = 0; i < t.states.size(); ++i) {
        r[8 + i] = static_cast<uint32_t>(t.states[i].buffer()->address());
    }
}

std::vector<uint32_t> compute_args(const operation_attributes_t& a, const tensor_args_t& t) {
    return {std::bit_cast<uint32_t>(a.scale), std::bit_cast<uint32_t>(a.eps),
            std::bit_cast<uint32_t>(1.0f / static_cast<float>(t.x.logical_shape()[-1]))};
}

} // namespace

DepthMixProgramFactory::cached_program_t DepthMixProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    using CB = tt::CBIndex;
    IDevice* device = t.x.device();
    const uint32_t w_tiles = t.x.logical_shape()[-1] / tile_side;
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t group = group_of(w_tiles, static_cast<uint32_t>(grid.x * grid.y)), w = w_tiles / group;
    const CoreRangeSet all_cores = num_cores_to_corerangeset(group, grid, true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, group, true);

    const tt::DataFormat x_format = datatype_to_dataformat_converter(t.x.dtype()),
                         q_format = datatype_to_dataformat_converter(t.q.dtype()),
                         o_format = datatype_to_dataformat_converter(a.out_dtype), f32 = tt::DataFormat::Float32;
    const uint32_t x_bytes = tt::tile_size(x_format), q_bytes = tt::tile_size(q_format), o_bytes = tt::tile_size(o_format),
                   f_bytes = tt::tile_size(f32);
    auto make_cb = [&](uint32_t index, uint32_t tiles, tt::DataFormat f, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, f}}).set_page_size(index, bytes));
    };
    // 0 the core's state tiles, 1 its query tiles (held: the states are read again by the output products);
    // root only: 2 identity, 3 ones in rows < k, 4 ones in columns < k (matmul operands), 5 keep (1 at rows < k, columns < nq),
    // 6 identity (unpacked to DEST), 7 S (DEST), 8 E (matmul), 9 E (DEST), 10 C^T (matmul), 11 G o I (matmul), 12 C to send,
    // 13 R (DEST), 15 the group's partials (core m's S in slot 2m, G in 2m + 1; matmul operands);
    // every core: 14 its partial S and G, 17 C as the root sent it, 16 out
    make_cb(CB::c_0, w, x_format, x_bytes);
    make_cb(CB::c_1, w, q_format, q_bytes);
    for (uint32_t index = 2; index <= 13; ++index) {
        make_cb(index, 1, f32, f_bytes);
    }
    make_cb(CB::c_14, 2, f32, f_bytes);
    make_cb(CB::c_15, 2 * group, f32, f_bytes);
    make_cb(CB::c_17, 1, f32, f_bytes);
    make_cb(CB::c_16, 2, o_format, o_bytes);
    // in place: 18 the face-row granules (64 B each: two a state a tile column) before they move to their rows
    const uint32_t n_states = static_cast<uint32_t>(t.states.size());
    if (n_states != 0) {
        const uint32_t scratch = n_states * w * 2 * 64 + 64;
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(scratch, {{CB::c_18, f32}}).set_page_size(CB::c_18, scratch));
    }
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (uint32_t index : {5u, 6u, 7u, 9u, 13u}) {
        unpack_to_dest[index] = UnpackToDestMode::UnpackToDestFp32;
    }
    const uint32_t partial_sem = CreateSemaphore(program, all_cores, 0);
    const uint32_t c_sem = CreateSemaphore(program, all_cores, 0);

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.q.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    KernelHandle reader = CreateMetaliumKernel(program, "depth_mix_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"x_bytes", x_bytes}, {"q_bytes", q_bytes}, {"group", group}, {"partial_sem", partial_sem},
                               {"c_sem", c_sem}, {"inplace", n_states != 0 ? 1u : 0u},
                               {"row_bytes", x_bytes / 64}}});
    KernelHandle writer = CreateMetaliumKernel(program, "depth_mix_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"o_bytes", o_bytes}, {"partial_sem", partial_sem}}});
    KernelHandle compute = CreateMetaliumKernel(program, "depth_mix_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false, .named_compile_args = {{"group", group}}});

    const CoreCoord root = device->worker_core_from_logical_core(cores[0]);
    std::vector<uint32_t> group_xy;
    for (const CoreCoord& c : cores) {
        const CoreCoord member = device->worker_core_from_logical_core(c);
        group_xy.push_back(static_cast<uint32_t>(member.x));
        group_xy.push_back(static_cast<uint32_t>(member.y));
    }
    const std::vector<uint32_t> c_args = compute_args(a, t);
    for (uint32_t m = 0; m < group; ++m) {
        const uint32_t col0 = m * w;
        std::vector<uint32_t> r(8 + n_states, 0u);
        r[4] = col0;
        r[5] = w;
        r[6] = m;
        set_reader_operands(r, t);
        if (m == 0) {
            r.insert(r.end(), group_xy.begin(), group_xy.end());
        }
        SetRuntimeArgs(program, reader, cores[m], r);
        SetRuntimeArgs(program, writer, cores[m], std::vector<uint32_t>{static_cast<uint32_t>(output.buffer()->address()), col0, w, m,
            static_cast<uint32_t>(root.x), static_cast<uint32_t>(root.y)});
        std::vector<uint32_t> c = c_args;
        c.push_back(w);
        c.push_back(m);
        SetRuntimeArgs(program, compute, cores[m], c);
    }
    return {std::move(program), shared_variables_t{reader, writer, compute, cores}};
}

void DepthMixProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    const std::vector<uint32_t> c = compute_args(a, t);
    for (const CoreCoord& core : vars.cores) {
        auto& reader = GetRuntimeArgs(program, vars.reader, core);
        reader[0] = static_cast<uint32_t>(t.x.buffer()->address());
        reader[1] = static_cast<uint32_t>(t.q.buffer()->address());
        reader[2] = states_of(t);
        reader[3] = t.q.logical_shape()[-2];
        for (size_t i = 0; i < t.states.size(); ++i) {
            reader[8 + i] = static_cast<uint32_t>(t.states[i].buffer()->address());
        }
        GetRuntimeArgs(program, vars.writer, core)[0] = static_cast<uint32_t>(output.buffer()->address());
        auto& compute = GetRuntimeArgs(program, vars.compute, core);
        for (size_t i = 0; i < c.size(); ++i) {
            compute[i] = c[i];
        }
    }
}

} // namespace program

} // namespace depth_mix_device

ttnn::Tensor depth_mix(const Tensor& x, const Tensor& q, float scale, float eps, DataType out_dtype) {
    return ttnn::device_operation::detail::launch<depth_mix_device::DepthMixDeviceOperation>(
        depth_mix_device::operation_attributes_t{scale, eps, out_dtype}, depth_mix_device::tensor_args_t{x, q, {}});
}

ttnn::Tensor depth_mix_inplace(const std::vector<Tensor>& states, const Tensor& q, float scale, float eps, DataType out_dtype) {
    return ttnn::device_operation::detail::launch<depth_mix_device::DepthMixDeviceOperation>(
        depth_mix_device::operation_attributes_t{scale, eps, out_dtype},
        depth_mix_device::tensor_args_t{states[0], q, states});
}

} // namespace ttggml
