// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <tuple>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// Input [.., M, K] (M tile rows) x store [K, N], the backend's DRAM-sharded weight store ([K, N] in transposed tiles,
// width-sharded over the DRAM banks, a bank's shard row-major [K][shard]). Every bank gets readers_per_bank workers: its
// optimal reader core and the cores east of it in its row, so the bank's data runs one row link on NOC 0. Per group of
// `rows` input tile rows a worker reads the group's K tiles a row, then streams its share of the bank's columns, `chunk`
// columns by k_block K rows a block (three blocks a ring, two in flight), and writes each rows x chunk block of the result
// to the output's pages. No worker waits for another, unlike ttnn's DRAM-sharded program (multicast in0, whole share of N
// in L1). The output is interleaved, [.., M, N].
namespace ttggml {
using namespace ttnn;

namespace bank_stream_matmul_device {

struct operation_attributes_t {
    uint32_t n_tiles;            // the output's columns; the store's columns past them are padding
    uint32_t readers_per_bank;
    uint32_t k_block;
    uint32_t chunk;
    uint32_t rows;               // input tile rows a pass over the weight; 2 runs the destination in full-sync mode
    DataType output_dtype;
    MemoryConfig output_memory_config;
    tt::tt_metal::MathFidelity math_fidelity;
    bool fp32_dest_acc_en;
    bool math_approx_mode;
};

struct tensor_args_t {
    const Tensor& input;
    const Tensor& store;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct BankStreamMatmulProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        std::vector<CoreCoord> workers;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const operation_attributes_t&,
        const tensor_args_t&,
        tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&,
        const operation_attributes_t&,
        const tensor_args_t&,
        tensor_return_value_t&);
};

} // namespace program

struct BankStreamMatmulDeviceOperation {
    using operation_attributes_t = bank_stream_matmul_device::operation_attributes_t;
    using tensor_args_t          = bank_stream_matmul_device::tensor_args_t;
    using spec_return_value_t    = bank_stream_matmul_device::spec_return_value_t;
    using tensor_return_value_t  = bank_stream_matmul_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::BankStreamMatmulProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    // The operand addresses are runtime arguments: a re-uploaded store or a new input reuses the program.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static std::tuple<operation_attributes_t, tensor_args_t> invoke(
        const Tensor& input, const Tensor& store, const operation_attributes_t& attributes);
};

} // namespace bank_stream_matmul_device

// The reader cores, bank-major: each DRAM bank's optimal reader on NOC 0, then the readers_per_bank - 1 cores east of it.
std::vector<CoreCoord> bank_stream_readers(tt::tt_metal::IDevice* device, uint32_t readers_per_bank);

// The readers every bank gets: its optimal reader and the free cores east of it up to the grid edge or another bank's
// reader, the fewest over the banks.
uint32_t bank_stream_readers_per_bank(tt::tt_metal::IDevice* device);

ttnn::Tensor bank_stream_matmul(
    const Tensor& input, const Tensor& store, const bank_stream_matmul_device::operation_attributes_t& attributes);

} // namespace ttggml
