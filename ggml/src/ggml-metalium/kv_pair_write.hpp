// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <tuple>
#include <variant>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// A layer's multi-token K and V rows written into their caches in place by one program (the kv_pair_write path): the
// contract of ttnn::experimental::indexed_fused_update_cache. The caches are [pages, heads, page_rows, head_dim] and the
// updates [1, heads, rows, head_dim], DRAM interleaved TILE of one 2- or 4-byte float dtype; the index is the [1, rows]
// INT32 ROW_MAJOR page of physical cache rows (page * page_rows + row), read by the kernel, so a captured trace replays
// with the rows the current pass uploaded. A negative row, or one past the cache, writes nothing; a later source row
// naming the same cache row wins. A source tile whose 32 rows land on 32 consecutive cache rows starting on a tile row
// moves as one tile write; any other row moves as its two face rows, as the reference op moves every row. Workers are
// (cache, head, width tile) columns spread over the grid, so a column's writes keep the source order.
namespace ttggml {
using namespace ttnn;

// The most rows one call takes: the index page is read whole into L1.
constexpr uint32_t KV_PAIR_WRITE_MAX_ROWS = 8192;

namespace kv_pair_write_device {

// single: one cache (cache2 / input2 are cache1 / input1 and only cache1's columns run): a K cache with no V partner.
struct operation_attributes_t {
    bool single = false;
};

struct tensor_args_t {
    const Tensor& cache1;
    const Tensor& input1;
    const Tensor& cache2;
    const Tensor& input2;
    const Tensor& index;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct KvPairWriteProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle dm;
        tt::tt_metal::CoreRangeSet all_cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(cached_program_t&, const operation_attributes_t&, const tensor_args_t&,
                                           tensor_return_value_t&);
};

} // namespace program

struct KvPairWriteDeviceOperation {
    using operation_attributes_t = kv_pair_write_device::operation_attributes_t;
    using tensor_args_t          = kv_pair_write_device::tensor_args_t;
    using spec_return_value_t    = kv_pair_write_device::spec_return_value_t;
    using tensor_return_value_t  = kv_pair_write_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::KvPairWriteProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static std::tuple<operation_attributes_t, tensor_args_t> invoke(
        const Tensor& cache1, const Tensor& input1, const Tensor& cache2, const Tensor& input2, const Tensor& index,
        bool single = false);
};

} // namespace kv_pair_write_device

// Why kv_pair_write cannot take these operands, or nullptr where it can (the caller keeps the reference op otherwise).
const char * kv_pair_write_refusal(const Tensor& cache1, const Tensor& input1, const Tensor& cache2, const Tensor& input2,
                                   const Tensor& index);

// Writes both updates into their caches in place; returns cache1.
ttnn::Tensor kv_pair_write(const Tensor& cache1, const Tensor& input1, const Tensor& cache2, const Tensor& input2,
                           const Tensor& index);

// The same program over one cache: a multi-token K write with no V partner (an MLA cache), in place. Refused as
// kv_pair_write_refusal(cache, input, cache, input, index) refuses.
ttnn::Tensor kv_single_write(const Tensor& cache, const Tensor& input, const Tensor& index);

} // namespace ttggml
