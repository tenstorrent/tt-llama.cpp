// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <tuple>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

#include "ggml.h"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

// A Q8_0 or Q4_0 KV cache on the device: the cache's ggml bytes as the GGUF decoder's records (gguf-pack.hpp), one
// record per 32 cache rows by 32 channels, record (T, kt) at page T * (width / 32) + kt of a [1, 1, records, record
// bytes / 4] UINT32 ROW_MAJOR DRAM tensor. The host converts with gguf_pack / gguf_unpack, so every host read and write
// sees the exact ggml bytes.
namespace ttggml {
using namespace ttnn;

bool kv_quant_type(ggml_type type);

// The records of `rows` cache rows of `width` channels: from the cache's ggml bytes, or zeros when `bytes` is null.
Tensor kv_quant_records(tt::tt_metal::distributed::MeshDevice * device, ggml_type type, uint32_t rows, uint32_t width,
                        const void * bytes);
// The cache's ggml bytes written into `records` in place (a captured trace keeps its address).
void kv_quant_records_write(const Tensor & records, ggml_type type, uint32_t rows, uint32_t width, const void * bytes);
// The cache's ggml bytes, read back from the first chip.
std::vector<uint8_t> kv_quant_records_read(const Tensor & records, ggml_type type, uint32_t rows, uint32_t width);

namespace kv_quant_write_device {

struct operation_attributes_t {
    ggml_type type;
    uint32_t width;   // channels a row
    uint32_t n_rows;  // cache rows the records hold
    uint32_t groups;  // record rows split over items: item g * width / 32 + kt takes the record rows T % groups == g
    bool jobs;        // items to cores, rows over all five RISC-V cores (kvq_jobs.h); else items to both DM cores
};

struct tensor_args_t {
    const Tensor & rows;     // [1, 1, tokens, width] BFLOAT16 or FLOAT32 TILE, DRAM interleaved
    const Tensor & index;    // [1, tokens] INT32 ROW_MAJOR: the cache row of each token, negative to skip
    const Tensor & records;  // written in place (also the op output)
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

namespace program {

struct KvQuantWriteProgramFactory {
    struct shared_variables_t {
        std::vector<tt::tt_metal::KernelHandle> loaders;  // the kernels with runtime args (the shared ones first)
        std::vector<CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
    static cached_program_t create(const operation_attributes_t &, const tensor_args_t &, tensor_return_value_t &);
    static void override_runtime_arguments(cached_program_t &, const operation_attributes_t &, const tensor_args_t &,
                                           tensor_return_value_t &);
};

}  // namespace program

struct KvQuantWriteDeviceOperation {
    using operation_attributes_t = kv_quant_write_device::operation_attributes_t;
    using tensor_args_t = kv_quant_write_device::tensor_args_t;
    using spec_return_value_t = kv_quant_write_device::spec_return_value_t;
    using tensor_return_value_t = kv_quant_write_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::KvQuantWriteProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_hit(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_miss(const operation_attributes_t &, const tensor_args_t &);
    static spec_return_value_t compute_output_specs(const operation_attributes_t &, const tensor_args_t &);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t &, const tensor_args_t &);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t &, const tensor_args_t &);
};

}  // namespace kv_quant_write_device

namespace kv_quant_read_device {

struct operation_attributes_t {
    ggml_type type;
    uint32_t rows;          // cache rows per stream to read, from row 0
    uint32_t first_stream;
    uint32_t streams;
};

struct tensor_args_t {
    const Tensor & records;
    const Tensor & out;  // [S, H, capacity, head_dim] BFLOAT16 TILE, DRAM interleaved, written in place
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

namespace program {

struct KvQuantReadProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader, writer;
        std::vector<CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
    static cached_program_t create(const operation_attributes_t &, const tensor_args_t &, tensor_return_value_t &);
    static void override_runtime_arguments(cached_program_t &, const operation_attributes_t &, const tensor_args_t &,
                                           tensor_return_value_t &);
};

}  // namespace program

struct KvQuantReadDeviceOperation {
    using operation_attributes_t = kv_quant_read_device::operation_attributes_t;
    using tensor_args_t = kv_quant_read_device::tensor_args_t;
    using spec_return_value_t = kv_quant_read_device::spec_return_value_t;
    using tensor_return_value_t = kv_quant_read_device::tensor_return_value_t;
    using program_factory_t = std::variant<program::KvQuantReadProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_hit(const operation_attributes_t &, const tensor_args_t &);
    static void validate_on_program_cache_miss(const operation_attributes_t &, const tensor_args_t &);
    static spec_return_value_t compute_output_specs(const operation_attributes_t &, const tensor_args_t &);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t &, const tensor_args_t &);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t &, const tensor_args_t &);
};

}  // namespace kv_quant_read_device

// Dequantizes rows [0, rows) of streams [first_stream, first_stream + streams) of a cache's records into `out`, the
// cache's [S, H, capacity, head_dim] BFLOAT16 TILE form (heads of head_dim channels), in place; other rows keep their
// values. Returns `out`.
Tensor kv_quant_read(const Tensor & records, const Tensor & out, ggml_type type, uint32_t rows, uint32_t first_stream,
                     uint32_t streams);

// Quantizes each token row of `rows` into the cache row `index` names, as ggml's CPU backend quantizes (kvq_block.h).
// The rows are DRAM interleaved [1, 1, tokens, width] TILE, BFLOAT16 or FLOAT32; returns `records`.
Tensor kv_quant_write(const Tensor & rows, const Tensor & index, const Tensor & records, ggml_type type, uint32_t width,
                      uint32_t n_rows);

}  // namespace ttggml
