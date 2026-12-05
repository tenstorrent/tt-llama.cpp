// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <variant>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// The per-head attention mask of a relative-position bias at one token (rel-bias-mask.hpp) as one program:
//   out[0, h, 0, j] = table[0, 0, h, ids[j]] - sinks[h] + mask[j]
// table [1, 1, H, P] (H <= 32), sinks [.., H] and mask [.., n] FLOAT32 or BFLOAT16 TILE; ids [.., n] INT32 or UINT32,
// ROW_MAJOR or TILE; all DRAM interleaved; n a multiple of 32. out [1, H, 1, n] TILE (FLOAT32 or BFLOAT16), each head's
// row 0 of its tile row (the other rows zero): the per-head mask flash attention reads. A unit is one 32-column block of
// the picks: the reader gathers the heads' 32 values (rows = heads) and forms the sink and mask tiles beside it, the
// compute takes G - S + M on the FP32 destination, the writer stores each head's row as row 0 of its output tile.
namespace ttggml {
using namespace ttnn;

namespace rel_bias_mask_device {

struct operation_attributes_t {
    tt::tt_metal::DataType out_dtype;
    // the decode SDPA's form: [1, 1, H, n] (rows = heads, other rows zero), times decode_scale, masked entries finite
    bool decode_form = false;
    float decode_scale = 1.0f;
    // the table folded in: table[h, p] = sum_k w[p, k] r[h, k] for p < W's rows, 0 beyond (up to `positions`); `table`
    // is then w [1, 1, Pw, K] and r [1, 1, H, K] (K at most 32)
    bool fold = false;
    uint32_t positions = 0;
};

struct tensor_args_t {
    const Tensor& table;
    const Tensor& sinks;
    const Tensor& ids;
    const Tensor& mask;
    const Tensor& r;   // the table again where not folded
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct RelBiasMaskProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        tt::tt_metal::CoreRangeSet all_cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct RelBiasMaskDeviceOperation {
    using operation_attributes_t = rel_bias_mask_device::operation_attributes_t;
    using tensor_args_t          = rel_bias_mask_device::tensor_args_t;
    using spec_return_value_t    = rel_bias_mask_device::spec_return_value_t;
    using tensor_return_value_t  = rel_bias_mask_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::RelBiasMaskProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace rel_bias_mask_device

// Why the operands are not ones rel_bias_mask takes, or nullptr where they are.
const char * rel_bias_mask_operand_refusal(const Tensor& table, const Tensor& sinks, const Tensor& ids, const Tensor& mask);
// The folded form's operands (w, r in place of the table).
const char * rel_bias_mask_fold_refusal(const Tensor& w, const Tensor& r, const Tensor& sinks, const Tensor& ids, const Tensor& mask,
                                        uint32_t positions);

// [1, H, 1, n] in out_dtype (FLOAT32 or BFLOAT16), or with `decode_form` the decode SDPA's [1, 1, H, n] mask: the values
// times decode_scale (1 / the softmax scale), -inf entries of the mask at -1e30 (exp still 0, but no k chunk wholly -inf).
ttnn::Tensor rel_bias_mask(const Tensor& table, const Tensor& sinks, const Tensor& ids, const Tensor& mask,
                           tt::tt_metal::DataType out_dtype, bool decode_form = false, float decode_scale = 1.0f);
// The same with the table folded in (rel_bias_mask_fold_refusal's operands): the reader gathers w's rows per block and the
// compute takes r w^T on the FPU into the FP32 destination.
ttnn::Tensor rel_bias_mask_folded(const Tensor& w, const Tensor& r, const Tensor& sinks, const Tensor& ids, const Tensor& mask,
                                  uint32_t positions, tt::tt_metal::DataType out_dtype, bool decode_form, float decode_scale);

} // namespace ttggml

struct ggml_backend_metalium_context;
struct ggml_metalium_rel_bias_mask_site;

// The fusion's run (compiler.cpp): the site's root written, through the program or per op.
void ggml_metalium_rel_bias_mask_run(ggml_backend_metalium_context * ctx, const ggml_metalium_rel_bias_mask_site & site);

// Whether flash attention's head-mask decode route (flash-attn.cpp) takes `fa` this pass.
bool ggml_metalium_head_mask_decode_takes(ggml_backend_metalium_context * ctx, const ggml_tensor * fa);
