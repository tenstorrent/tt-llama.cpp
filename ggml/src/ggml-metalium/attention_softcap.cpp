// SPDX-License-Identifier: MIT

#include "attention_softcap.hpp"

#include "ggml-metalium-internal.hpp"
#include "metalium-log.hpp"
#include "kv-cache.hpp"

#include "fmt/base.h"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/data_movement/concat/concat.hpp"
#include "ttnn/operations/data_movement/repeat/repeat.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/normalization/softmax/softmax.hpp"
#include "ttnn/types.hpp"

#include <tt_stl/small_vector.hpp>

#include <algorithm>
#include <vector>

namespace {

// Rows [begin, end) of `tensor` along dim 2 (a tile-aligned slice); the tensor itself when that is every row.
ttnn::Tensor row_range(const ttnn::Tensor & tensor, uint32_t begin, uint32_t end) {
    const std::array<uint32_t, 4> shape = tensor.logical_shape().to_array_4D();
    if (begin == 0 && end == shape[2]) {
        return tensor;
    }
    return ttnn::slice(tensor,
        ttsl::SmallVector<uint32_t>{0, 0, begin, 0},
        ttsl::SmallVector<uint32_t>{shape[0], shape[1], end, shape[3]},
        ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
}

} // namespace

ttnn::Tensor metalium_flash_attn_softcap_device(
        ttnn::IDevice * device,
        const ttnn::Tensor & q,
        const ttnn::Tensor & k,
        const ttnn::Tensor & v,
        const std::optional<ttnn::Tensor> & mask,
        float scale,
        float logit_softcap,
        uint32_t chunk_rows) {
    GGML_ASSERT(device != nullptr && logit_softcap != 0.0f && chunk_rows > 0);
    const std::array<uint32_t, 4> q_shape = q.logical_shape().to_array_4D();
    const std::array<uint32_t, 4> k_shape = k.logical_shape().to_array_4D();
    const std::array<uint32_t, 4> v_shape = v.logical_shape().to_array_4D();
    const uint32_t batch = q_shape[0];
    const uint32_t q_heads = q_shape[1];
    const uint32_t q_tokens = q_shape[2];
    const uint32_t head_dim = q_shape[3];
    const uint32_t kv_heads = k_shape[1];
    const uint32_t kv_len = k_shape[2];
    const uint32_t head_dim_v = v_shape[3];
    // The route's rules (ggml_metalium_softcap_refusal): whole tiles on both contractions, GQA groups.
    GGML_ASSERT(k_shape[0] == batch && k_shape[3] == head_dim &&
        v_shape[0] == batch && v_shape[1] == kv_heads && v_shape[2] == kv_len);
    GGML_ASSERT(kv_heads > 0 && q_heads % kv_heads == 0 && head_dim % 32 == 0 && kv_len % 32 == 0);
    const uint32_t group = q_heads / kv_heads;
    const uint32_t rows = group * q_tokens;
    GGML_ASSERT(chunk_rows == rows || chunk_rows % 32 == 0);

    // The q heads grouped per KV head, [B, NQ, Sq, D] -> [B, KVH, G * Sq, D], in ggml's head order (q head h
    // attends KV head h / G, ops.cpp flash_attn_ext: ik2 = iq2 / rk2): a view when Sq is whole tiles, a copy
    // with zero-filled tile padding otherwise. K and V are then read once per chunk.
    const ttnn::Tensor q_grouped = group == 1
        ? q
        : ttnn::reshape(q, ttnn::Shape({batch, kv_heads, rows, head_dim}), std::nullopt, PadValue{0.0f});
    // The mask over the grouped rows: one shared over the heads repeats G times along the rows (its one row at
    // one query token broadcasts in the add instead, binary_ng's ROW_B), one per head regroups like q. Both then
    // broadcast over the batch and the KV heads in the add.
    std::optional<ttnn::Tensor> mask_grouped;
    if (mask.has_value()) {
        const std::array<uint32_t, 4> mask_shape = mask->logical_shape().to_array_4D();
        GGML_ASSERT(mask_shape[0] == 1 && (mask_shape[1] == 1 || mask_shape[1] == q_heads) &&
            mask_shape[2] == q_tokens && mask_shape[3] == kv_len);
        if (group == 1 || (mask_shape[1] == 1 && q_tokens == 1)) {
            mask_grouped = *mask;
        } else if (mask_shape[1] == 1) {
            mask_grouped = ttnn::repeat(*mask, ttnn::Shape({1, 1, group, 1}));
        } else {
            mask_grouped = ttnn::reshape(*mask, ttnn::Shape({1, kv_heads, rows, kv_len}), std::nullopt, PadValue{0.0f});
        }
    }

    // HiFi4 with fp32 destination accumulation in both matmuls: the node asks GGML_PREC_F32 and the stock
    // matmul is right with it (the sdpa_decode kernel's combine is not: make_attention_compute_kernel_config).
    const ttnn::WormholeComputeKernelConfig compute{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = false
    };

    // The softmax: exact exp and FLOAT32 accumulation of the row sums.
    const ttnn::WormholeComputeKernelConfig softmax_compute{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = false
    };

    std::vector<ttnn::Tensor> outputs;
    for (uint32_t begin = 0; begin < rows; begin += chunk_rows) {
        const uint32_t end = std::min(rows, begin + chunk_rows);
        // scores^T = K q^T, [B, KVH, n_kv, rows]: K is read as stored and the small q block is the operand
        // transposed; back to [B, KVH, rows, n_kv] for the row softmax. The scores stay FLOAT32 through the
        // softcap, the mask and the softmax: before the scale they reach the hundreds, where a BFLOAT16 step is
        // a whole unit.
        ttnn::Tensor x = ttnn::operations::matmul::matmul(
            k, ttnn::transpose(row_range(q_grouped, begin, end), -2, -1),
            /*transpose_a=*/false, /*transpose_b=*/false,
            /*memory_config=*/std::nullopt, /*dtype=*/tt::tt_metal::DataType::FLOAT32, /*program_config=*/std::nullopt,
            /*activation=*/std::nullopt, compute);
        x = ttnn::transpose(x, -2, -1);
        // ggml-cpu's order (ops.cpp flash_attn_ext): the scale folded with 1 / softcap, tanh, softcap, the
        // mask, then the softmax over the keys.
        x = ttnn::multiply(x, scale / logit_softcap);
        x = ttnn::tanh(x);
        x = ttnn::multiply(x, logit_softcap);
        if (mask_grouped.has_value()) {
            const std::array<uint32_t, 4> mask_rows = mask_grouped->logical_shape().to_array_4D();
            x = ttnn::add(x, mask_rows[2] == rows ? row_range(*mask_grouped, begin, end) : *mask_grouped,
                          tt::tt_metal::DataType::FLOAT32);
        }
        x = ttnn::typecast(ttnn::softmax(x, 3, std::nullopt, softmax_compute, /*numeric_stable=*/true),
                           tt::tt_metal::DataType::BFLOAT16);
        outputs.push_back(ttnn::operations::matmul::matmul(
            x, v,
            /*transpose_a=*/false, /*transpose_b=*/false,
            /*memory_config=*/std::nullopt, /*dtype=*/std::nullopt, /*program_config=*/std::nullopt,
            /*activation=*/std::nullopt, compute));
    }
    ttnn::Tensor out = outputs.size() == 1 ? outputs.front() : ttnn::concat(outputs, 2);

    // [B, KVH, G * Sq, Dv] back to ggml's [Dv, NQ, Sq, B], which is [B, Sq, NQ, Dv]: one row merge for one
    // query token; the head regroup and the token / head swap otherwise.
    if (q_tokens == 1) {
        return ttnn::reshape(out, ttnn::Shape({batch, 1, q_heads, head_dim_v}));
    }
    if (group > 1) {
        out = ttnn::reshape(out, ttnn::Shape({batch, q_heads, q_tokens, head_dim_v}), std::nullopt, PadValue{0.0f});
    }
    return ttnn::transpose(out, 1, 2);
}

void metalium_flash_attn_softcap(
        ggml_backend_metalium_context * ctx,
        ggml_tensor * dst,
        const ggml_metalium_attention_signature & sig) {
    GGML_ASSERT(ctx != nullptr && ctx->device != nullptr && dst != nullptr && dst->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT(sig.logit_softcap != 0.0f && sig.kv_heads > 0 && sig.q_heads % sig.kv_heads == 0);
    // The canonical operands as realized (ggml ne[] reversed): q [B, NQ, Sq, D], k / v [B, KVH, n_kv, D] (a
    // cache view through its device plan, the rows the unfused chain reads), mask [1, 1 | NQ, Sq, n_kv].
    const ttnn::Tensor q = metalium_attention_kernel_operand(*realize_ggml_view(dst->src[0]), "q", dst->src[0]);
    const ttnn::Tensor k = *realize_ggml_view(dst->src[1]);
    const ttnn::Tensor v = *realize_ggml_view(dst->src[2]);
    std::optional<ttnn::Tensor> mask;
    if (dst->src[3] != nullptr) {
        mask = *realize_ggml_view(dst->src[3]);
    }
    const uint32_t rows = sig.q_tokens * (sig.q_heads / sig.kv_heads);
    const std::optional<uint32_t> chunk_rows = ggml_metalium_softcap_chunk_rows(
        sig.streams, sig.kv_heads, rows, sig.kv_len, sig.device.dram_bytes);
    GGML_ASSERT(chunk_rows.has_value() && "the route admitted a softcap node whose scores exceed the working-set budget");

    ttnn::Tensor out = metalium_flash_attn_softcap_device(
        ctx->device, q, k, v, mask, sig.scale, sig.logit_softcap, *chunk_rows);
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(dst->extra), reshape_tt_tensor_into_ggml(out, dst));

    if (metalium_kv_trace_enabled()) {
        metalium_log(GGML_LOG_LEVEL_INFO,
            "METALIUM_KV attention op=softcap q_tokens={} n_kv={} q_heads={} kv_heads={} head_dim={} head_dim_v={} "
            "softcap={} scale={} rows={} chunk_rows={} mask={} host_kv_bytes=0",
            sig.q_tokens, sig.kv_len, sig.q_heads, sig.kv_heads, sig.head_dim_q, sig.head_dim_v,
            sig.logit_softcap, sig.scale, rows, *chunk_rows, mask.has_value() ? 1 : 0);
    }
}
