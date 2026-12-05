// SPDX-License-Identifier: MIT

#pragma once

// The softcap attention lowering (route softcap, compute-policy.hpp): a FLASH_ATTN_EXT node with logit_softcap != 0
// composed from stock ops in ggml-cpu's order, on the prefill and the decode branch alike. Neither SDPA op takes a
// softcap term, so the fused routes cannot.

#include "ggml.h"
#include "compute-policy.hpp"

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include <cstdint>
#include <optional>

struct ggml_backend_metalium_context;

// Device side.
//   q              [B, NQ, Sq, D]     BF16 TILE in DRAM (the canonical q as realized)
//   k              [B, KVH, n_kv, D]  BF16 TILE in DRAM; NQ a multiple of KVH, D and n_kv whole tiles
//   v              [B, KVH, n_kv, Dv]
//   mask           [1, 1 | NQ, Sq, n_kv] BF16 TILE (the additive mask, zeros and -inf), or none
//   chunk_rows     query rows per chunk: all G * Sq rows or a tile multiple
// Per chunk: scores^T = K q^T over the rows grouped per KV head, transposed back, then softcap * tanh(scores * scale /
// softcap) + mask, the row softmax and P V; HiFi4 with fp32 accumulation in both matmuls. Returns [B, Sq, NQ, Dv].
ttnn::Tensor metalium_flash_attn_softcap_device(
    ttnn::IDevice * device,
    const ttnn::Tensor & q,
    const ttnn::Tensor & k,
    const ttnn::Tensor & v,
    const std::optional<ttnn::Tensor> & mask,
    float scale,
    float logit_softcap,
    uint32_t chunk_rows);

// The softcap route for one FLASH_ATTN_EXT node: realizes the canonical operands, runs the device side and stores the result on the node.
void metalium_flash_attn_softcap(
    ggml_backend_metalium_context * ctx,
    ggml_tensor * dst,
    const ggml_metalium_attention_signature & sig);
