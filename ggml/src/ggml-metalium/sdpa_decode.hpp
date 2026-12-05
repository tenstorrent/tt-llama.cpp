// SPDX-License-Identifier: MIT

#pragma once

// Cache-backed decode attention lowerings over KV roots, called by the FLASH_ATTN_EXT dispatcher once it has resolved the K/V roots.

#include "ggml.h"
#include "decode_mask.hpp"

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include <cstdint>
#include <optional>
#include <vector>

struct ggml_backend_metalium_context;

// Device side of the explicit-mask decode: one call of one user over one stream of the caches. Presents only the k
// chunks of that stream that hold a visible row (`plan`) to scaled_dot_product_attention_decode with is_causal=false
// and the mask repeated over the query heads. Runs at HiFi4 without fp32 dest accumulation: with it the non-causal
// kernel returned wrong values for one mask.
//   q_decode          [1, 1, NQ, D] BF16 in DRAM, the stream's query
//   k_cache, v_cache  [S, NKV, capacity, D] BF16 TILE in DRAM, capacity >= rows
//   mask              [1, 1, 1, rows] BF16 TILE, one column per physical row of the stream
//   sink              the decode sink layout [NQ, 1] (sink / scale), or none; uncalibrated here, admitted only under
//                     GGML_METALIUM_DECODE_WINDOW
// Returns [1, 1, NQ, D].
ttnn::Tensor metalium_sdpa_decode_explicit_mask_device(
    ttnn::IDevice * device,
    const ttnn::Tensor & q_decode,
    const ttnn::Tensor & k_cache,
    const ttnn::Tensor & v_cache,
    uint32_t stream,
    const ttnn::Tensor & mask,
    const ggml_metalium_explicit_decode_row_plan & plan,
    const std::optional<const ttnn::Tensor> & sink,
    float scale);

// Explicit-mask decode for one FLASH_ATTN_EXT node over its streams [first_stream, first_stream + ns): one device call
// per stream, mask row b and written row b against stream first_stream + b. Each stream re-runs the value-level
// analyzer and the written-row and K/V row-validity checks; a violation aborts, since metalium_kv_prepare_graph proved
// the same facts beforehand, so it is a bookkeeping bug.
//   q                 canonical decode Q view, ne = [D, 1, NQ, ns]
//   mask_values       FP32 host shadow of the mask, one row of Sk values per stream
//   key_rows_valid    physical rows populated in K (index = stream * capacity + row); value_rows_valid likewise for V
//   written_rows      the physical row of each stream written by this step's writers, which must be visible in its row
//                     (a bounded cache wraps, so it is not the logical position)
// Returns [1, ns, NQ, D]. The presented chunks follow the mask values, so a pass through this lowering must not be
// captured as a trace or replayed.
ttnn::Tensor metalium_sdpa_decode_explicit_mask(
    ggml_backend_metalium_context * ctx,
    const ggml_tensor * q,
    const ttnn::Tensor & k_cache,
    const ttnn::Tensor & v_cache,
    const ggml_tensor * mask,
    const std::vector<float> & mask_values,
    const std::vector<bool> & key_rows_valid,
    const std::vector<bool> & value_rows_valid,
    uint32_t first_stream,
    const std::vector<int32_t> & written_rows,
    const std::optional<const ttnn::Tensor> & sink,
    float scale);

// The static explicit-mask lowering (explicit_static, a window wrapped around the cache): the node's streams over every
// row of the caches, the mask read on the device (floored to GGML_METALIUM_DECODE_STATIC_MASK_FLOOR, padded to the
// capacity, repeated over the query heads), is_causal=false. One call of S users when the node reads every stream, else
// one call per stream. Nothing depends on the mask values or the window's phase, so a pass is captured and replayed like
// a causal one. Returns [1, ns, NQ, Dv].
ttnn::Tensor metalium_sdpa_decode_window_static(
    ggml_backend_metalium_context * ctx,
    const ggml_tensor * q,
    const ttnn::Tensor & k_cache,
    const ttnn::Tensor & v_cache,
    const ggml_tensor * mask,
    uint32_t first_stream,
    const std::optional<const ttnn::Tensor> & sink,
    float scale);

// One-token FLASH_ATTN_EXT over per-slice K/V rows (rows_pass::paged): one paged sdpa_decode call whose user s * KVH + h
// is KV head h of slice s, over K and V as pages of 32 rows of one KV head through `page_table` [users, pages], under the
// mask rows [slices, 1, 1, pages * 32] (BF16 ROW_MAJOR, divided by the scale, floored). Both inputs are written before the
// pass (metalium_kv_prepare_graph), so a pass is captured and replayed like a causal one. is_causal=false, HiFi4 with fp32
// dest accumulation (GGML_METALIUM_ROWS_DECODE_FP32_DEST). Returns [1, slices, NQ, Dv].
ttnn::Tensor metalium_sdpa_decode_rows_paged(
    ggml_backend_metalium_context * ctx,
    const ggml_tensor * node,
    const ttnn::Tensor & page_table,
    const ttnn::Tensor & mask_rows,
    uint32_t k_chunk,
    uint32_t max_cores_per_head,
    float scale);

// The node on the CPU, for a pass neither device lowering takes (decode_pass::host): the ggml-cpu FLASH_ATTN_EXT kernel
// over build_attn_mha's operand views rebuilt on the host, one graph over all ns streams. The dispatcher reads the
// operands back and uploads the result.
//   node       the FLASH_ATTN_EXT node: q [D, 1, NQ, ns], k and v [D, rows, KVH, ns], mask [rows, 1, 1, ns]
//   q          the query values in the view's order (D fastest, then NQ heads, then streams)
//   k_type, v_type  each root's type (F32, F16 or BF16); k_rows and v_rows hold, per stream, `rows` token rows of KVH * D values
//   mask       the mask's host shadow, one row of `rows` values per stream (-inf hides a row, others are added)
//   sinks      one logit per query head, or empty
// Returns the node's F32 result [D, NQ, 1, ns].
std::vector<float> metalium_flash_attn_host(
    const ggml_tensor * node,
    const std::vector<float> & q,
    ggml_type k_type,
    const void * k_rows,
    ggml_type v_type,
    const void * v_rows,
    const std::vector<float> & mask,
    const std::vector<float> & sinks);
