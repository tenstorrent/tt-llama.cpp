// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "compute-policy.hpp"
#include "kv-cache-plan.hpp"

struct ggml_metalium_tp_upload;

namespace ttnn {
class Tensor;
}

namespace tt::tt_metal {
class IDevice;
class MemoryConfig;
class TensorSpec;
namespace distributed {
class MeshDevice;
}
}

struct ggml_backend_metalium_context;
struct ggml_metalium_attention_switches;
struct ggml_metalium_decode_lowering;
struct ggml_metalium_device_facts;
struct MetaliumKvCacheState;
struct MetaliumKvGraphPlan;
struct MetaliumKvPositionInput;

// VIEW/RESHAPE/TRANSPOSE/PERMUTE alias their source without computing; every other node computes and reads its sources.
inline bool metalium_is_lazy_alias(const ggml_tensor * tensor) {
    return tensor != nullptr &&
        (tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE ||
         tensor->op == GGML_OP_TRANSPOSE || tensor->op == GGML_OP_PERMUTE);
}

// A CONT/DUP/CPY holds a copy of its source's values, so its type admission follows the source.
inline const ggml_tensor * metalium_kv_lineage(const ggml_tensor * tensor) {
    return tensor != nullptr &&
        (tensor->op == GGML_OP_CONT || tensor->op == GGML_OP_DUP || tensor->op == GGML_OP_CPY)
        ? tensor->src[0] : tensor;
}

// ---- Persistent leaves
// A persistent leaf is plain device memory in ggml order until graph_compute adopts it, at the first graph whose uses show
// it to be a KV root or recurrent store the device holds: then one [streams, heads, capacity, head_dim] BF16 cache (a Q8_0
// or Q4_0 root: its decoder records, kv_quant.hpp) or one [1, rows, row_width / 32, 32] row fold (FLOAT32 for F32 rows). The leaf's extra owns that state; aliases reach it
// through view_src.

// The kind a leaf is held as: plain for any tensor that is no adopted leaf.
ggml_metalium_leaf_kind metalium_leaf_kind(const ggml_tensor * leaf);
// Whether a plain leaf is a KV root or recurrent store a step showed and the device holds plain.
bool metalium_leaf_plain_state(const ggml_tensor * leaf);
// Whether a leaf holds a KV root's or a recurrent store's state: adopted, judged so, or not judged by a step yet.
bool metalium_leaf_holds_state(const ggml_tensor * leaf);

// plain, not judged -> plain, judged: what the first step that uses the leaf shows of it (`shown`). A KV root or store
// shown keeps an F32 type's precision: made FLOAT32 from `image`, else widened from the existing copy (exact).
void metalium_leaf_judge(ggml_tensor * leaf, ggml_metalium_leaf_kind shown, tt::tt_metal::distributed::MeshDevice * mesh,
    const std::vector<std::byte> & image);

// plain -> kv or store: the device storage is made from `image`, the leaf's ggml bytes (empty: zeros), and replaces the
// plain copy. A KV root's cache holds on each chip the heads `placement` gives it; a store's row fold holds the slice of
// every row `store_split` gives it. An allocator refusal throws and leaves the leaf plain.
void metalium_leaf_adopt(ggml_tensor * leaf, const ggml_metalium_leaf_form & form, const ggml_metalium_split_state & placement,
    tt::tt_metal::distributed::MeshDevice * mesh, const std::vector<std::byte> & image,
    const ggml_metalium_tp_upload * store_split = nullptr);

// An adopted recurrent store's row fold made again from `image` as `split` lays it over the mesh.
void metalium_store_refold(ggml_tensor * leaf, tt::tt_metal::distributed::MeshDevice * mesh, const std::vector<std::byte> & image,
    const ggml_metalium_tp_upload & split);

// An adopted KV root's cache as `placement` lays it over the mesh, values carried over through the root's host image.
// True for a new device allocation (readers of the old one are stale); false when not adopted or already so placed.
bool metalium_kv_place(const ggml_tensor * root, const ggml_metalium_split_state & placement);
// The state behind a tensor's storage leaf, nullptr when that leaf is no adopted KV root.
std::shared_ptr<MetaliumKvCacheState> metalium_kv_state(const ggml_tensor * tensor);
// The heads each chip's cache holds of a root placed as `placement` on `mesh`: all of them, or one slice of the split.
ggml_metalium_kv_root_geometry metalium_kv_held_geometry(const ggml_metalium_kv_root_geometry & root, const ggml_metalium_split_state & placement,
    ggml_metalium_mesh_shape mesh);
// The geometry `leaf` reads its root's cache in: the root's own (MetaliumKvCacheState::image), or for a tensor-parallel
// shadow's twin one chip's heads (::geometry).
const ggml_metalium_kv_root_geometry & metalium_kv_leaf_geometry(const MetaliumKvCacheState & state, const ggml_tensor * leaf);
// The host values of a FLASH_ATTN_EXT node's K/V row lists (src[5], I32 [n_rows, slices]); false when none are held.
bool metalium_rows_values(const ggml_tensor * rows, std::vector<int32_t> & values);
// The adopted KV root behind a tensor (for a SET_ROWS, the root it writes), else nullptr.
const ggml_tensor * metalium_kv_root(const ggml_tensor * tensor);
// The adopted recurrent store behind a tensor, else nullptr.
const ggml_tensor * metalium_rs_root(const ggml_tensor * tensor);
// Either, the resource the ordering hazards key on.
const ggml_tensor * metalium_state_root(const ggml_tensor * tensor);
// The update a SET_ROWS writes into its adopted root.
bool metalium_kv_update_of(const ggml_tensor * node, ggml_metalium_kv_update * update);

// ---- The K/V writer

// What bounds a KV write on a device: one core's L1 budget, the compute grid (one core per stream and head group), and
// GGML_METALIUM_KV_GENERAL for the general forms (several streams, more than one tile row of heads, off-tile head_dim).
struct metalium_kv_writer_limits {
    uint32_t l1_budget_bytes;
    uint32_t grid_cores;
    ggml_metalium_arch_switch general;
    const ggml_metalium_admission * admission = nullptr;
    // Q8_0 / Q4_0 roots: one Blackhole chip (the GGUF decoder reads them; no tensor-parallel split).
    bool quantized = false;
};
metalium_kv_writer_limits metalium_kv_writer_limits_for(const tt::tt_metal::IDevice & device);
bool metalium_kv_general_on(const ggml_metalium_admission & admission);

// Why the K/V writer does not hold a root of this geometry and type, nullptr when it does.
const char * metalium_kv_root_refusal(const ggml_metalium_kv_root_geometry & root, ggml_type type, const metalium_kv_writer_limits & limits);
// Why it does not take this SET_ROWS into a root of `root`'s geometry, nullptr when it does.
const char * metalium_kv_update_refusal(const ggml_tensor * node, const ggml_metalium_kv_root_geometry & root,
    const metalium_kv_writer_limits & limits);

// The multi-token pair writer: ttnn::experimental::indexed_fused_update_cache, one program writing a layer's K and V rows.
// Contract: two caches [pages, heads, rows_per_page, head_dim] BF16 TILE interleaved (rows_per_page and head_dim multiples
// of 32; pages = streams); two packed inputs [1, heads, rows, head_dim] BF16 TILE, 1 <= rows <= 256; one [1, n] INT32
// ROW_MAJOR index of physical rows page * rows_per_page + row (negative skips); one TensorTopology label. Longer updates
// are written in chunks of GGML_METALIUM_KV_FUSED_CHUNK_ROWS rows (policy-attention.hpp), each with its own index page, or
// on the kv_pair_write path as one kv_pair_write program (kv_pair_write.hpp) of up to GGML_METALIUM_KV_PAIR_WRITE_MAX_ROWS.

// GGML_METALIUM_KV_PAIR_WRITE (read once): unset takes the device's kv_pair_write verdict, 1 one program, 0 the chunks.
ggml_metalium_arch_switch metalium_kv_pair_write_switch();

// GGML_METALIUM_KV_FUSED (read once): unset takes the device's kv_fused_default verdict, 1 pairs, 0 keeps per-token paged_update_cache.
ggml_metalium_arch_switch metalium_kv_fused_switch();

// Why the KV SET_ROWS nodes `first` < `second` of one graph do not form one fused write, or nullptr when they do: both
// write several rows into two distinct roots of one geometry (head_dim and capacity multiples of 32) at the same decoded
// positions, with no node between them reading either root.
const char * metalium_kv_fused_pair_refusal(const ggml_cgraph * cgraph, int first, int second);

// The placement paged_update_cache reads a one-step update [1, users, heads_per_user, head_dim] from: one TILE shard of one
// tile row per user in the L1 of one core each.
tt::tt_metal::MemoryConfig metalium_kv_update_input_memory_config(
    const ggml_metalium_kv_writer_geometry & geometry,
    uint32_t head_dim,
    uint32_t grid_x,
    uint32_t grid_y);
bool metalium_kv_update_input_placed(const tt::tt_metal::TensorSpec & spec, uint32_t users);

// The head tensor whose tiles a KV write's rows are (reached through whole aliases), in the root's heads; nullptr
// otherwise (a copied or padded row, a computed source).
const ggml_tensor * metalium_kv_update_heads(const ggml_tensor * node, const ggml_metalium_kv_update & update);

// Why the K/V writer relays the source through row-major instead of reading the head tensor's tiles, nullptr when it reads
// them. `paired`: the fused pair writer, which takes the update whole.
const char * metalium_kv_update_tiled_refusal(const ggml_tensor * node, const ggml_metalium_kv_update & update, bool paired);

// ---- Graph entry and execution

// The allocation epoch: a compute-buffer reset starts one, and a root's decode writer binding counts only under the epoch
// it was made in.
void metalium_kv_next_allocation_epoch();
uint64_t metalium_kv_allocation_epoch();
// The root's decode writer (one row in each stream it selects) bound under the current epoch, else null.
const MetaliumKvPositionInput * metalium_kv_bound_writer(const MetaliumKvCacheState * state);
// "none", "current" or "stale", for the logs.
const char * metalium_kv_binding_state(const MetaliumKvCacheState * state);

// The structure metalium_kv_prepare_graph reads: KV writers with head tensors and readers, FLASH_ATTN_EXT nodes with signatures.
MetaliumKvGraphPlan metalium_kv_graph_plan(const ggml_cgraph * cgraph);

// Host bookkeeping for every pass of a graph before any device work: each KV writer's ids are decoded into its index pages
// on `mesh` (an update the writer cannot take fails the graph), a one-token head tensor read only by its writer is placed in
// the writer's shard, adjacent multi-token writers pair onto the fused op, each decode FLASH_ATTN_EXT is proven from its
// mask's host shadow, and the rows the writers fill are marked populated. `kept`: the structure of an equal earlier graph.
enum ggml_status metalium_kv_prepare_graph(
    const ggml_cgraph * cgraph,
    const ggml_metalium_attention_switches & switches,
    const ggml_metalium_device_facts & device,
    tt::tt_metal::distributed::MeshDevice * mesh,
    const MetaliumKvGraphPlan * kept = nullptr);
// After the node loop: no pair writer still parks an update.
void metalium_kv_finish_graph(const ggml_cgraph * cgraph);
// After a node loop that ended on a fault: an update a pair writer parked is dropped.
void metalium_kv_fail_graph(const ggml_cgraph * cgraph);
// The K/V reason a pass prepared under `plan` runs eagerly, or null.
const char * metalium_kv_trace_exclusion_reason(const ggml_cgraph * cgraph, const MetaliumKvGraphPlan & plan);
// The lowering and sliding window the proof gave each FLASH_ATTN_EXT of `plan`, in plan order (window 0: none). A trace
// replays a capture only on the lowerings it was captured with.
std::vector<ggml_metalium_decode_lowering> metalium_kv_decode_lowerings(const ggml_cgraph * cgraph, const MetaliumKvGraphPlan & plan);
bool metalium_execute_kv_update(ggml_backend_metalium_context * ctx, ggml_tensor * node);
// A write into a Q8_0 / Q4_0 root of llama's attention rotation of its rows (the rotation inert): the rotation and the
// quantize from the rotation's input.
bool metalium_execute_kv_rotated_update(ggml_backend_metalium_context * ctx, ggml_tensor * node, const ggml_tensor * rotation);
// The [S, H, capacity, head_dim] BFLOAT16 values a root's readers take: its cache, or for a Q8_0 / Q4_0 root rows [0, rows)
// of streams [first_stream, first_stream + streams) dequantized into the next of its two scratch tensors (rows past them
// hold what an earlier reader left).
const ttnn::Tensor & metalium_kv_values(MetaliumKvCacheState & state, uint32_t rows, uint32_t first_stream, uint32_t streams);
std::shared_ptr<ttnn::Tensor> metalium_realize_kv_view(const ggml_tensor * tensor);
void metalium_clear_kv_cache(MetaliumKvCacheState & state);

// ---- State IO

// A whole-root upload through the root or a flat alias; false for any other range.
bool metalium_upload_kv_tensor(tt::tt_metal::distributed::MeshDevice * device, ggml_tensor * tensor, const void * data, size_t offset,
    size_t size);
// Any byte range of a root through any alias. A token-major root is served in the token rows covering the range, a
// transposed V in the elements covering it, through the host mirror; a partial row or element write reads it first. Written
// rows are staged and flushed as tile rows when a write moves to another root, before a read, and in metalium_kv_flush_pending.
void metalium_read_kv_range(const ggml_tensor * tensor, void * data, size_t offset, size_t size);
void metalium_write_kv_range(tt::tt_metal::distributed::MeshDevice * device, const ggml_tensor * tensor, const void * data, size_t offset,
    size_t size);
// Write every staged row and upload every patched mirror, then drop the mirrors: before any device use of a cache.
void metalium_kv_flush_pending();

// GGML_METALIUM_KV_TRACE: one METALIUM_KV line per write (op=, rows=, chunks=, source=) and per fused split.
bool metalium_kv_trace_enabled();
