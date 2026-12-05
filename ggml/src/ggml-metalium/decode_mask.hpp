// SPDX-License-Identifier: MIT

#pragma once

// Semantic analysis of GGML_OP_FLASH_ATTN_EXT decode masks for the cache-backed TTNN decode lowerings, derived from typed
// graph metadata and mask values (never tensor names). Pulls in no TTNN types, so it is unit-testable without a device.

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

// Geometry rejections, from the TTNN sdpa_decode validator (see decode_mask.cpp).
enum class ggml_metalium_decode_mask_reject : uint8_t {
    NONE = 0,
    QUERY_LENGTH,  // decode requires Sq == 1
    HEAD_DIM,      // head dim must be a positive multiple of the tile width
    HEAD_RATIO,    // query heads must be a positive multiple of kv heads
    SEQUENCE,      // K rows must be a positive multiple of the k-chunk size
    SUBBLOCK,      // the kernel's matmul subblocks must cover the query-head tiles at the k chunk
};

// K-chunk size the explicit-mask decode lowering passes to TTNN; admission and the lowering must agree on it.
constexpr uint32_t GGML_METALIUM_SDPA_DECODE_K_CHUNK = 32;

// Most cores the decode lowerings let TTNN spend on one KV head. The tree reduction has a fixed round limit, and without a
// program config it spends the whole grid: one KV head on a 110-core grid gets 110 cores and tt-metal aborts.
constexpr uint32_t GGML_METALIUM_SDPA_DECODE_MAX_CORES_PER_HEAD = 64;
// The causal decode program's default cap on Blackhole (flash-attn.cpp, GGML_METALIUM_SDPA_DECODE_CORES_PER_HEAD).
constexpr uint32_t GGML_METALIUM_SDPA_DECODE_BLACKHOLE_CORES_PER_HEAD = 8;
// The fewest KV heads the default cap applies to (GQA, not MLA).
constexpr uint32_t GGML_METALIUM_SDPA_DECODE_CAP_MIN_KV_HEADS = 4;
// Cap on max_cores_per_head_batch of the paged decode call over K/V rows.
constexpr uint32_t GGML_METALIUM_ROWS_DECODE_MAX_CORES_PER_HEAD = 16;

// fp32 destination accumulation of both decode calls, and the destination tiles the program factory takes for it (4 with
// it, 8 without).
constexpr bool GGML_METALIUM_SDPA_DECODE_FP32_DEST = false;
constexpr uint32_t GGML_METALIUM_SDPA_DECODE_DST_TILES = GGML_METALIUM_SDPA_DECODE_FP32_DEST ? 4 : 8;
// The paged decode call over K/V rows accumulates in fp32, as the prefill SDPA it stands in for: BF16 accumulation loses
// the precision a model with large logits needs.
constexpr bool GGML_METALIUM_ROWS_DECODE_FP32_DEST = true;
constexpr uint32_t GGML_METALIUM_ROWS_DECODE_DST_TILES = GGML_METALIUM_ROWS_DECODE_FP32_DEST ? 4 : 8;

// The program factory splits each matmul's output into subblocks by integer division: w = min(width, dst) tiles wide and
// min(PNHt, dst / w) of the PNHt = ceil(query_heads / 32) query-head tiles high when w is the whole width, else one tile
// high. A remainder leaves output rows the matmul never writes and the compute kernel waits for them forever (device
// hang). The output matmul's width is V's head_dim in tiles; the QK^T matmul's is the k chunk in tiles, whose compute
// granularities must also be powers of two.
bool ggml_metalium_sdpa_decode_output_splits(uint32_t query_heads, uint32_t head_dim_v,
    uint32_t dst_tiles = GGML_METALIUM_SDPA_DECODE_DST_TILES);
bool ggml_metalium_sdpa_decode_k_chunk_splits(uint32_t query_heads, uint32_t k_chunk_rows,
    uint32_t dst_tiles = GGML_METALIUM_SDPA_DECODE_DST_TILES);

// The smallest k chunk from 32 rows up to the wrapper's own that the QK^T subblocks take; every such chunk divides the
// capacity. 0 when none does, or when the output subblocks do not cover the query heads.
uint32_t ggml_metalium_sdpa_decode_subblock_k_chunk(uint32_t head_dim_v, uint32_t query_heads, uint32_t capacity);

// Bytes of circular buffers one sdpa_decode program allocates statically per core for the operands this backend passes
// (BF16 Q, K, V and output; no attention sink, no paging; the causal call carries an INT32 position tensor per user, the
// explicit call a BF16 mask; a sliding window adds the window mask buffer). The MLA call reads V as the first head_dim_v
// columns of K. tt-metal refuses a program whose total plus the L1 allocator base exceeds l1_size_per_core.
uint32_t ggml_metalium_sdpa_decode_cb_bytes(
    uint32_t head_dim,
    uint32_t head_dim_v,
    uint32_t query_heads,
    uint32_t k_chunk_rows,
    uint32_t cores_per_head,
    uint32_t batch,
    bool causal,
    bool window);

// Cores the factory spends on one (user, KV head) of a `batch`-user call under `cap` cores per head: the grid split over
// the users, then over their KV heads, at least one.
uint32_t ggml_metalium_sdpa_decode_cores_per_head(
    uint32_t grid_cores,
    uint32_t kv_heads,
    uint32_t cap,
    uint32_t batch);

// k_chunk_size for the causal decode call of `batch` users over a cache of `capacity` rows on `grid_cores`, with
// `l1_budget` = l1_size_per_core - allocator base. 0 keeps the wrapper's own chunk (largest power-of-two divisor of the
// capacity, at most 512) whenever its program fits; otherwise the smallest chunk from 32 rows up to the wrapper's that the
// QK^T subblocks take and that fits; nullopt when neither fits and the node stays on the CPU. Zero device facts leave the
// wrapper's chunk unchecked (tests only). `window` sizes the program for a sliding window.
std::optional<uint32_t> ggml_metalium_causal_decode_k_chunk(
    uint32_t head_dim,
    uint32_t head_dim_v,
    uint32_t query_heads,
    uint32_t kv_heads,
    uint32_t batch,
    uint32_t grid_cores,
    uint32_t capacity,
    uint32_t l1_budget,
    bool window);

// The causal program for `l1_budget`: the chunk above at the full cores-per-head cap while that program fits, otherwise
// the smallest chunk the subblocks take on fewer cores per KV head (cap halved until the cross-core reduction buffers
// fit). nullopt when one core per head does not fit either or no chunk is left. Admission asks with the empty bank so a
// node's route does not depend on live L1; dispatch asks again with the bank less the live L1 buffers.
struct ggml_metalium_causal_decode_program {
    uint32_t k_chunk;         // 0: the wrapper's chunk
    uint32_t cores_per_head;  // the max_cores_per_head_batch cap to pass
};

std::optional<ggml_metalium_causal_decode_program> ggml_metalium_causal_decode_program_for(
    uint32_t head_dim,
    uint32_t head_dim_v,
    uint32_t query_heads,
    uint32_t kv_heads,
    uint32_t batch,
    uint32_t grid_cores,
    uint32_t capacity,
    uint32_t l1_budget,
    bool window);

const char * ggml_metalium_decode_mask_reject_name(ggml_metalium_decode_mask_reject reject);

// Geometry admission for the unpaged explicit-mask decode call, derived from the TTNN validator rules. Q, K and V head
// dims are equal by ggml construction. One call per stream, each of one user over that stream's rows.
ggml_metalium_decode_mask_reject ggml_metalium_explicit_decode_geometry_reject(
    int64_t head_dim,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t query_length,
    int64_t sequence_length);

struct ggml_metalium_explicit_decode_mask_summary {
    uint32_t first_visible;
    uint32_t last_visible;
    uint32_t visible_count;
};

// Explicit decode masks are passed directly to TTNN. The summary admits an additive mask of visible zeroes and masked
// negative infinities with at least one visible row; anything else has no summary and `reason` says why (a value that is
// neither 0 nor -inf, an all-masked row, or a shape that is not one row of n_kv columns).
std::optional<ggml_metalium_explicit_decode_mask_summary>
ggml_metalium_analyze_explicit_decode_mask(
    const std::vector<float> & values,
    const int64_t ne[GGML_MAX_DIMS],
    const char ** reason = nullptr);

// Cache rows the explicit lowering presents to TTNN: every k chunk that holds a visible row, as runs of consecutive
// chunks in cache order, starting after the longest run of empty chunks counted around the end of the cache (a tie goes to
// the gap across the end, so a wrapped window is presented tail then head). The TTNN decode kernel needs every presented
// chunk to hold a visible row: a core whose first chunk is all -inf seeds its running max with -inf and outputs NaN. In a
// cache shared by several sequences a sequence's cells form several runs, so the plan counts chunks, not runs.
struct ggml_metalium_explicit_decode_row_range {
    uint32_t begin;  // inclusive, k-chunk aligned
    uint32_t end;    // exclusive, k-chunk aligned
};

struct ggml_metalium_explicit_decode_row_plan {
    std::vector<ggml_metalium_explicit_decode_row_range> ranges;
    uint32_t total_rows = 0;  // sum of the range lengths; a k-chunk multiple
};

// values.size() must be a k-chunk multiple (see ggml_metalium_explicit_decode_geometry_reject) and hold a visible row.
ggml_metalium_explicit_decode_row_plan ggml_metalium_plan_explicit_decode_rows(
    const std::vector<float> & values);

// The mask is indexed by physical row of one stream: values[i] is cache row first_row + i. Every row that is not -inf
// must have been populated in both K and V; masked stale rows are harmless.
bool ggml_metalium_explicit_decode_mask_rows_valid(
    const std::vector<float> & values,
    const std::vector<bool> & key_rows,
    const std::vector<bool> & value_rows,
    size_t first_row = 0);

// The static explicit-mask decode call (a window wrapped around the cache): every row presented, the mask floored on the
// device to this finite value in place of -inf, so one call shape serves any mask and a pass is trace-eligible. A chunk
// whose rows are all masked then seeds its running max with a finite value and contributes exp(floor - max) = 0 at the
// merge, where -inf would give NaN. Far below any attention logit, and finite in BFLOAT16.
constexpr float GGML_METALIUM_DECODE_STATIC_MASK_FLOOR = -1.0e4f;

// A decode node's mask as the graph builds it: an uploaded leaf, or one reached from uploaded leaves through value-moving
// or rounding ops (VIEW, RESHAPE, PERMUTE, TRANSPOSE, CONT, DUP, CPY, GET_ROWS). A layer reading its mask as GET_ROWS of
// the output rows casts it to F16. `leaves` gets every leaf the values come from; false when some op is not in the set.
bool ggml_metalium_decode_mask_leaves(const ggml_tensor * mask, std::vector<const ggml_tensor *> & leaves);

// The values of `mask` in row-major order, followed through the ops above from the leaves' values (`leaf_values` fills a
// leaf's values, false when unknown). An out-of-range row index, unknown leaf or foreign op gives false.
bool ggml_metalium_follow_decode_mask(
    const ggml_tensor * mask,
    const std::function<bool(const ggml_tensor * leaf, std::vector<float> & values)> & leaf_values,
    std::vector<float> & values);

// --- FLASH_ATTN_EXT over K/V rows (ggml_flash_attn_ext_rows) ---
// src[5] is an I32 [n_rows, slices] list per q slice: mask column i of slice s reads cache row rows[s * n_rows + i];
// negative entries are padding with -inf mask entries.

// Pages of GGML_METALIUM_ROWS_PAGE_ROWS cache rows (one tile row): the paged decode call reads a slice's pages only. The
// page count is padded to GGML_METALIUM_ROWS_PAGE_GRANULE pages (256 rows), so any k chunk up to 256 rows divides it.
constexpr uint32_t GGML_METALIUM_ROWS_PAGE_ROWS = 32;
constexpr uint32_t GGML_METALIUM_ROWS_PAGE_GRANULE = 8;

// The first row of a list that is one ascending run of cache rows followed by padding: rows[i] = start + i for i < length,
// rows[i] < 0 after. nullopt for any other list.
std::optional<uint32_t> ggml_metalium_rows_run_start(const int32_t * rows, uint32_t n_rows);

// The paged decode call over the lists of one pass. The cache of kv_heads heads of head_pages pages each is viewed as
// kv_heads * head_pages pages of one KV head, and user s * kv_heads + h of the call is KV head h of slice s. Its pages are
// the distinct pages holding a row of slice s's list in ascending order, then its first page again up to `pages` (padding
// the mask hides). The mask row of slice s holds, at column 32 j + r, the list entry's value for row r of page j divided
// by the scale (the kernel adds the mask before scaling), and the floor elsewhere.
struct ggml_metalium_rows_pages {
    uint32_t pages = 0;                 // per user, a GGML_METALIUM_ROWS_PAGE_GRANULE multiple
    std::vector<int32_t> page_table;    // [slices * kv_heads, pages]
    std::vector<float> mask;            // [slices, pages * GGML_METALIUM_ROWS_PAGE_ROWS]
};

// rows and mask are [slices, n_rows]; nullopt with a reason for a row at or past kv_heads' pages, a row named twice in one
// list, a padding entry the mask shows, a NaN, or a slice that shows no row.
std::optional<ggml_metalium_rows_pages> ggml_metalium_rows_pages_for(
    const int32_t * rows,
    const float * mask,
    uint32_t n_rows,
    uint32_t slices,
    uint32_t kv_heads,
    uint32_t head_pages,
    float scale,
    const char ** reason = nullptr);

// k_chunk_size of the paged decode call: the largest of 256, 128, 64 and 32 rows the QK^T subblocks take for
// `group_heads` q heads per user and whose program fits `l1_budget` (0: unchecked) with the page table's stick of `pages`
// entries; 0 when none does.
// The paged call's program: its k chunk and the max_cores_per_head_batch it passes (halved while no chunk fits); k_chunk 0
// when none fits.
struct ggml_metalium_rows_decode_program {
    uint32_t k_chunk = 0;
    uint32_t max_cores_per_head = 0;
};
ggml_metalium_rows_decode_program ggml_metalium_rows_decode_program_for(
    uint32_t head_dim,
    uint32_t head_dim_v,
    uint32_t group_heads,
    uint32_t users,
    uint32_t grid_cores,
    uint32_t pages,
    uint32_t l1_budget);
uint32_t ggml_metalium_rows_decode_k_chunk(
    uint32_t head_dim,
    uint32_t head_dim_v,
    uint32_t group_heads,
    uint32_t users,
    uint32_t grid_cores,
    uint32_t pages,
    uint32_t l1_budget);

// The dense [slices, tokens, kv_len] form of a rows mask over cache rows [0, kv_len): each shown entry at its row, -inf
// elsewhere. nullopt for a row at or past kv_len.
std::optional<std::vector<float>> ggml_metalium_rows_dense_mask(
    const int32_t * rows,
    const float * mask,
    uint32_t n_rows,
    uint32_t tokens,
    uint32_t slices,
    uint32_t kv_len);
