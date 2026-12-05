// SPDX-License-Identifier: MIT

#pragma once

#include "policy-footprint.hpp"

// The prefill SDPA's rules on the K and V widths, for a KEY/VALUE pair and for flash_mla_prefill (V is the first
// head_dim_v columns of each K row): whole tiles (no padding on head_dim), V at most as wide as K; the L1 fit is
// checked by the route (ggml_metalium_sdpa_prefill_cb_bytes). q and k share one width. nullptr admits.
inline const char * ggml_metalium_sdpa_prefill_head_dim_refusal(uint32_t head_dim_k, uint32_t head_dim_v)
{
    if (head_dim_k == 0 || head_dim_k % 32 != 0 || head_dim_v == 0 || head_dim_v % 32 != 0) {
        return "k and v head_dim must be multiples of 32: the prefill op does not pad head_dim";
    }
    if (head_dim_v > head_dim_k) {
        return "v head_dim must not exceed k head_dim: the MLA prefill op reads V as the first head_dim_v columns of each K row";
    }
    return nullptr;
}

// The head dim the prefill SDPA runs a KEY/VALUE pair at: the wider of k and v, rounded up to whole tiles. q, k and v are zero
// padded to it, which adds nothing to q.k or to the weighted sum of v; the result is the first head_dim_v columns.
inline uint32_t ggml_metalium_sdpa_prefill_padded_head_dim(uint32_t head_dim_k, uint32_t head_dim_v)
{
    return (std::max(head_dim_k, head_dim_v) + 31) / 32 * 32;
}

struct ggml_metalium_prefill_sdpa_chunks {
    uint32_t q_chunk;
    uint32_t k_chunk;
};

// Circular-buffer bytes of the mask-path program with fp32 destination accumulation, in bf16 tiles: Q, K, V and the
// mask (double buffered; V head_dim_v wide), two out_im and the output, the row statistics (max_A, max_B, exp_max_diff
// in bf16; sum_A, sum_B in fp32), the sink column, scale and identity plus one spare; QK^T in fp32 tiles.
inline uint32_t ggml_metalium_sdpa_prefill_cb_bytes(uint32_t head_dim, uint32_t head_dim_v, uint32_t q_chunk, uint32_t k_chunk) {
    constexpr uint32_t tile = 32 * 32 * 2;
    const uint32_t dht = head_dim / 32;
    const uint32_t vdht = head_dim_v / 32;
    const uint32_t sqc = q_chunk / 32;
    const uint32_t skc = k_chunk / 32;
    return tile * (2 * sqc * dht + 2 * skc * dht + 2 * skc * vdht + 4 * sqc * skc + 3 * sqc * vdht + 8 * sqc + 3);
}

// Each chunk is the smallest power of two >= its token count, at most GGML_METALIUM_SDPA_PREFILL_MAX_CHUNK (the kernel
// pads each axis up to its chunk); the pair shrinks together until the program fits l1_budget. 32x32 is the kernel's
// default and never refused here: the route refuses a width pair whose 32x32 program does not fit.
inline ggml_metalium_prefill_sdpa_chunks ggml_metalium_prefill_sdpa_chunks_for(
        uint32_t head_dim,
        uint32_t head_dim_v,
        uint32_t q_tokens,
        uint32_t kv_len,
        uint32_t l1_budget) {
    const auto chunk_for = [](uint32_t tokens) {
        uint32_t chunk = 32;
        while (chunk < GGML_METALIUM_SDPA_PREFILL_MAX_CHUNK && chunk < tokens) {
            chunk *= 2;
        }
        return chunk;
    };
    ggml_metalium_prefill_sdpa_chunks chunks{chunk_for(q_tokens), chunk_for(kv_len)};
    while ((chunks.q_chunk > 32 || chunks.k_chunk > 32) &&
           ggml_metalium_sdpa_prefill_cb_bytes(head_dim, head_dim_v, chunks.q_chunk, chunks.k_chunk) > l1_budget) {
        if (chunks.k_chunk >= chunks.q_chunk && chunks.k_chunk > 32) {
            chunks.k_chunk /= 2;
        } else {
            chunks.q_chunk /= 2;
        }
    }
    return chunks;
}

constexpr uint32_t GGML_METALIUM_SDPA_PREFILL_TUNED_MAX_K_CHUNK = 512;
// ttnn's streaming SDPA program (BF16 destination) can hang the device when K spans several 16-tile chunks; such a call
// takes K chunks of at most 256 (one K chunk of 512 runs).
constexpr uint32_t GGML_METALIUM_SDPA_PREFILL_STREAMING_MAX_K_CHUNK = 256;

// The op runs units of one q chunk of one (batch, q head) on `cores` cores, so its span is about ceil(units / cores) q
// chunks a core. Over one K chunk (kv_len at most 512) q starts at the tokens' power of two up to 256 and halves down to
// 64 while that cuts a core's q rows by more than an eighth. Over several K chunks every unit streams all of K and V, so q
// takes the least ceil(units / cores) x (q + GGML_METALIUM_SDPA_PREFILL_KV_STREAM_ROWS) among the q chunks whose program
// fits l1_budget at the full k chunk, the larger q on a tie (the one-chunk rule where none fits). Then k is
// the largest power of two up to max_k_chunk (at most kv_len's) whose program fits l1_budget, halving q when none does down
// to 32 x 32.
constexpr uint64_t GGML_METALIUM_SDPA_PREFILL_KV_STREAM_ROWS = 256;
inline ggml_metalium_prefill_sdpa_chunks ggml_metalium_prefill_sdpa_chunks_tuned_for(
        uint32_t head_dim,
        uint32_t head_dim_v,
        uint32_t q_tokens,
        uint32_t kv_len,
        uint32_t q_rows,   // batch x q heads
        uint32_t cores,
        uint32_t l1_budget,
        uint32_t max_k_chunk = GGML_METALIUM_SDPA_PREFILL_TUNED_MAX_K_CHUNK) {
    const auto pow2_at_least = [](uint32_t tokens, uint32_t ceiling) {
        uint32_t chunk = 32;
        while (chunk < ceiling && chunk < tokens) {
            chunk *= 2;
        }
        return chunk;
    };
    const uint32_t q_top = pow2_at_least(q_tokens, GGML_METALIUM_SDPA_PREFILL_MAX_CHUNK);
    const uint32_t k_top = pow2_at_least(kv_len, max_k_chunk);
    const uint64_t grid = std::max<uint32_t>(cores, 1);
    const auto rows_a_core = [&](uint32_t q) {
        const uint64_t units = (uint64_t) std::max<uint32_t>(q_rows, 1) * ((q_tokens + q - 1) / q);
        return ((units + grid - 1) / grid) * q;
    };
    const auto units_a_core = [&](uint32_t q) {
        const uint64_t units = (uint64_t) std::max<uint32_t>(q_rows, 1) * ((q_tokens + q - 1) / q);
        return (units + grid - 1) / grid;
    };
    const auto streamed_cost = [&](uint32_t q) { return units_a_core(q) * (q + GGML_METALIUM_SDPA_PREFILL_KV_STREAM_ROWS); };
    uint32_t q_chunk = 0;
    if (kv_len > GGML_METALIUM_SDPA_PREFILL_TUNED_MAX_K_CHUNK) {
        for (uint32_t q = q_top; q >= 64; q /= 2) {
            if (ggml_metalium_sdpa_prefill_cb_bytes(head_dim, head_dim_v, q, k_top) <= l1_budget &&
                (q_chunk == 0 || streamed_cost(q) < streamed_cost(q_chunk))) {
                q_chunk = q;
            }
        }
    }
    if (q_chunk == 0) {
        q_chunk = q_top;
        for (uint32_t q = q_top / 2; q >= 64; q /= 2) {
            if (rows_a_core(q) * 8 < rows_a_core(q_chunk) * 7) {
                q_chunk = q;
            }
        }
    }
    for (; q_chunk >= 32; q_chunk /= 2) {
        for (uint32_t k = k_top; k >= 32; k /= 2) {
            if (ggml_metalium_sdpa_prefill_cb_bytes(head_dim, head_dim_v, q_chunk, k) <= l1_budget) {
                return {q_chunk, k};
            }
        }
    }
    return {32, 32};
}

// GGML_METALIUM_PREFILL_SDPA_CHUNK_SIZES's values: "q,k", multiples of 32, q at most 1024 and k at most 2048.
inline std::optional<ggml_metalium_prefill_sdpa_chunks> ggml_metalium_parse_prefill_sdpa_chunks(const char * value)
{
    unsigned q = 0, k = 0;
    char tail = 0;
    if (std::sscanf(value, "%u,%u%c", &q, &k, &tail) != 2 || q == 0 || k == 0 || q % 32 != 0 || k % 32 != 0 || q > 1024 || k > 2048) {
        return std::nullopt;
    }
    return ggml_metalium_prefill_sdpa_chunks{q, k};
}

// What one whole upload of a prefill FLASH_ATTN_EXT mask ([n_kv, rows, 1, streams], F16 or F32) shows, read on the host
// at set_tensor: whether every stream is plain causal, and which 32 x 32 tiles hold a visible entry (a block map at any
// chunk pair is folded from it). A shape it does not cover (heads in the mask, nothing uploaded) leaves it invalid.
struct ggml_metalium_prefill_mask_form {
    bool valid = false;
    bool plain_causal = false;
    bool any_masked_tile = false;   // some tile is wholly -inf: a block map can skip work
    uint32_t n_kv = 0;
    uint32_t rows = 0;
    uint32_t streams = 0;
    uint32_t row_tiles = 0;
    uint32_t kv_tiles = 0;
    std::vector<uint8_t> tile_visible;   // [streams][row_tiles][kv_tiles]
};

template <typename MaskedAt, typename ZeroAt>
inline ggml_metalium_prefill_mask_form ggml_metalium_prefill_mask_form_of(
        uint32_t n_kv, uint32_t rows, uint32_t heads, uint32_t streams, MaskedAt value_masked, ZeroAt value_zero)
{
    ggml_metalium_prefill_mask_form form;
    if (n_kv == 0 || rows == 0 || streams == 0 || heads != 1) {
        return form;
    }
    form.valid = true;
    form.n_kv = n_kv;
    form.rows = rows;
    form.streams = streams;
    form.row_tiles = (rows + 31) / 32;
    form.kv_tiles = (n_kv + 31) / 32;
    form.tile_visible.assign((size_t) streams * form.row_tiles * form.kv_tiles, 0);
    bool causal = rows == n_kv;
    for (uint32_t s = 0; s < streams; ++s) {
        for (uint32_t r = 0; r < rows; ++r) {
            const size_t base = ((size_t) s * rows + r) * n_kv;
            uint8_t * tiles = &form.tile_visible[((size_t) s * form.row_tiles + r / 32) * form.kv_tiles];
            for (uint32_t c = 0; c < n_kv; ++c) {
                const bool masked = value_masked(base + c);
                if (!masked) {
                    tiles[c / 32] = 1;
                }
                if (causal && (c <= r ? !value_zero(base + c) : !masked)) {
                    causal = false;
                }
            }
        }
    }
    form.plain_causal = causal;
    form.any_masked_tile = std::find(form.tile_visible.begin(), form.tile_visible.end(), uint8_t{0}) != form.tile_visible.end();
    return form;
}

inline ggml_metalium_prefill_mask_form ggml_metalium_prefill_mask_form_f16(
        const uint16_t * bits, uint32_t n_kv, uint32_t rows, uint32_t heads, uint32_t streams)
{
    return ggml_metalium_prefill_mask_form_of(n_kv, rows, heads, streams,
        [bits](size_t i) { return bits[i] == 0xFC00u; }, [bits](size_t i) { return (bits[i] & 0x7FFFu) == 0; });
}

inline ggml_metalium_prefill_mask_form ggml_metalium_prefill_mask_form_f32(
        const float * values, uint32_t n_kv, uint32_t rows, uint32_t heads, uint32_t streams)
{
    return ggml_metalium_prefill_mask_form_of(n_kv, rows, heads, streams,
        [values](size_t i) { return std::isinf(values[i]) && values[i] < 0.0f; }, [values](size_t i) { return values[i] == 0.0f; });
}

inline std::vector<uint32_t> ggml_metalium_prefill_mask_block_map(
        const ggml_metalium_prefill_mask_form & form, uint32_t q_chunk, uint32_t k_chunk)
{
    const uint32_t qn = (form.rows + q_chunk - 1) / q_chunk;
    const uint32_t kn = (form.n_kv + k_chunk - 1) / k_chunk;
    const uint32_t qt = q_chunk / 32;
    const uint32_t kt = k_chunk / 32;
    std::vector<uint32_t> map((size_t) form.streams * qn * kn, 0);
    for (uint32_t s = 0; s < form.streams; ++s) {
        for (uint32_t r = 0; r < form.row_tiles; ++r) {
            const uint8_t * tiles = &form.tile_visible[((size_t) s * form.row_tiles + r) * form.kv_tiles];
            uint32_t * row = &map[((size_t) s * qn + r / qt) * kn];
            for (uint32_t c = 0; c < form.kv_tiles; ++c) {
                row[c / kt] |= tiles[c];
            }
        }
    }
    return map;
}

using ggml_metalium_softcap_switch = ggml_metalium_arch_switch;
using ggml_metalium_softcap_default = ggml_metalium_arch_default;

inline bool ggml_metalium_decode_attention_admitted(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::decode_attention_default, admission,
        "decode attention is switched off (GGML_METALIUM_DECODE_ATTENTION=0)", reason);
}

// The causal kernel's sliding window for a pass whose mask shows one, and attention sinks on the explicit-mask
// lowering.
inline bool ggml_metalium_decode_window_admitted(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::decode_window_default, admission,
        "the decode window lowering is switched off (GGML_METALIUM_DECODE_WINDOW=0)", reason);
}

inline bool ggml_metalium_decode_window_on(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_decode_window_admitted(switch_setting, admission, &reason);
}

// Explicit-mask decode lowering over a cache of several streams: one sdpa_decode call of one user per stream. The
// graph-entry proof asks it last; refused, the pass runs on the CPU. Over one stream the lowering is the decode route's
// own.
inline bool ggml_metalium_decode_explicit_streams_admitted(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::decode_explicit_streams, admission,
        "the explicit-mask decode lowering over a cache of several streams is switched off (GGML_METALIUM_DECODE_EXPLICIT_STREAMS=0)",
        reason);
}

// MLA calls on both routes for V as a dim-prefix window of the K root. Inert at -fa auto while the decode routes are
// off: the probe is a one-token node.
inline bool ggml_metalium_attention_mla_admitted(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::attention_mla_default, admission,
        "V as a dim-prefix window of the K cache (MLA): the MLA lowering is switched off (GGML_METALIUM_ATTENTION_MLA=0)", reason);
}

inline bool ggml_metalium_attention_streams_admitted(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::attention_streams, admission,
        "attention over a cache of several streams is switched off (GGML_METALIUM_ATTENTION_STREAMS=0)", reason);
}

// FLASH_ATTN_EXT over per-slice K/V rows. Refused, llama's placement probe keeps the dense mask over the whole unified
// cache.
inline bool ggml_metalium_attention_rows_admitted(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::attention_rows, admission,
        "attention over K/V rows (ggml_flash_attn_ext_rows) is switched off (GGML_METALIUM_ATTENTION_ROWS=0)", reason);
}

inline const char * ggml_metalium_kv_fused_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::kv_fused_default, admission,
        "the pair writer is switched off (GGML_METALIUM_KV_FUSED=0)", &reason) ? nullptr : reason;
}

// The kv_pair_write path (GGML_METALIUM_KV_PAIR_WRITE): a paired K/V write of more than one row runs as one kv_pair_write
// program over all its rows (whole-tile writes where 32 source rows land on one cache tile row) instead of one
// indexed_fused_update_cache program per GGML_METALIUM_KV_FUSED_CHUNK_ROWS rows. The refusal marks the path taken under its
// on arm; the chunk rows read without marking, and the writer marks the path where it runs the program.
constexpr uint32_t GGML_METALIUM_KV_FUSED_CHUNK_ROWS = 256;        // indexed_fused_update_cache's rows a call
constexpr uint32_t GGML_METALIUM_KV_PAIR_WRITE_MAX_ROWS = 8192;   // its index page is read whole into L1

inline const char * ggml_metalium_kv_pair_write_refusal(ggml_metalium_arch_switch switch_setting,
                                                        const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::kv_pair_write, admission,
        "the one-program pair writer is switched off (GGML_METALIUM_KV_PAIR_WRITE=0)", &reason) ? nullptr : reason;
}

// The rows of one pair-writer call: all of a pair's rows (up to the program's limit) on the kv_pair_write path, else the
// reference op's chunk.
inline uint32_t ggml_metalium_kv_fused_chunk_rows(ggml_metalium_arch_switch pair_write_switch, const ggml_metalium_admission & admission)
{
    return ggml_metalium_arch_switch_on(pair_write_switch, ggml_metalium_arch_path::kv_pair_write, admission)
        ? GGML_METALIUM_KV_PAIR_WRITE_MAX_ROWS : GGML_METALIUM_KV_FUSED_CHUNK_ROWS;
}

// On Wormhole the TXN_ID read barrier can return before the read lands, so a chunk of one tile row (32 rows or fewer),
// written out of the scratch slot right after it, carries L1 an earlier program left on the core. A longer chunk issues
// its next tile's read in between.
inline const char * ggml_metalium_kv_fused_rows_refusal(const ggml_metalium_admission & admission, uint32_t rows, uint32_t chunk_rows)
{
    const uint32_t last_chunk_rows = (rows + chunk_rows - 1) % chunk_rows + 1;
    if (admission.architecture == "wormhole_b0" && last_chunk_rows <= 32) {
        return "on Wormhole the pair writer reads stale L1 for a chunk of one tile row (32 rows or fewer): its TXN_ID "
               "read barrier can return before the read lands";
    }
    return nullptr;
}

inline ggml_metalium_softcap_default ggml_metalium_softcap_default_for(const ggml_metalium_admission & admission)
{
    return ggml_metalium_arch_default_for(admission, ggml_metalium_arch_path::attention_softcap_default);
}

inline bool ggml_metalium_softcap_admitted(
        ggml_metalium_softcap_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::attention_softcap_default, admission,
        "the softcap lowering is switched off (GGML_METALIUM_ATTENTION_SOFTCAP=0)", reason);
}

// The struct default is off: the tests' all-off fixture, never a run's default.
struct ggml_metalium_attention_switches {
    ggml_metalium_arch_switch decode_attention = ggml_metalium_arch_switch::off;
    ggml_metalium_arch_switch decode_window = ggml_metalium_arch_switch::off;
    ggml_metalium_arch_switch attention_mla = ggml_metalium_arch_switch::off;
    ggml_metalium_softcap_switch attention_softcap = ggml_metalium_softcap_switch::off;
    ggml_metalium_arch_switch attention_streams = ggml_metalium_arch_switch::off;
    ggml_metalium_arch_switch decode_explicit_streams = ggml_metalium_arch_switch::off;
    ggml_metalium_arch_switch attention_rows = ggml_metalium_arch_switch::off;
};

// What the attention routes read from the device: compute grid and L1 per core for the causal decode kernel's fit, DRAM
// size for the softcap budget, the resolved admission for the paths' defaults. Zero facts and a null admission are the
// tests' case only.
struct ggml_metalium_device_facts {
    uint32_t grid_cores = 0;
    uint32_t l1_budget = 0;
    uint64_t dram_bytes = 0;
    const ggml_metalium_admission * admission = nullptr;
};

inline const ggml_metalium_admission & ggml_metalium_facts_admission(const ggml_metalium_device_facts & facts)
{
    static const ggml_metalium_admission uncalibrated =
        ggml_metalium_admission_all("none", ggml_metalium_admission_verdict::uncalibrated);
    return facts.admission != nullptr ? *facts.admission : uncalibrated;
}

// What the flash-attention route reads: the node's operands dst->src[0..4], its op_params and the adopted K/V roots'
// geometry. No TTNN types, so the table runs without a device.
struct ggml_metalium_attention_signature {
    uint32_t q_tokens = 0;
    uint32_t q_heads = 0;
    uint32_t kv_heads = 0;
    uint32_t head_dim_q = 0;
    uint32_t head_dim_k = 0;
    uint32_t head_dim_v = 0;
    uint32_t kv_len = 0;
    uint32_t streams = 0;
    // op_params: f32 slots 0..2, i32 slot 3 (prec). n_kv_max (slot 4) only bounds the mask's finite entries, and a
    // sliding window shows in the mask alone.
    float scale = 0.0f;
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    int32_t prec = 0;
    uint32_t v_len = 0;
    uint32_t v_heads = 0;
    bool has_mask = false;          // src[3]
    bool mask_plain_shape = false;  // mask ne == [kv_len, 1, 1, streams], F16 or F32
    bool mask_float = false;        // F16 or F32 (ggml builds the flash-attention mask as F16)
    uint32_t mask_ne[4] = {0, 0, 0, 0};  // [n_kv, rows, heads, streams]
    bool has_sinks = false;         // src[4]: one F32 logit per query head, uploaded as sink / scale
    bool k_device_kv = false;
    bool v_device_kv = false;
    bool kv_host_buffer = false;    // K or V lives in a host buffer (a kv cache kept on the host)
    bool kv_reader_ok = false;
    ggml_metalium_device_facts device;
    // Distinct K and V roots, both token-major, equal head_dim, head_count, capacity and stream count, both views from
    // the same first stream.
    bool kv_pair_ok = false;
    // V is a dim-prefix window of K over one token-major root (an absorbed-MLA cache: no V root exists, kv_pair_ok is
    // false): both operands plan from the same first stream, head and token extent, K over the whole head_dim and V
    // over its first head_dim_v columns.
    bool v_prefix_of_k = false;
    uint32_t kv_head_dim = 0;
    uint32_t kv_head_count = 0;
    uint32_t kv_capacity = 0;
    uint32_t kv_stream_count = 0;   // the root's streams: the users of a decode call over its whole cache
    uint32_t kv_stream_start = 0;   // the K view's first stream: the node reads streams [start, start + streams)
    // src[5] (ggml_flash_attn_ext_rows): mask column i of slice s reads row rows[s][i] of k and v, which every slice
    // shares.
    bool kv_rows = false;
    uint32_t kv_rows_len = 0;       // src[5]->ne[0], the mask's columns
};

enum class ggml_metalium_attention_route {
    cpu,
    prefill,
    decode_causal,
    softcap,   // logit_softcap != 0 on either branch: the stock-op lowering (attention_softcap.hpp)
    rows,      // K/V rows per slice (ggml_flash_attn_ext_rows): the graph-entry proof picks the call per pass
};

// The SDPA kernels take q, K, V and the mask as BFLOAT16, BFLOAT8_B or BFLOAT4_B tiles. K, V and the mask reach them as
// BFLOAT16; q's device dtype is decided by the lowerings after placement (FLOAT32 where a SWIGLU's F32 residency
// reaches it through dtype-following lowerings, the Mamba-2 hybrids). Admission cannot read it, so the route admits
// every float operand and the rule is met at the call (metalium_attention_kernel_operand): FLOAT32 is cast to BFLOAT16,
// anything else is reported as a lowering defect.
enum class ggml_metalium_attention_operand_form {
    kernel,     // BFLOAT16, BFLOAT8_B or BFLOAT4_B: presented as is
    cast_bf16,  // FLOAT32: cast to BFLOAT16 at the call
    defect,     // no SDPA kernel takes it and no lowering stores it for an attention operand
};

inline ggml_metalium_attention_operand_form ggml_metalium_attention_operand_form_for(bool kernel_dtype, bool f32)
{
    if (kernel_dtype) {
        return ggml_metalium_attention_operand_form::kernel;
    }
    return f32 ? ggml_metalium_attention_operand_form::cast_bf16 : ggml_metalium_attention_operand_form::defect;
}

// The softcap lowering: a FLASH_ATTN_EXT with logit_softcap != 0 composed from stock ops in ggml-cpu's order (s =
// softcap * tanh(s * scale / softcap), then mask, softmax and V) on both branches, since neither SDPA op takes a
// softcap term. The q heads are grouped per KV head, [B, KVH, G * Sq, D] with G = NQ / KVH, so K and V are read once;
// the scores [B, KVH, rows, n_kv] live in DRAM as FLOAT32 tiles, chunked over query rows to fit a share of the device
// DRAM. The SDPA head_dim bound does not apply.
constexpr uint32_t GGML_METALIUM_SOFTCAP_DRAM_SHARE = 8;

// Bytes the chain holds at its peak for `rows` query rows: two scores tensors (the input and the output of
// one op, FLOAT32) plus the mask brought to the grouped rows (BF16), tiles, rows and n_kv padded to tiles.
inline uint64_t ggml_metalium_softcap_working_set_bytes(uint32_t batch, uint32_t kv_heads, uint32_t rows, uint32_t kv_len) {
    const uint64_t rows_padded = (static_cast<uint64_t>(rows) + 31) / 32 * 32;
    const uint64_t kv_padded = (static_cast<uint64_t>(kv_len) + 31) / 32 * 32;
    return (2 * static_cast<uint64_t>(batch) * kv_heads * 4 + 2) * rows_padded * kv_padded;
}

// Query rows per chunk: all G * Sq rows when their working set fits dram_bytes / GGML_METALIUM_SOFTCAP_DRAM_SHARE,
// else the largest tile multiple that does; nullopt when one tile of rows does not fit (the admission
// refusal). dram_bytes 0 (no device facts: the tests) puts every row in one chunk.
inline std::optional<uint32_t> ggml_metalium_softcap_chunk_rows(
        uint32_t batch, uint32_t kv_heads, uint32_t rows, uint32_t kv_len, uint64_t dram_bytes) {
    if (batch == 0 || kv_heads == 0 || rows == 0 || kv_len == 0) {
        return std::nullopt;
    }
    if (dram_bytes == 0) {
        return rows;
    }
    const uint64_t budget = dram_bytes / GGML_METALIUM_SOFTCAP_DRAM_SHARE;
    if (ggml_metalium_softcap_working_set_bytes(batch, kv_heads, rows, kv_len) <= budget) {
        return rows;
    }
    const uint64_t tile_row_bytes = ggml_metalium_softcap_working_set_bytes(batch, kv_heads, 32, kv_len);
    if (tile_row_bytes > budget) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(std::min<uint64_t>(budget / tile_row_bytes, (rows + 31) / 32) * 32);
}

inline const char * ggml_metalium_softcap_refusal(const ggml_metalium_attention_signature & sig) {
    if (sig.has_sinks) {
        return "the softcap lowering has no attention sink term";
    }
    if (sig.head_dim_q != sig.head_dim_k) {
        return "q and k must share one head_dim: the QK^T matmul contracts over it";
    }
    if (sig.head_dim_q % 32 != 0) {
        return "q and k head_dim must be a multiple of 32: the padded columns of q and k would enter the QK^T contraction";
    }
    if (sig.kv_len % 32 != 0) {
        return "n_kv must be a multiple of 32: the probabilities' padded columns and V's padded rows would enter the P V contraction";
    }
    if (!sig.kv_reader_ok) {
        return "the K and V cache views have no device read plan";
    }
    if (!ggml_metalium_softcap_chunk_rows(sig.streams, sig.kv_heads, sig.q_tokens * (sig.q_heads / sig.kv_heads),
            sig.kv_len, sig.device.dram_bytes).has_value()) {
        return "the softcap lowering's scores for one tile of query rows exceed the DRAM working-set budget at this stream count, kv head count and n_kv";
    }
    return nullptr;
}

// One decision table for admission and dispatch. A cpu result names its failing predicate through `reason` when given.
// The decode and prefill rules restate the validate of sdpa_decode and of the prefill SDPA so a node the device op
// would reject never leaves the CPU, except the operand dtype rule (met at the call). The prefill route is on by
// contract; the decode route follows GGML_METALIUM_DECODE_ATTENTION.
//
// decode_causal is the route of every one-token node over a device KV pair the causal kernel fits. The mask, not the
// node, says which call a pass runs, so the graph-entry proof decides per pass from the mask's host shadow: the causal
// kernel over rows [0, P] (P read on the device); over [max(0, P + 1 - W), P] for a sliding window W the rows show
// (GGML_METALIUM_DECODE_WINDOW, window program fitting L1); the explicit-mask lowering for any other 0/-inf mask; the
// CPU otherwise. Over S streams the kernel is one call of S users over the whole caches, the node's streams at their
// written rows and the others skipped (position -1); the explicit-mask lowering runs one call per stream
// (decode_explicit_streams). softcap is the route of a node with logit_softcap != 0 where the lowering is admitted: the
// stock-op lowering, traced like the unfused chain, no proof. The causal kernel's fit at the empty bank over the
// program ladder dispatch runs. Without device facts (the tests' zero) every geometry fits.
inline bool ggml_metalium_causal_program_fits(const ggml_metalium_attention_signature & sig, bool window) {
    return sig.device.l1_budget == 0 || sig.device.grid_cores == 0 ||
        ggml_metalium_causal_decode_program_for(sig.kv_head_dim, sig.head_dim_v, sig.q_heads, sig.kv_heads,
            std::max<uint32_t>(sig.kv_stream_count, 1), sig.device.grid_cores, sig.kv_capacity, sig.device.l1_budget,
            window).has_value();
}
// Rules of a node over per-slice K/V rows; nullptr admits. One set for every token count, so a unified cache takes the
// rows on all its attention nodes or none (llama's probe asks one decode node): the prefill SDPA's rules for a prompt
// and the paged decode call's (one KV head per user, sdpa_decode.cpp) for a token.
inline const char * ggml_metalium_rows_attention_refusal(
        const ggml_metalium_attention_signature & sig,
        ggml_metalium_attention_switches switches)
{
    const char * refusal = nullptr;
    const uint32_t group = sig.kv_heads != 0 ? sig.q_heads / sig.kv_heads : 0;
    if (!ggml_metalium_attention_rows_admitted(switches.attention_rows, ggml_metalium_facts_admission(sig.device), &refusal)) {
        return refusal;
    }
    if (!ggml_metalium_decode_attention_admitted(switches.decode_attention, ggml_metalium_facts_admission(sig.device), &refusal)) {
        return refusal;
    }
    if (sig.logit_softcap != 0.0f) {
        return "the K/V rows lowering has no softcap term";
    }
    if (sig.has_sinks) {
        return "the K/V rows lowering has no attention sink term";
    }
    if (sig.v_prefix_of_k) {
        return "the K/V rows lowering takes a KEY/VALUE pair, not V as a dim-prefix window of K";
    }
    if (sig.head_dim_q != sig.head_dim_k || sig.head_dim_v != sig.head_dim_k) {
        return "the K/V rows lowering takes one head_dim for q, k and v";
    }
    if (sig.kv_heads == 0 || sig.q_heads % sig.kv_heads != 0) {
        return "q heads must be a multiple of kv heads";
    }
    if (sig.kv_len != sig.v_len || sig.kv_heads != sig.v_heads) {
        return "k and v must have equal n_kv and head count";
    }
    if (!sig.has_mask || !sig.mask_float || sig.mask_ne[0] != sig.kv_rows_len || sig.mask_ne[1] != sig.q_tokens ||
            sig.mask_ne[2] != 1 || sig.mask_ne[3] != sig.streams) {
        return "the mask must be [n_rows, n_tokens, 1, slices], F16 or F32";
    }
    if (sig.kv_rows_len == 0 || sig.kv_rows_len % 32 != 0) {
        return "the K/V row lists must be a multiple of 32 entries long";
    }
    if ((sig.k_device_kv || sig.v_device_kv) && !(sig.k_device_kv && sig.v_device_kv && sig.kv_pair_ok &&
            sig.kv_stream_count == 1 && sig.kv_stream_start == 0 && sig.kv_heads == sig.kv_head_count &&
            sig.head_dim_k == sig.kv_head_dim && sig.kv_capacity % 32 == 0 && sig.kv_len <= sig.kv_capacity)) {
        return "K and V over a KV cache must be the whole head range of a one-stream KEY/VALUE pair";
    }
    if (const char * head_dims = ggml_metalium_sdpa_prefill_head_dim_refusal(sig.head_dim_k, sig.head_dim_v)) {
        return head_dims;
    }
    if (sig.device.l1_budget != 0 && ggml_metalium_sdpa_prefill_cb_bytes(sig.head_dim_k, sig.head_dim_v, 32, 32) > sig.device.l1_budget) {
        return "the prefill program's circular buffers exceed L1 at the 32 x 32 chunks for these head_dims";
    }
    if (const char * head_dims = ggml_metalium_sdpa_decode_head_dim_refusal(sig.head_dim_k, sig.head_dim_v, group,
            GGML_METALIUM_ROWS_DECODE_DST_TILES)) {
        return head_dims;
    }
    const uint32_t users = sig.streams * sig.kv_heads;
    if (sig.device.grid_cores != 0 && users > sig.device.grid_cores) {
        return "the paged decode call seats one user (slice, KV head) per core at least";
    }
    if (ggml_metalium_rows_decode_k_chunk(sig.head_dim_k, sig.head_dim_v, group, users, sig.device.grid_cores,
            GGML_METALIUM_ROWS_PAGE_GRANULE, sig.device.l1_budget) == 0) {
        return "no k chunk of the paged decode call fits L1 for these head_dims and query heads per KV head";
    }
    return nullptr;
}

inline ggml_metalium_attention_signature ggml_metalium_rows_dense_signature(ggml_metalium_attention_signature sig)
{
    sig.kv_rows = false;
    sig.kv_len = sig.kv_rows_len;
    sig.v_len = sig.kv_rows_len;
    sig.mask_plain_shape = sig.mask_float && sig.mask_ne[0] == sig.kv_len && sig.mask_ne[1] == 1 && sig.mask_ne[2] == 1 &&
        sig.mask_ne[3] == sig.streams;
    return sig;
}

inline uint32_t ggml_metalium_rows_head_pages(const ggml_metalium_attention_signature & sig)
{
    return sig.k_device_kv ? sig.kv_capacity / GGML_METALIUM_ROWS_PAGE_ROWS
                           : (sig.kv_len + GGML_METALIUM_ROWS_PAGE_ROWS - 1) / GGML_METALIUM_ROWS_PAGE_ROWS;
}

// `mask_path` judges a one-token node on the prefill rules: a decode node whose mask the proof cannot read on the host
// runs the prefill SDPA over the device copy of its mask (ggml_metalium_decode_pass::device_mask).
inline ggml_metalium_attention_route ggml_metalium_attention_route_for(
        const ggml_metalium_attention_signature & sig,
        ggml_metalium_attention_switches switches,
        const char ** reason = nullptr,
        bool mask_path = false) {
    ggml_metalium_attention_route route = ggml_metalium_attention_route::cpu;
    const char * refusal = nullptr;
    const bool softcap = sig.logit_softcap != 0.0f;
    // One query token over K and V that are no kv cache's views takes the prefill rules, as a device mask does; not over K or V
    // in a host buffer, which every step would copy to the device.
    // A one-token node under a per-head mask [n_kv, 1, n_head, 1] (a folded attention bias) also takes the prefill rules: the decode
    // kernels read no per-head mask, the prefill SDPA does.
    const bool per_head_mask = sig.q_tokens == 1 && sig.has_mask && sig.mask_ne[2] > 1 && !sig.kv_rows && !sig.kv_host_buffer;
    const bool prefill_rules = mask_path || per_head_mask ||
        (sig.q_tokens == 1 && !sig.kv_rows && !sig.k_device_kv && !sig.v_device_kv && !sig.kv_host_buffer);
    // A node over several streams: one query token over a cache of several, or several query streams over a device
    // cache or under a mask. The softcap lowering runs over one stream, so no softcap node.
    const bool several_streams = !softcap && !sig.kv_rows &&
        (sig.q_tokens == 1 && !prefill_rules ? sig.kv_stream_count > 1 : sig.streams != 1 && (sig.k_device_kv || sig.v_device_kv || sig.has_mask));
    if (sig.max_bias != 0.0f) {
        refusal = "ALiBi max_bias has no device lowering";
    } else if (softcap &&
               !ggml_metalium_softcap_admitted(switches.attention_softcap, ggml_metalium_facts_admission(sig.device), &refusal)) {
    } else if (sig.has_sinks && !(sig.scale > 0.0f)) {
        refusal = "attention sinks are uploaded as sink / scale, which needs a positive scale";
    } else if (sig.kv_rows) {
        refusal = ggml_metalium_rows_attention_refusal(sig, switches);
        route = refusal == nullptr ? ggml_metalium_attention_route::rows : route;
    } else if (sig.q_tokens != 1 || prefill_rules) {
        // Prefill: realized operands go to the prefill SDPA on its mask path (is_causal=false; llama.cpp bakes
        // causality and any window into the mask). The kernel pads the token axes itself, so n_tokens is free, and n_kv
        // without a mask; with a mask n_kv must be a tile multiple: the reader copies the mask's last partial tile as
        // stored and the upload is zero padded, so the pad keys would be visible. A masked batch or a device cache of
        // several streams is the attention_streams path; a softcap node runs over one stream.
        const bool mask_shape_ok = !sig.has_mask ||
            (sig.mask_ne[0] == sig.kv_len && sig.mask_ne[1] == sig.q_tokens &&
             (sig.mask_ne[2] == 1 || sig.mask_ne[2] == sig.q_heads) &&
             (sig.mask_ne[3] == 1 || (several_streams && sig.mask_ne[3] == sig.streams)));
        const char * head_dims = sig.v_prefix_of_k ? ggml_metalium_sdpa_prefill_head_dim_refusal(sig.head_dim_k, sig.head_dim_v)
            : sig.head_dim_k == 0 || sig.head_dim_v == 0 ? "k and v head_dim must not be zero" : nullptr;
        const uint32_t sdpa_head_dim = sig.v_prefix_of_k ? sig.head_dim_k
                                                          : ggml_metalium_sdpa_prefill_padded_head_dim(sig.head_dim_k, sig.head_dim_v);
        const uint32_t sdpa_head_dim_v = sig.v_prefix_of_k ? sig.head_dim_v : sdpa_head_dim;
        if (softcap && sig.streams != 1 && (sig.k_device_kv || sig.v_device_kv || sig.has_mask)) {
            refusal = "the softcap lowering runs over one stream";
        } else if (!softcap && sig.head_dim_q != sig.head_dim_k) {
            refusal = "the prefill op takes one head_dim for q and k";
        } else if (sig.v_prefix_of_k &&
                   !ggml_metalium_attention_mla_admitted(switches.attention_mla, ggml_metalium_facts_admission(sig.device), &refusal)) {
        } else if (sig.v_prefix_of_k && sig.has_sinks) {
            refusal = "the MLA prefill op has no attention sink argument";
        } else if (!softcap && head_dims != nullptr) {
            refusal = head_dims;
        } else if (!softcap && sig.device.l1_budget != 0 &&
                   ggml_metalium_sdpa_prefill_cb_bytes(sdpa_head_dim, sdpa_head_dim_v, 32, 32) > sig.device.l1_budget) {
            refusal = "the prefill program's circular buffers exceed L1 at the 32 x 32 chunks for these head_dims";
        } else if (sig.kv_len != sig.v_len || sig.kv_heads != sig.v_heads) {
            refusal = "k and v must have equal n_kv and head count";
        } else if (sig.kv_heads == 0 || sig.q_heads % sig.kv_heads != 0) {
            refusal = "q heads must be a multiple of kv heads";
        } else if (sig.has_mask && !sig.mask_float) {
            refusal = "mask must be F16 or F32";
        } else if (!mask_shape_ok) {
            refusal = several_streams ? "mask must be [n_kv, n_tokens, 1 | n_head, 1 | streams]"
                                      : "mask must be [n_kv, n_tokens, 1 | n_head, 1]";
        } else if (!softcap && sig.has_mask && sig.kv_len % 32 != 0) {
            refusal = "a masked prefill needs n_kv to be a multiple of 32: the kernel reads the mask's last tile as uploaded, zero padded";
        } else if (softcap) {
            refusal = ggml_metalium_softcap_refusal(sig);
            route = refusal == nullptr ? ggml_metalium_attention_route::softcap : route;
        } else {
            route = ggml_metalium_attention_route::prefill;
        }
    } else if (!ggml_metalium_decode_attention_admitted(switches.decode_attention, ggml_metalium_facts_admission(sig.device), &refusal)) {
    } else if (sig.streams > std::max<uint32_t>(sig.kv_stream_count, 1)) {
        refusal = "the decode routes run one query stream per cache stream";
    } else if (!sig.k_device_kv || !sig.v_device_kv) {
        refusal = "K and V must be views of a device-resident kv cache";
    } else if (!sig.kv_pair_ok && !sig.v_prefix_of_k) {
        refusal = "K and V roots must be a distinct token-major KEY/VALUE pair with equal geometry over the same streams, or V a dim-prefix window of the K root over the same streams";
    } else if (sig.v_prefix_of_k &&
               !ggml_metalium_attention_mla_admitted(switches.attention_mla, ggml_metalium_facts_admission(sig.device), &refusal)) {
    } else if (!sig.has_mask || !sig.mask_plain_shape) {
        refusal = "mask must be [n_kv, 1, 1, streams]";
    } else if (sig.kv_len > sig.kv_capacity) {
        refusal = "n_kv exceeds the cache capacity";
    } else if (sig.kv_capacity % 32 != 0) {
        refusal = "cache capacity must be a multiple of 32";
    } else if (sig.head_dim_q != sig.kv_head_dim || sig.head_dim_k != sig.kv_head_dim) {
        refusal = "q and k head_dim must equal the root head_dim";
    } else if (!sig.v_prefix_of_k && sig.head_dim_v != sig.kv_head_dim) {
        refusal = "v head_dim must equal the root head_dim";
    } else if (const char * head_dims = softcap ? nullptr : ggml_metalium_sdpa_decode_head_dim_refusal(sig.kv_head_dim, sig.head_dim_v, sig.q_heads)) {
        refusal = head_dims;
    } else if (sig.kv_heads != sig.kv_head_count) {
        refusal = "kv head count must equal the root head_count";
    } else if (sig.kv_heads == 0 || sig.q_heads % sig.kv_heads != 0) {
        refusal = "q heads must be a multiple of kv heads";
    } else if (sig.kv_stream_count > 1 && softcap) {
        refusal = "the softcap lowering runs over a cache of one stream";
    } else if (sig.kv_stream_count > 1 && ggml_metalium_kv_writer_head_groups(sig.kv_head_count) != 1) {
        refusal = "the position table holds one entry per 32 KV heads; the kernel reads one per stream";
    } else if (sig.kv_stream_count > 1 && sig.device.grid_cores != 0 && sig.kv_stream_count > sig.device.grid_cores) {
        refusal = "sdpa_decode seats one stream per core at least";
    } else if (softcap) {
        refusal = ggml_metalium_softcap_refusal(sig);
        route = refusal == nullptr ? ggml_metalium_attention_route::softcap : route;
    } else if (ggml_metalium_causal_program_fits(sig, /*window=*/false)) {
        // The causal kernel's circular buffers fit L1 at the empty bank on some rung of the program ladder dispatch
        // runs.
        route = ggml_metalium_attention_route::decode_causal;
    } else if (ggml_metalium_sdpa_decode_subblock_k_chunk(sig.head_dim_v, sig.q_heads, sig.kv_capacity) == 0) {
        refusal = "no k chunk dividing the cache capacity splits the query-head tiles into the causal decode kernel's QK^T subblocks at power-of-two granularities";
    } else {
        refusal = "the causal decode kernel's circular buffers exceed L1 at this head_dim, head count and cores per KV head";
    }
    if (route != ggml_metalium_attention_route::cpu && several_streams &&
            !ggml_metalium_attention_streams_admitted(switches.attention_streams, ggml_metalium_facts_admission(sig.device), &refusal)) {
        route = ggml_metalium_attention_route::cpu;
    }
    if (reason != nullptr) {
        *reason = refusal;
    }
    return route;
}
