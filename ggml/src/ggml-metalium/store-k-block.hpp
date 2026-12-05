// SPDX-License-Identifier: MIT

#pragma once

#include "compute-policy.hpp"

#include <cstdint>

// The K block floor of a matmul of two or more tile rows over a DRAM-sharded store (the prefill_store_k_block path): the
// fixed plan (ggml_metalium_dram_sharded_prefill_plan_at) gives up output block height, down to half, to keep a K block of
// at least this many tiles (or all of K below it). A narrower K block makes each block a handshake between the in0 and in1
// senders and the compute core every 2 K tiles, which costs more than the extra pass over the shard.
constexpr uint32_t GGML_METALIUM_STORE_K_BLOCK_FLOOR = 4;

// Whether the store's fixed plan keeps the K block floor under `switch_setting` (marked taken where the floor changes a plan).
inline bool ggml_metalium_prefill_store_k_block_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_store_k_block, admission,
        "the store K block floor is switched off (GGML_METALIUM_PREFILL_STORE_K_BLOCK=0)", reason);
}

// The rules' k_block_floor: the floor where the path is admitted on a Blackhole device, else 2 (the unfloored plan). An
// admitted path on another architecture sets `refusal`: its stores have no in-place plan the floor could change.
inline uint32_t ggml_metalium_store_k_block_floor(bool admitted, bool blackhole, const char ** refusal)
{
    *refusal = nullptr;
    if (!admitted) {
        return 2;
    }
    if (!blackhole) {
        *refusal = "the store K block floor (GGML_METALIUM_PREFILL_STORE_K_BLOCK) runs on Blackhole only; the fixed plan keeps "
                   "its K block";
        return 2;
    }
    return GGML_METALIUM_STORE_K_BLOCK_FLOOR;
}
