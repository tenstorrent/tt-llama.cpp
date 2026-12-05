// SPDX-License-Identifier: MIT

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"

// One worker of a matmul over a weight stored [K, N] in tiles, width-sharded over the DRAM banks (a bank holds shard_cols
// columns, its tiles row-major [K][shard_cols]). The worker owns `cols` columns of one bank's shard from first_col. Per
// group of `rows` activation tile rows it reads the group's K tiles a row into CB 0, then streams its columns chunk by
// chunk (all K rows, k_block rows a block) into CB 1, three blocks deep with up to two in flight (transaction ids 1..3),
// straight from its bank. No other core is waited for.
// Compile args: 0 k_tiles, 1 k_block, 2 chunk, 3 weight page bytes (the store's aligned tile), 4 shard_cols, 5 rows, then
// the activation's TensorAccessorArgs.
// Runtime args: 0 activation address, 1 store address (the bank offset), 2 bank id, 3 virtual channel, 4 first_col, 5 cols,
// 6 groups.
void kernel_main() {
    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t k_block = get_compile_time_arg_val(1);
    constexpr uint32_t chunk = get_compile_time_arg_val(2);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t shard_cols = get_compile_time_arg_val(4);
    constexpr uint32_t rows = get_compile_time_arg_val(5);
    constexpr auto act_args = TensorAccessorArgs<6>();
    const uint32_t act_addr = get_arg_val<uint32_t>(0);
    const uint32_t store_addr = get_arg_val<uint32_t>(1);
    const uint32_t bank_id = get_arg_val<uint32_t>(2);
    const uint32_t vc = get_arg_val<uint32_t>(3);
    const uint32_t first_col = get_arg_val<uint32_t>(4);
    const uint32_t cols = get_arg_val<uint32_t>(5);
    const uint32_t groups = get_arg_val<uint32_t>(6);

    constexpr uint32_t cb_act = 0;
    constexpr uint32_t cb_weight = 1;
    const uint32_t act_tile_bytes = get_tile_size(cb_act);
    const auto act = TensorAccessor(act_args, act_addr, act_tile_bytes);
    constexpr uint32_t block_tiles = k_block * chunk;
    constexpr uint32_t block_bytes = block_tiles * page_bytes;
    constexpr uint32_t k_blocks = k_tiles / k_block;
    const uint32_t chunks = (cols + chunk - 1) / chunk;
    const uint32_t blocks = chunks * k_blocks;
    Noc noc;
    DataflowBuffer weight(cb_weight);
    AllocatorBank<AllocatorBankType::DRAM> dram_bank;
    noc.set_async_read_state<NocOptions::CUSTOM_VC, NOC_MAX_BURST_SIZE>(
        dram_bank, page_bytes, {.bank_id = bank_id, .addr = store_addr}, NocOptVals{.vc = vc});
    // The ring's three block slots from its base; a group ends with every block pushed, so the next one is the CB's write slot.
    const uint32_t ring = weight.get_write_ptr();
    uint32_t slot = 0;
    for (uint32_t g = 0; g < groups && blocks > 0; ++g) {
        cb_reserve_back(cb_act, rows * k_tiles);
        const uint32_t act_l1 = get_write_ptr(cb_act);
        for (uint32_t t = 0; t < rows * k_tiles; ++t) {
            noc_async_read(act.get_noc_addr(g * rows * k_tiles + t, 0), act_l1 + t * act_tile_bytes, act_tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_act, rows * k_tiles);

        uint32_t free_blocks = 3;
        uint32_t trid = 1;
        uint32_t trid_to_wait = 1;
        weight.reserve_back(block_tiles * (blocks > 1 ? 2 : 1));
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t col = first_col + c * chunk;
            const uint32_t width = cols - c * chunk < chunk ? cols - c * chunk : chunk;
            for (uint32_t kb = 0; kb < k_blocks; ++kb) {
                uint32_t l1 = ring + slot * block_bytes;
                for (uint32_t i = 0; i < k_block; ++i) {
                    const uint32_t k = kb * k_block + i;
                    noc.async_read<NocOptions::TXN_ID, NOC_MAX_BURST_SIZE>(
                        dram_bank,
                        CoreLocalMem<uint32_t>(l1),
                        width * page_bytes,
                        {.bank_id = bank_id, .addr = store_addr + (k * shard_cols + col) * page_bytes},
                        {},
                        NocOptVals{.vc = vc, .trid = trid});
                    l1 += chunk * page_bytes;
                }
                if (free_blocks == 2) {
                    noc.async_read_barrier<NocOptions::TXN_ID>({.trid = static_cast<uint8_t>(trid_to_wait)});
                    weight.push_back(block_tiles);
                    trid_to_wait = trid_to_wait == 3 ? 1 : trid_to_wait + 1;
                    weight.reserve_back(block_tiles * 2);
                } else {
                    free_blocks -= 1;
                }
                slot = slot == 2 ? 0 : slot + 1;
                trid = trid == 3 ? 1 : trid + 1;
            }
        }
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = static_cast<uint8_t>(trid_to_wait)});
        weight.push_back(block_tiles);
    }
}
