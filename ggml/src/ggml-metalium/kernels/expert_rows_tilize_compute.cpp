// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

// The gather-tilize compute (expert_groups.hpp tilize_expert_rows): each block of 32 gathered rows (circular buffer 0,
// block_tiles pages) tiled into block_tiles tiles (circular buffer 16), as the pin's tilize program does; an FP32 block
// takes the lossless path (unpacked to an FP32 destination, the host sets UnpackToDestFp32 and fp32_dest_acc_en).
// Named compile args: block_tiles. Runtime args: 0 the blocks of this core.
void kernel_main() {
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
    const uint32_t blocks = get_arg_val<uint32_t>(0);
    if (blocks == 0) {
        return;
    }
    compute_kernel_hw_startup(cb_in, cb_out);
    constexpr auto fp32_mode = compute_kernel_lib::is_fp32_input_format<cb_in>()
                                   ? compute_kernel_lib::tilize_config::Fp32Mode::Lossless
                                   : compute_kernel_lib::tilize_config::Fp32Mode::Fast;
    compute_kernel_lib::tilize<
        block_tiles,
        cb_in,
        cb_out,
        compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
        compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure,
        fp32_mode>(blocks);
}
