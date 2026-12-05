// SPDX-License-Identifier: MIT

#include <cstdint>

// The worker's output chunks from circular buffer 16 (rows x width tiles row-major a chunk) to the output's pages, page
// row * n_tiles + column. Columns at or past n_tiles (the store's padding) are not the worker's.
//
// Compile args: 0 chunk, 1 rows, 2 n_tiles, then the output's TensorAccessorArgs.
// Runtime args: 0 output address, 1 first column, 2 cols, 3 groups.
void kernel_main() {
    constexpr uint32_t chunk = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_col = get_arg_val<uint32_t>(1);
    const uint32_t cols = get_arg_val<uint32_t>(2);
    const uint32_t groups = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_out = 16;
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);
    const uint32_t chunks = (cols + chunk - 1) / chunk;
    for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t width = cols - c * chunk < chunk ? cols - c * chunk : chunk;
            cb_wait_front(cb_out, rows * chunk);
            const uint32_t l1 = get_read_ptr(cb_out);
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t j = 0; j < width; ++j) {
                    const uint32_t page = (g * rows + r) * n_tiles + first_col + c * chunk + j;
                    noc_async_write(l1 + (r * width + j) * tile_bytes, out.get_noc_addr(page, 0), tile_bytes);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, rows * chunk);
        }
    }
    noc_async_write_barrier();
}
