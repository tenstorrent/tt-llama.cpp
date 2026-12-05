// SPDX-License-Identifier: MIT

#include <cstdint>
// The norm_row0 writer (norm_row0.hpp): the weight's packed slots of this core (one read), the zero padding rows of the
// output tiles this core owns (rows out_rows .. 31; tiles pad_first, pad_first + pad_step, .. < pad_end), then the normed
// face rows (cb_out, 64 B apart) to row out_row of output tiles out_tile0 + k / 2, face half k % 2.
// Named compile args: slots, slot_bytes, face_bytes, tile_bytes, weighted, out_rows, weight_page_bytes. Compile args: the
// output's and the weight's accessors. Runtime args: 0 output address, 1 weight address, 2 weight byte offset, 3 out_tile0,
// 4 out_row, 5 pad_first, 6 pad_step, 7 pad_end.

namespace {

constexpr uint32_t cb_w = 1, cb_out = 16;
constexpr uint32_t slot_stride = 64;

}  // namespace

void kernel_main() {
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
    constexpr uint32_t slot_bytes = get_named_compile_time_arg_val("slot_bytes");
    constexpr uint32_t face_bytes = get_named_compile_time_arg_val("face_bytes");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr bool weighted = get_named_compile_time_arg_val("weighted") == 1;
    constexpr uint32_t out_rows = get_named_compile_time_arg_val("out_rows");
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t out_tile0 = get_arg_val<uint32_t>(3), out_row = get_arg_val<uint32_t>(4);
    const uint32_t pad_first = get_arg_val<uint32_t>(5), pad_step = get_arg_val<uint32_t>(6), pad_end = get_arg_val<uint32_t>(7);

    if constexpr (weighted) {
        const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(1), get_named_compile_time_arg_val("weight_page_bytes"));
        cb_reserve_back(cb_w, 1);
        noc_async_read(w.get_noc_addr(0, get_arg_val<uint32_t>(2)), get_write_ptr(cb_w), slots * slot_stride);
        noc_async_read_barrier();
        cb_push_back(cb_w, 1);
    }

    for (uint32_t t = pad_first; t < pad_end; t += pad_step) {
        for (uint32_t f = 0; f < 4; f++) {
            const uint32_t face_row0 = (f / 2) * 16;
            const uint32_t first = out_rows <= face_row0 ? 0 : (out_rows - face_row0 < 16 ? out_rows - face_row0 : 16);
            for (uint32_t off = first * slot_bytes; off < 16 * slot_bytes; off += MEM_ZEROS_SIZE) {
                const uint32_t n = 16 * slot_bytes - off < MEM_ZEROS_SIZE ? 16 * slot_bytes - off : MEM_ZEROS_SIZE;
                noc_async_write(MEM_ZEROS_BASE, out.get_noc_addr(t, f * face_bytes + off), n);
            }
        }
    }

    cb_wait_front(cb_out, 1);
    const uint32_t src = get_read_ptr(cb_out);
    const uint32_t row_off = (out_row / 16) * 2 * face_bytes + (out_row % 16) * slot_bytes;
    for (uint32_t k = 0; k < slots; k++) {
        noc_async_write(src + k * slot_stride, out.get_noc_addr(out_tile0 + k / 2, row_off + (k % 2) * face_bytes), slot_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, 1);
}
