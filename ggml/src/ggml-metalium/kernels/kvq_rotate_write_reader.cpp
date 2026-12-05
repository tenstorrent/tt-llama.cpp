// SPDX-License-Identifier: MIT

#include <cstdint>
// Reader of the one-token rotated K/V write (ttggml::kvq_rotate_write): core c computes channel tile c = b NT + d of
// the rotated rows (head b, tile d of its NT): the head's NT source tiles into c_0 and tiles (d, 0 .. NT - 1) of the
// rotation into c_1.
// Compile args: 0 NT, 1 heads (the source is [1, 1, H, D]: every head in tile row 0), 2 source tile bytes, 3 rotation
// tile bytes, then the source's and the rotation's TensorAccessorArgs. Runtime args: 0 source address, 1 rotation
// address, 2 c.

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t rot_addr = get_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(2);
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr bool heads = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t src_tile = get_compile_time_arg_val(2);
    constexpr uint32_t rot_tile = get_compile_time_arg_val(3);
    constexpr auto src_args = TensorAccessorArgs<4>();
    constexpr auto rot_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr, src_tile);
    const auto rot = TensorAccessor(rot_args, rot_addr, rot_tile);
    const uint32_t b = c / NT, d = c % NT;
    const uint32_t first = heads ? 0 : b * NT;
    cb_reserve_back(tt::CBIndex::c_0, NT);
    cb_reserve_back(tt::CBIndex::c_1, NT);
    const uint32_t x = get_write_ptr(tt::CBIndex::c_0), r = get_write_ptr(tt::CBIndex::c_1);
    for (uint32_t k = 0; k < NT; k++) {
        noc_async_read(src.get_noc_addr(first + k), x + k * src_tile, src_tile);
        noc_async_read(rot.get_noc_addr(d * NT + k), r + k * rot_tile, rot_tile);
    }
    noc_async_read_barrier();
    cb_push_back(tt::CBIndex::c_0, NT);
    cb_push_back(tt::CBIndex::c_1, NT);
}
