// SPDX-License-Identifier: MIT

#include <cstdint>
// The norm_row0 reader (norm_row0.hpp): the core's face rows of row 0 of x (slots slot0 .. slot0 + slots - 1 of the row,
// slot g at face g % 2 of tile g / 2) 64 B apart into one zeroed tile (cb_x). Then the core's sum of squares (at (0, 0) of
// the compute's cb_part tile) to every other core's mailbox by one multicast, and one semaphore increment each once it
// landed; once all `cores` sums are in, they go down column 0 of a zeroed FP32 tile (cb_stage), core k's at row k + 1,
// so element (0, 0) stays 0. Head mode is one core: its own sum alone.
// Named compile args: slots, slot_bytes, face_bytes, tile_bytes, cores, partial_sem. Compile args: x's accessor.
// Runtime args: 0 x address, 1 slot0, 2 m (this core), 3-6 the rectangle's NoC corners x0, y0, x1, y1, then the NoC
// (x, y) of each core of the rectangle.

namespace {

constexpr uint32_t cb_x = 0, cb_part = 2, cb_stage = 3, cb_mail = 4;
constexpr uint32_t slot_stride = 64;
constexpr uint32_t f32_tile_bytes = 4096;

void zero_bytes(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t offset = 0; offset < bytes; offset += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, dst + offset, bytes - offset < MEM_ZEROS_SIZE ? bytes - offset : MEM_ZEROS_SIZE);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
    constexpr uint32_t slot_bytes = get_named_compile_time_arg_val("slot_bytes");
    constexpr uint32_t face_bytes = get_named_compile_time_arg_val("face_bytes");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr uint32_t cores = get_named_compile_time_arg_val("cores");
    constexpr auto x_args = TensorAccessorArgs<0>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t slot0 = get_arg_val<uint32_t>(1);
    const uint32_t m = get_arg_val<uint32_t>(2);

    cb_reserve_back(cb_stage, 1);
    const uint32_t stage = get_write_ptr(cb_stage);
    cb_reserve_back(cb_x, 1);
    const uint32_t packed = get_write_ptr(cb_x);
    zero_bytes(stage, f32_tile_bytes);
    zero_bytes(packed, tile_bytes);
    noc_async_read_barrier();
    for (uint32_t k = 0; k < slots; k++) {
        const uint32_t g = slot0 + k;
        noc_async_read(x.get_noc_addr(g / 2, (g % 2) * face_bytes), packed + k * slot_stride, slot_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, 1);

    cb_wait_front(cb_part, 1);
    invalidate_l1_cache();
    const uint32_t part = get_read_ptr(cb_part);
    volatile tt_l1_ptr uint32_t * sums = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(stage);
    const auto put = [&](uint32_t k, uint32_t bits) {
        const uint32_t row = k + 1;
        sums[row < 16 ? row * 16 : 512 + (row - 16) * 16] = bits;
    };
    if constexpr (cores > 1) {
        const uint32_t mail = get_write_ptr(cb_mail);
        const uint32_t sem = get_semaphore(get_named_compile_time_arg_val("partial_sem"));
        // the rectangle includes this core; a multicast without loopback skips it
        noc_async_write_multicast(part, get_noc_multicast_addr(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4),
                                                              get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6), mail + 16 * m),
                                  16, cores - 1);
        noc_async_write_barrier();
        for (uint32_t k = 0; k < cores; k++) {
            if (k != m) {
                noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(7 + 2 * k), get_arg_val<uint32_t>(8 + 2 * k), sem), 1);
            }
        }
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem), cores - 1);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t * box = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(mail);
        for (uint32_t k = 0; k < cores; k++) {
            put(k, k == m ? reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(part)[0] : box[4 * k]);
        }
        noc_async_atomic_barrier();
    } else {
        put(0, reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(part)[0]);
    }
    cb_pop_front(cb_part, 1);
    cb_push_back(cb_stage, 1);
}
