// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the norm_concat program (norm_concat.cpp). The core holds input tiles j0 .. j0 + w - 1 of each row: a's chunks
// (face 0 and face 1 of row 0 of each tile, 64 B each; chunk 2 i + f of the core's tile i, face f) 64 B apart into the chunk
// tiles of cb_a, the slots past the last chunk zeroed; for BFLOAT16 the mask tile (1 on even rows, the chunks' row 0); w's
// chunks likewise where weighted. The root (m 0) waits until every core of the group has staged its partial sums of squares
// (partial semaphore), lays them down column 0 of one zeroed tile per row (cb_sum), waits for the compute's factor tiles and
// sends both factors to every core (16 B: factor of a, factor of b) with its factor semaphore. Every core then lays each
// factor down column 0 of a cb_column tile.
// Named compile args: dense, x_bytes, x_elem, weighted, rows, group, partial_sem, factor_sem. Compile args: a's and w's
// accessors. Runtime args: their addresses, j0, w, m, then on the root the group's NoC coordinates (x, y) per core.

void kernel_main() {
    constexpr uint32_t dense = get_named_compile_time_arg_val("dense");
    constexpr uint32_t x_bytes = get_named_compile_time_arg_val("x_bytes");
    constexpr uint32_t x_elem = get_named_compile_time_arg_val("x_elem");
    constexpr uint32_t face = 256 * x_elem;
    constexpr bool weighted = get_named_compile_time_arg_val("weighted") == 1;
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr auto a_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto a = TensorAccessor(a_args, get_arg_val<uint32_t>(0), x_bytes);
    const auto wt = TensorAccessor(w_args, get_arg_val<uint32_t>(1), x_bytes);
    const uint32_t j0 = get_arg_val<uint32_t>(2), w = get_arg_val<uint32_t>(3), m = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_a = 0, cb_mask = 6, cb_w = 7, cb_factor = 2, cb_column = 3, cb_sum = 8, cb_stage = 9, cb_fstage = 10;
    constexpr uint32_t f_words = 1024;
    const uint32_t fsem_addr = get_semaphore(get_named_compile_time_arg_val("factor_sem"));

    // the factors land here from the root: reserved before anything is pushed, so the address is the buffer's start everywhere
    cb_reserve_back(cb_fstage, 1);
    const uint32_t fstage = get_write_ptr(cb_fstage);

    cb_reserve_back(cb_a, dense);
    const uint32_t base = get_write_ptr(cb_a);
    for (uint32_t i = 0; i < w; ++i) {
        const uint64_t page = a.get_noc_addr(j0 + i);
        noc_async_read(page, base + i * 128, 64);
        noc_async_read(page + face, base + i * 128 + 64, 64);
    }
    volatile tt_l1_ptr uint32_t * tail = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(base + w * 128);
    for (uint32_t i = 0; i < (dense * x_bytes - w * 128) / 4; ++i) {
        tail[i] = 0;
    }
    if constexpr (x_elem == 2) {
        cb_reserve_back(cb_mask, 1);
        volatile tt_l1_ptr uint32_t * mask = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_mask));
        // a BFLOAT16 face row is 8 words: rows alternate 1.0 and 0
        for (uint32_t i = 0; i < x_bytes / 4; ++i) {
            mask[i] = ((i >> 3) & 1) == 0 ? 0x3f803f80u : 0u;
        }
        cb_push_back(cb_mask, 1);
    }
    if constexpr (weighted) {
        // w's chunks in the same places (their row-1 halves are never read into a result row)
        cb_reserve_back(cb_w, dense);
        const uint32_t wb = get_write_ptr(cb_w);
        for (uint32_t i = 0; i < w; ++i) {
            const uint64_t page = wt.get_noc_addr(j0 + i);
            noc_async_read(page, wb + i * 128, 64);
            noc_async_read(page + face, wb + i * 128 + 64, 64);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_a, dense);
    if constexpr (weighted) {
        cb_push_back(cb_w, dense);
    }

    if (m == 0) {
        // core k's partial of row s sits at word 4 (s group + k) of the stage
        volatile tt_l1_ptr uint32_t * partial =
            reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(get_named_compile_time_arg_val("partial_sem")));
        noc_semaphore_wait(partial, group);
        const volatile tt_l1_ptr uint32_t * stage = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_stage));
        cb_reserve_back(cb_sum, rows);
        for (uint32_t s = 0; s < rows; ++s) {
            volatile tt_l1_ptr uint32_t * sum =
                reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_sum) + s * f_words * 4);
            for (uint32_t i = 0; i < f_words; ++i) {
                sum[i] = 0;
            }
            for (uint32_t k = 0; k < group; ++k) {
                sum[(k >> 4) * 512 + (k & 15) * 16] = stage[4 * (s * group + k)];
            }
        }
        cb_push_back(cb_sum, rows);

        cb_wait_front(cb_factor, rows);
        volatile tt_l1_ptr uint32_t * out = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_stage) + 4 * 4 * 2 * 32);
        for (uint32_t s = 0; s < 4; ++s) {
            out[s] = s < rows ? reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(get_read_ptr(cb_factor) + s * f_words * 4)[0] : 0;
        }
        cb_pop_front(cb_factor, rows);
        for (uint32_t k = 0; k < group; ++k) {
            noc_async_write(reinterpret_cast<uint32_t>(out), get_noc_addr(get_arg_val<uint32_t>(5 + 2 * k),
                            get_arg_val<uint32_t>(6 + 2 * k), fstage), 16);
        }
        noc_async_write_barrier();
        for (uint32_t k = 0; k < group; ++k) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(5 + 2 * k), get_arg_val<uint32_t>(6 + 2 * k), fsem_addr), 1);
        }
    }

    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t *>(fsem_addr), 1);
    const volatile tt_l1_ptr uint32_t * factors = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(fstage);
    cb_reserve_back(cb_column, rows);
    for (uint32_t s = 0; s < rows; ++s) {
        volatile tt_l1_ptr uint32_t * col =
            reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_write_ptr(cb_column) + s * f_words * 4);
        for (uint32_t r = 0; r < 32; ++r) {
            col[(r >> 4) * 512 + (r & 15) * 16] = factors[s];
        }
    }
    cb_push_back(cb_column, rows);
}
