// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the depth_mix program (depth_mix.cpp): the core's w tiles of the states and of the queries (tile columns
// col0 ..). The root (m 0) also builds the constant tiles (FP32, over zeros), waits until every core of the group has sent
// its partials (partial semaphore), hands the gather buffer to the compute, and sends the compute's C tile to every core
// with its C semaphore. Every core then waits for its C semaphore and hands C to the compute.
// In place (inplace 1): the states are k one-row tensors; each core builds its state tiles: rows k.. zeroed, each state's
// two face-row granules of row 0 (64 B reads, aligned) into a scratch buffer, then moved to row i by local reads of
// row_bytes (a face row: 64 B FLOAT32, 32 B BFLOAT16, L1-aligned).
// Named compile args: x_bytes, q_bytes, group, partial_sem, c_sem, inplace, row_bytes. Compile args: the states' (the first
// state's in place: every state has its layout) and queries' accessors.
// Runtime args: their addresses, k, nq, col0, w, m, n (in-place states), the n states' addresses, then on the root the
// group's NoC coordinates (x, y) per core.

namespace {

constexpr uint32_t one_f32 = 0x3f800000u;
constexpr uint32_t f_bytes = 32 * 32 * 4;

// FP32 tile element (r, c): faces of 16 x 16, row-major within a face, faces in row-major order
inline uint32_t at(uint32_t r, uint32_t c) { return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15); }

void zero_tile(uint32_t l1, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, l1 + off, MEM_ZEROS_SIZE);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t x_bytes = get_named_compile_time_arg_val("x_bytes");
    constexpr uint32_t q_bytes = get_named_compile_time_arg_val("q_bytes");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto q_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_bytes);
    const auto q = TensorAccessor(q_args, get_arg_val<uint32_t>(1), q_bytes);
    const uint32_t k = get_arg_val<uint32_t>(2), nq = get_arg_val<uint32_t>(3);
    const uint32_t col0 = get_arg_val<uint32_t>(4), w = get_arg_val<uint32_t>(5), m = get_arg_val<uint32_t>(6);
    constexpr uint32_t inplace = get_named_compile_time_arg_val("inplace");
    constexpr uint32_t row_bytes = get_named_compile_time_arg_val("row_bytes");
    const uint32_t n_states = get_arg_val<uint32_t>(7);
    const uint32_t xy0 = 8 + n_states;
    constexpr uint32_t cb_x = 0, cb_q = 1, cb_eye = 2, cb_ones_rows = 3, cb_ones_cols = 4, cb_keep = 5, cb_eye_d = 6,
                       cb_c_send = 12, cb_gather = 15, cb_c = 17;
    const uint32_t c_sem_addr = get_semaphore(get_named_compile_time_arg_val("c_sem"));

    cb_reserve_back(cb_x, w);
    cb_reserve_back(cb_q, w);
    const uint32_t x_l1 = get_write_ptr(cb_x), q_l1 = get_write_ptr(cb_q);
    for (uint32_t t = 0; t < w; ++t) {
        noc_async_read_page(col0 + t, q, q_l1 + t * q_bytes);
    }
    if constexpr (!inplace) {
        for (uint32_t t = 0; t < w; ++t) {
            noc_async_read_page(col0 + t, x, x_l1 + t * x_bytes);
        }
    } else {
        constexpr uint32_t face_bytes = row_bytes * 16, cb_scratch = 18, granule = 64;
        cb_reserve_back(cb_scratch, 1);
        // 64 B aligned, as the DRAM granules' sources are (the buffer carries 64 B of slack)
        const uint32_t scratch = (get_write_ptr(cb_scratch) + granule - 1) & ~(granule - 1);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        auto zero = [&](uint32_t dst, uint32_t bytes) {
            for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
                noc_async_read(zeros, dst + off, bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE);
            }
        };
        for (uint32_t t = 0; t < w; ++t) {
            // rows k..31: faces 0 and 1 from row k (k < 16) or faces 2 and 3 from row k - 16, the rest whole
            const uint32_t tile = x_l1 + t * x_bytes;
            if (k < 16) {
                zero(tile + k * row_bytes, (16 - k) * row_bytes);
                zero(tile + face_bytes + k * row_bytes, (16 - k) * row_bytes);
                zero(tile + 2 * face_bytes, 2 * face_bytes);
            } else {
                zero(tile + 2 * face_bytes + (k - 16) * row_bytes, (32 - k) * row_bytes);
                zero(tile + 3 * face_bytes + (k - 16) * row_bytes, (32 - k) * row_bytes);
            }
            for (uint32_t i = 0; i < n_states; ++i) {
                const auto state = TensorAccessor(x_args, get_arg_val<uint32_t>(8 + i), x_bytes);
                const uint64_t src = state.get_noc_addr(col0 + t);
                const uint32_t slot = scratch + ((i * w + t) * 2) * granule;
                noc_async_read(src, slot, granule);
                noc_async_read(src + face_bytes, slot + granule, granule);
            }
        }
        noc_async_read_barrier();
        // the granules' first row_bytes to row i of faces 0 and 1 (i < 16) or 2 and 3
        for (uint32_t t = 0; t < w; ++t) {
            const uint32_t tile = x_l1 + t * x_bytes;
            for (uint32_t i = 0; i < n_states; ++i) {
                const uint32_t slot = scratch + ((i * w + t) * 2) * granule;
                const uint32_t face0 = i < 16 ? 0 : 2 * face_bytes, row = (i & 15) * row_bytes;
                noc_async_read(get_noc_addr(slot), tile + face0 + row, row_bytes);
                noc_async_read(get_noc_addr(slot + granule), tile + face0 + face_bytes + row, row_bytes);
            }
        }
    }
    // C lands here from the root: reserved before anything is pushed, so the write pointer is the buffer's start everywhere
    cb_reserve_back(cb_c, 1);
    const uint32_t c_l1 = get_write_ptr(cb_c);

    if (m == 0) {
        uint32_t constants[5];
        const uint32_t cbs[5] = {cb_eye, cb_ones_rows, cb_ones_cols, cb_keep, cb_eye_d};
        for (uint32_t i = 0; i < 5; ++i) {
            cb_reserve_back(cbs[i], 1);
            constants[i] = get_write_ptr(cbs[i]);
            zero_tile(constants[i], f_bytes);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* eye = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(constants[0]);
        volatile tt_l1_ptr uint32_t* ones_rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(constants[1]);
        volatile tt_l1_ptr uint32_t* ones_cols = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(constants[2]);
        volatile tt_l1_ptr uint32_t* keep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(constants[3]);
        volatile tt_l1_ptr uint32_t* eye_d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(constants[4]);
        for (uint32_t i = 0; i < 32; ++i) {
            eye[at(i, i)] = one_f32;
            eye_d[at(i, i)] = one_f32;
        }
        for (uint32_t i = 0; i < k; ++i) {
            for (uint32_t c = 0; c < 32; ++c) {
                ones_rows[at(i, c)] = one_f32;
                ones_cols[at(c, i)] = one_f32;
            }
            for (uint32_t j = 0; j < nq; ++j) {
                keep[at(i, j)] = one_f32;
            }
        }
        cb_push_back(cb_x, w);
        cb_push_back(cb_q, w);
        for (uint32_t i = 0; i < 5; ++i) {
            cb_push_back(cbs[i], 1);
        }

        volatile tt_l1_ptr uint32_t* partial =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_named_compile_time_arg_val("partial_sem")));
        noc_semaphore_wait(partial, group);
        cb_reserve_back(cb_gather, 2 * group);
        cb_push_back(cb_gather, 2 * group);

        cb_wait_front(cb_c_send, 1);
        const uint32_t c_tile = get_read_ptr(cb_c_send);
        for (uint32_t i = 0; i < group; ++i) {
            const uint32_t cx = get_arg_val<uint32_t>(xy0 + 2 * i), cy = get_arg_val<uint32_t>(xy0 + 1 + 2 * i);
            noc_async_write(c_tile, get_noc_addr(cx, cy, c_l1), f_bytes);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < group; ++i) {
            const uint32_t cx = get_arg_val<uint32_t>(xy0 + 2 * i), cy = get_arg_val<uint32_t>(xy0 + 1 + 2 * i);
            noc_semaphore_inc(get_noc_addr(cx, cy, c_sem_addr), 1);
        }
        cb_pop_front(cb_c_send, 1);
    } else {
        noc_async_read_barrier();
        cb_push_back(cb_x, w);
        cb_push_back(cb_q, w);
    }

    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_sem_addr), 1);
    cb_push_back(cb_c, 1);
}
