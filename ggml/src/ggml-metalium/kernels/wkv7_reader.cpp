// SPDX-License-Identifier: MIT

#include <cstdint>

namespace {
constexpr uint32_t c_natstage = 21, c_spanstage = 22;

// The reader moves 32-byte tile half-rows (row r of a tile, one column face, at face_row(r), + 512 for face 1). A NoC
// DRAM read needs source and L1 destination at one offset mod NOC_DRAM_READ_ALIGNMENT_BYTES; where that unit is wider
// than a half-row, the half-row is read with its aligned unit into c_spanstage and copied into its tile from L1.
constexpr uint32_t c_half = 32, c_unit = NOC_DRAM_READ_ALIGNMENT_BYTES;
constexpr uint32_t c_spans = 4 * 2048 / c_unit;   // c_spanstage holds 4 tiles (wkv7.cpp)
struct half_row { uint64_t src; uint32_t dst; };

constexpr uint32_t face_row(uint32_t r) { return (r / 16) * 1024 + (r % 16) * 32; }

// Reads half-rows row(0) .. row(n - 1); every one is in place on return.
template <typename Row>
void read_half_rows(uint32_t n, Row row) {
    if constexpr (c_unit <= c_half) {
        for (uint32_t k = 0; k < n; k++) {
            const half_row x = row(k);
            noc_async_read(x.src, x.dst, c_half);
        }
        noc_async_read_barrier();
    } else {
        // CB bases are DRAM-aligned, so each staging slot is one aligned unit.
        const uint32_t stage = get_write_ptr(c_spanstage);
        for (uint32_t k0 = 0; k0 < n; k0 += c_spans) {
            const uint32_t k1 = n - k0 < c_spans ? n : k0 + c_spans;
            for (uint32_t k = k0; k < k1; k++) {
                noc_async_read(row(k).src & ~uint64_t(c_unit - 1), stage + (k - k0) * c_unit, c_unit);
            }
            noc_async_read_barrier();
            for (uint32_t k = k0; k < k1; k++) {
                const half_row x = row(k);
                const uint32_t at = stage + (k - k0) * c_unit + uint32_t(x.src & (c_unit - 1));
                noc_async_read(get_noc_addr(at), x.dst, c_half);
            }
            noc_async_read_barrier();
        }
    }
}
}  // namespace

void kernel_main() {
    // Runtime args:
    //  [0] H heads per sequence   [1] L chunk length cl (32)   [2] St tile columns per head dim (S/32)
    //  [3] Ht tile rows one token takes in a [T, H, S] operand (H/32, rounded up)   [4] G sequences in the batch
    //  [5..10] in_addr: DRAM base addresses of the inputs (r, w, k, v, a, b); one accessor, address swapped per tensor
    //  [11] st_addr state buffer   [12] Lreal real tokens per sequence (the reader pads a partial last chunk with neutral tokens)
    //  [13] sels_addr, [14] cst_addr: unused   [15] nc chunks per sequence   [16..17] inst_start, inst_end of this core
    uint32_t H  = get_arg_val<uint32_t>(0);
    uint32_t L  = get_arg_val<uint32_t>(1);     // = cl (on-device chunk size, always 32)
    uint32_t St = get_arg_val<uint32_t>(2);
    uint32_t Ht = get_arg_val<uint32_t>(3);
    uint32_t G  = get_arg_val<uint32_t>(4);
    uint32_t in_addr[6]; for (uint32_t i = 0; i < 6; i++) in_addr[i] = get_arg_val<uint32_t>(5 + i);
    uint32_t st_addr   = get_arg_val<uint32_t>(11);
    uint32_t Lreal     = get_arg_val<uint32_t>(12);   // real tokens/seq (>= cl; partial-chunk tail padded neutral)
    uint32_t sels_addr = get_arg_val<uint32_t>(13);
    uint32_t cst_addr  = get_arg_val<uint32_t>(14);
    uint32_t nc         = get_arg_val<uint32_t>(15);
    uint32_t inst_start = get_arg_val<uint32_t>(16);
    uint32_t inst_end   = get_arg_val<uint32_t>(17);

    const uint32_t tb  = get_tile_size(c_natstage);    // 2048 bytes per 32x32 bf16 tile
    const uint32_t NS  = St * St;                      // tiles per [S,S] head state = 4
    const uint32_t nst = St * St * 32;                 // elements per head state row-block

    constexpr uint32_t IN_NA = TensorAccessorArgs<0>::num_compile_time_args();
    constexpr auto in_args   = TensorAccessorArgs<0>();
    constexpr auto st_args   = TensorAccessorArgs<IN_NA>();
    const auto st_acc   = TensorAccessor(st_args,  st_addr,   tb);
    // tensor_args = {inputs, state}: two accessors, in (idx 0) and state.
    (void)sels_addr; (void)cst_addr;

    // The const tiles (tri, masks, ident) are generated on the device by the compute kernel, not streamed here.

    // Outer NB-instance groups, inner chunks (matches the compute consumer).
    constexpr uint32_t NBr = 2;
    for (uint32_t g0 = inst_start; g0 < inst_end; g0 += NBr) {
        uint32_t nb = (inst_end - g0) < NBr ? (inst_end - g0) : NBr;
        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t gi = 0; gi < nb; gi++) {
                uint32_t inst = g0 + gi, sq = inst / H, h = inst % H;
                // lh = intra-tile row for head h; ht = the 32-head tile row h lives in.
                uint32_t ht = h / 32, lh = h % 32;
                uint32_t cl_real = Lreal - c * L;            // L == cl (chunk size); c*cl < Lreal always
                if (cl_real > L) cl_real = L;

                // Token t's row of head h is row lh of its source tile; its two column-face half-rows at face_row(lh) and + 512 are
                // written into row t of the dest tile, selected by byte offset. Tokens past cl_real are neutral.
                // Half-row k: col tile k / (2 cl_real), token (k / 2) % cl_real, column face k % 2.
                const uint32_t soff = face_row(lh);
                for (uint32_t inp = 0; inp < 6; inp++) {
                    const auto in_acc = TensorAccessor(in_args, in_addr[inp], tb);
                    cb_reserve_back(c_natstage, St);
                    const uint32_t wp = get_write_ptr(c_natstage);
                    const uint16_t neutral = (inp == 1) ? 0x3F80 : 0x0000;   // w -> 1.0, else 0.0
                    for (uint32_t st = 0; st < St; st++) {
                        for (uint32_t t = cl_real; t < L; t++) {
                            volatile tt_l1_ptr uint16_t* p0 = (volatile tt_l1_ptr uint16_t*)(wp + st * tb + face_row(t));
                            volatile tt_l1_ptr uint16_t* p1 = p0 + 256;   // column face 1, 512 B on
                            for (uint32_t e = 0; e < 16; e++) { p0[e] = neutral; p1[e] = neutral; }
                        }
                    }
                    const uint32_t base = (sq * Lreal + c * L) * (Ht * St) + ht * St;
#ifdef WKV7_INPUT_FLAT
                    // Under WKV7_INPUT_FLAT, inputs 1..4 use the flat embedding layout [T, n_embd] instead of the reshaped [S, H, T]; inputs
                    // 0 and 5 (a, b) stay on the reshaped path. Head h's slice occupies column tiles [h*St, h*St + St); token tg is source
                    // row tg % 32 of row-tile page tg / 32, each page holding H*St column tiles. Destination packing is unchanged.
                    const uint32_t tg0 = sq * Lreal + c * L;   // global token base for this chunk
                    const uint32_t cpr = H * St;               // col-tiles per row-tile (= n_embd/32)
#endif
                    read_half_rows(St * cl_real * 2, [&](uint32_t k) {
                        const uint32_t st = k / (2 * cl_real), t = (k / 2) % cl_real, face = (k % 2) * 512;
                        const uint32_t dst = wp + st * tb + face_row(t) + face;
#ifdef WKV7_INPUT_FLAT
                        if (inp >= 1 && inp <= 4) {
                            const uint32_t tg = tg0 + t;
                            return half_row{in_acc.get_noc_addr((tg / 32) * cpr + h * St + st, face_row(tg % 32) + face),
                                            dst};
                        }
#endif
                        return half_row{in_acc.get_noc_addr(base + t * (Ht * St) + st, soff + face), dst};
                    });
                    cb_push_back(c_natstage, St);
                }

                if (c == 0) {
                    // Dest tile (it, jt) at wp + (it*St + jt)*tb; its row r takes one source row's two half-rows (k: tile k / 64, row (k / 2) % 32, face k % 2).
                    cb_reserve_back(c_natstage, NS);
                    const uint32_t wp = get_write_ptr(c_natstage);
#ifdef WKV7_STATE_FOLDED
                    // Row-folded state [1,G,Es/32,32]: head h's [S,S] is dense. For dest tile (it,jt) row r the source folded row is
                    // h*(NS*32) + it*(St*32) + St*r + jt (state row i -> folded rows St*i .. St*i + St-1, one per column tile); both column
                    // faces are read in full. TPS = NS*H = tiles per sequence in the folded buffer.
                    const uint32_t TPS = NS * H;
                    read_half_rows(NS * 64, [&](uint32_t k) {
                        const uint32_t tile = k / 64, it = tile / St, jt = tile % St, r = (k / 2) % 32;
                        const uint32_t face = (k % 2) * 512;
                        const uint32_t flr  = h * (NS * 32) + it * (St * 32) + St * r + jt;
                        return half_row{st_acc.get_noc_addr(sq * TPS + flr / 32, face_row(flr % 32) + face),
                                        wp + tile * tb + face_row(r) + face};
                    });
#else
                    // Canonical flat-strip state [Gpad, S*S*H]: head h's [S,S] sits at tiles h*(NS*32)+i*St+jt, only row srow=sq%32 valid per tile.
                    const uint32_t tpr  = NS * 32 * H;          // tiles per flat-strip row (= S*S*H/32)
                    const uint32_t srow = sq % 32;              // source intra-tile row
                    read_half_rows(NS * 64, [&](uint32_t k) {
                        const uint32_t tile = k / 64, it = tile / St, jt = tile % St, r = (k / 2) % 32;
                        const uint32_t face = (k % 2) * 512;
                        const uint32_t src_page = (sq / 32) * tpr + h * (NS * 32) + (it * 32 + r) * St + jt;
                        return half_row{st_acc.get_noc_addr(src_page, face_row(srow) + face),
                                        wp + tile * tb + face_row(r) + face};
                    });
#endif
                    cb_push_back(c_natstage, NS);
                }
            }
        }
    }
    (void)NS; (void)nst;
}
