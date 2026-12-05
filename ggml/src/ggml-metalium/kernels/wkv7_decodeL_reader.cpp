// SPDX-License-Identifier: MIT

#include <cstdint>

// WKV7 decodeL reader kernel
namespace {
constexpr uint32_t c_natstage = 21, c_spanstage = 22;
constexpr uint32_t c_tri = 7, c_maskSL = 19, c_maskLI = 20, c_ident = 28;

// The reader moves 32-byte tile half-rows: row r of a tile, one column face, at face_row(r) (+ 512 for face 1).
// A NoC DRAM read takes its source and L1 destination at one offset mod NOC_DRAM_READ_ALIGNMENT_BYTES; where that
// unit is wider than a half-row, a half-row is read with its enclosing aligned unit into c_spanstage and copied into
// its tile from local L1 (16-byte rule).
constexpr uint32_t c_half = 32, c_unit = NOC_DRAM_READ_ALIGNMENT_BYTES;
constexpr uint32_t c_spans = 4 * 2048 / c_unit;   // c_spanstage holds 4 tiles (wkv7.cpp)
struct half_row { uint64_t src; uint32_t dst; };

constexpr uint32_t face_row(uint32_t r) { return (r / 16) * 1024 + (r % 16) * 32; }

// Reads the half-rows row(0) .. row(n - 1); every one is in place when it returns.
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
    // Runtime args: 0 H (heads per group), 1 L (tokens, 1..32), 2 St (tiles per head dim), 3 Ht (tile rows per head),
    // 4 G, 5..10 base addresses of [a, w, k, v, r, b], 11 state address, 12..15 unused here (kept for arg-index
    // alignment with the other kernels), 16..17 instance range [inst_start, inst_end).
    uint32_t H  = get_arg_val<uint32_t>(0);
    uint32_t L  = get_arg_val<uint32_t>(1);     // token count (1..32)
    uint32_t St = get_arg_val<uint32_t>(2);
    uint32_t Ht = get_arg_val<uint32_t>(3);
    uint32_t G  = get_arg_val<uint32_t>(4);
    uint32_t in_addr[6]; for (uint32_t i = 0; i < 6; i++) in_addr[i] = get_arg_val<uint32_t>(5 + i);
    uint32_t st_addr   = get_arg_val<uint32_t>(11);
    uint32_t selh_addr = get_arg_val<uint32_t>(12);
    uint32_t sels_addr = get_arg_val<uint32_t>(13);
    uint32_t cst_addr  = get_arg_val<uint32_t>(14);
    uint32_t nc         = get_arg_val<uint32_t>(15);
    uint32_t inst_start = get_arg_val<uint32_t>(16);
    uint32_t inst_end   = get_arg_val<uint32_t>(17);
    (void)selh_addr; (void)sels_addr; (void)G; (void)nc;

    const uint32_t tb  = get_tile_size(c_natstage);
    // ntok: input tiles per instance; NS: [S, S] state tiles per head
    const uint32_t ntok = L * Ht * St;
    const uint32_t NS  = St * St;
    // All six inputs share one input accessor (they differ only in the runtime base address in_addr[inp]); the state
    // has its own. Do not construct a third accessor: no sel / cst accessor args are appended, so it would read past
    // the compile-time args.
    constexpr uint32_t IN_NA = TensorAccessorArgs<0>::num_compile_time_args();
    constexpr auto in_args   = TensorAccessorArgs<0>();
    // State accessor starts immediately after the input accessor's CT arg block.
    constexpr auto st_args   = TensorAccessorArgs<IN_NA>();
    const auto st_acc   = TensorAccessor(st_args,  st_addr,   tb);
    // The constants (c_tri etc.) are generated in the compute kernel, not read here.
    (void)cst_addr; (void)c_tri; (void)c_maskSL; (void)c_maskLI; (void)c_ident;

    for (uint32_t inst = inst_start; inst < inst_end; inst++) {
        // sq: sequence, h: head in group, ht: tile row of head h, lh: row within that tile.
        uint32_t sq = inst / H, h = inst % H, ht = h / 32, lh = h % 32;

        // Head h's input row is row lh of its source tile: two column-face half-rows at soff and soff + 512.
        const uint32_t soff = face_row(lh);

        // PHASE 1: seed the state. Head h's [S, S] state for sequence sq is NS = St * St source tiles; only
        // intra-tile row srow = sq % 32 of each carries data. Dest tile (it, jt) is at wp + (it * St + jt) * tb, its
        // row r taking one source row's two half-rows (half-row k: tile k / 64, row (k / 2) % 32, face k % 2).
        cb_reserve_back(c_natstage, NS);
        { const uint32_t wp = get_write_ptr(c_natstage);
#ifdef WKV7_STATE_FOLDED
          // Row-folded state [1, G, Es/32, 32]: head h's [S, S] is dense (a logical reshape; bytes stay face-tiled).
          // State row i maps to folded rows St * i .. St * i + St - 1, one per column tile; TPS = tiles per sequence.
          const uint32_t TPS = NS * H;
          read_half_rows(NS * 64, [&](uint32_t k) {
              const uint32_t tile = k / 64, it = tile / St, jt = tile % St, r = (k / 2) % 32, face = (k % 2) * 512;
              const uint32_t flr = h * (NS * 32) + it * (St * 32) + St * r + jt;   // folded logical row
              return half_row{st_acc.get_noc_addr(sq * TPS + flr / 32, face_row(flr % 32) + face),
                              wp + tile * tb + face_row(r) + face};
          });
#else
          // Canonical flat-strip state [Gpad, S*S*H]: head h's [S,S] scattered across source tiles,
          // only intra-tile row srow=sq%32 valid (32x pad waste).
          const uint32_t tpr  = NS * 32 * H;            // tiles per flat-strip row (= S*S*H/32)
          const uint32_t srow = sq % 32;                // source intra-tile row
          read_half_rows(NS * 64, [&](uint32_t k) {
              const uint32_t tile = k / 64, it = tile / St, jt = tile % St, r = (k / 2) % 32, face = (k % 2) * 512;
              const uint32_t src_page = (sq / 32) * tpr + h * (NS * 32) + (it * 32 + r) * St + jt;
              return half_row{st_acc.get_noc_addr(src_page, face_row(srow) + face), wp + tile * tb + face_row(r) + face};
          });
#endif
        }
        cb_push_back(c_natstage, NS);

        // PHASE 2: per token, the six inputs [a, w, k, v, r, b] each contribute St tiles at dest row 0, so the compute
        // kernel reads every token in the same tile-row position.
        // src_page = (sq * L + t) * Ht * St + ht * St + st; half-row k: col tile k / 2, face k % 2, row lh into dest row 0.
        for (uint32_t t = 0; t < L; t++) {
            // base: starting tile page for token t, head h's tile-row within the input tensor
            uint32_t base = (sq * L + t) * Ht * St + ht * St;
#ifdef WKV7_INPUT_FLAT
            // Inputs 1..4 (w, k, v, r) are read from the flat embedding layout: tile row block tg / 32, row tg % 32,
            // head h's column tiles [h * St, h * St + St). Inputs 0 and 5 (a, b) use the per-head layout below.
            const uint32_t tg    = sq * L + t;
            const uint32_t ffso  = face_row(tg % 32);
            const uint32_t fbase = (tg / 32) * (H * St) + h * St;
#endif
            for (uint32_t inp = 0; inp < 6; inp++) {
                // Construct input accessor freshly per input: each of the 6 inputs has a
                // different DRAM base address (in_addr[inp]) but shares the same CT args.
                const auto in_acc = TensorAccessor(in_args, in_addr[inp], tb);
                cb_reserve_back(c_natstage, St);
                const uint32_t wp = get_write_ptr(c_natstage);
                read_half_rows(St * 2, [&](uint32_t k) {
                    const uint32_t st = k / 2, face = (k % 2) * 512;
#ifdef WKV7_INPUT_FLAT
                    if (inp >= 1 && inp <= 4) {
                        // Flat input: token-row source, head's col-tile page; dest row 0.
                        return half_row{in_acc.get_noc_addr(fbase + st, ffso + face), wp + st * tb + face};
                    }
#endif
                    return half_row{in_acc.get_noc_addr(base + st, soff + face), wp + st * tb + face};
                });
                cb_push_back(c_natstage, St);
            }
        }
    }
}
