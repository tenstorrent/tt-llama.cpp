// SPDX-License-Identifier: MIT

#include "kvq_attend.hpp"

#include <algorithm>
#include <bit>
#include <map>
#include <string>
#include <vector>

#include "kernels/kvq/kvq_block.h"
#include "kv_quant.hpp"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {

namespace {

constexpr uint32_t BATCH = 8;     // records a reader push
constexpr uint32_t MAX_PARTS = 7;  // fp32 partials a finishing core adds (DEST slots 1 .. 7)

// The decoder's L1 page of a record (gguf_linear's merged_page): the codes, then the scale page.
uint32_t page_bytes(ggml_type type) {
    return type == GGML_TYPE_Q8_0 ? 2048 : 1024;
}

// Pages the compute kernel copies into DEST at once (gguf_linear's unit): Q8_0 two 2 KB pages; Q4_0 one, its decode on
// the pack thread.
uint32_t page_unit(ggml_type type) {
    return type == GGML_TYPE_Q8_0 ? 2 : 1;
}

// The split of `n_tiles` N tiles of `kn` K tiles over at most `cores` cores: contiguous runs of the units n kn + k, no
// run shorter than kn / 5 so a split N tile has at most MAX_PARTS partials.
struct work_split {
    uint32_t units, kn, cores;
    uint32_t begin(uint32_t c) const { return uint32_t(uint64_t(units) * c / cores); }
    uint32_t owner(uint32_t u) const { return uint32_t((uint64_t(u + 1) * cores - 1) / units); }
};

work_split split_units(uint32_t n_tiles, uint32_t kn, uint32_t cores) {
    const uint32_t units = n_tiles * kn, least = std::max<uint32_t>(1, (kn + 4) / 5);
    return {units, kn, std::max<uint32_t>(1, std::min(cores, (units + least - 1) / least))};
}

// Per core: g0, g1, KN, partials of its first segment, and the finishing core and slot of its last segment.
struct core_work {
    uint32_t g0 = 0, g1 = 0, parts = 0, finisher = 0, slot = 0;
};

core_work work_of(const work_split & w, uint32_t c) {
    core_work r;
    if (c >= w.cores) {
        return r;
    }
    r.g0 = w.begin(c);
    r.g1 = w.begin(c + 1);
    if (r.g1 <= r.g0) {
        return r;
    }
    const uint32_t first = r.g0 / w.kn, last = (r.g1 - 1) / w.kn;
    if (r.g0 % w.kn != 0 && r.g1 >= (first + 1) * w.kn) {
        r.parts = c - w.owner(first * w.kn);
        TT_FATAL(r.parts >= 1 && r.parts <= MAX_PARTS, "kvq_attend: {} partials on one N tile", r.parts);
    }
    if (r.g1 % w.kn != 0) {
        r.finisher = w.owner((last + 1) * w.kn - 1);
        r.slot = c - w.owner(last * w.kn);
    }
    return r;
}

// The softmax statistics: one FLOAT32 row of 32 (a value a q row) per core of the grid, rows padded to whole tiles, in
// kvq_rows_copies copies (kernels/kvq/kvq_rows.h REPLICAS).
constexpr uint32_t kvq_rows_copies = 8;

uint32_t stats_rows(IDevice * device) {
    const auto grid = device->compute_with_storage_grid_size();
    return (grid.x * grid.y + 31) / 32 * 32;
}

TensorSpec stats_spec(IDevice * device, uint32_t problems) {
    return TensorSpec(ttnn::Shape({1, 1, problems * kvq_rows_copies * stats_rows(device), 32}),
                      TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

// The scores' N tiles a call holds at most (all problems): each core's finished tiles stay in L1 for its row maxima.
constexpr uint32_t SCORE_TILES = 2048;

uint32_t finished_most(uint32_t cores) {
    return SCORE_TILES / cores + 3;
}

// The values pass: the problems a core finishes tiles of at most (one block of sums each in L1).
uint32_t sums_most(uint32_t problems, uint32_t kt, uint32_t cores) {
    const uint32_t finished = (problems * kt + cores - 1) / cores + 2;
    return std::min(problems, (finished + kt - 1) / kt + 1);
}

// Problem p of a call (operation_attributes_t).
struct kvq_problem {
    uint32_t stream, slab, head0, q_row0, mask_slab, mask_row;
};

// The rows core c writes: its own, and the one past the grid's cores, if any.
std::pair<uint32_t, uint32_t> stats_rows_of(uint32_t c, uint32_t cores, uint32_t rows) {
    return {c, c + cores < rows ? c + cores : 0xffffffffu};
}

}  // namespace

namespace kvq_attend_device {

namespace {

kvq_problem problem_of(const operation_attributes_t & a, uint32_t p) {
    const uint32_t at = a.first_problem + p, s = at / a.head_blocks, b = at % a.head_blocks;
    return {a.stream + s * a.stream_step, a.slab + s,        a.head0 + b * a.kv_heads, a.q_row0 + b * a.q_heads,
            a.mask_slab + (a.mask_per_slab ? s : 0), a.mask_row + (a.mask_per_slab ? 0 : s)};
}

uint32_t rows_padded(uint32_t q_heads) {
    return (q_heads + 31) / 32 * 32;
}

const char * op_name(uint32_t pass) {
    return pass == 0 ? "kvq_scores" : "kvq_values";
}

}  // namespace

KvqAttendDeviceOperation::program_factory_t KvqAttendDeviceOperation::select_program_factory(
    const operation_attributes_t &, const tensor_args_t &) {
    return program::KvqAttendProgramFactory{};
}

void KvqAttendDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t & a, const tensor_args_t & t) {
    const char * op = op_name(a.pass);
    TT_FATAL(kv_quant_type(a.type), "{}: Q8_0 or Q4_0 only (got {})", op, ggml_type_name(a.type));
    TT_FATAL(a.head_dim % 32 == 0 && a.kv_heads >= 1 && a.q_heads % a.kv_heads == 0 && a.q_heads <= 32,
             "{}: {} q heads over {} KV heads of {}", op, a.q_heads, a.kv_heads, a.head_dim);
    TT_FATAL(a.n_kv >= 1 && a.n_kv % 32 == 0 && a.n_kv <= a.capacity && a.capacity % 32 == 0,
             "{}: {} rows of a {}-row stream", op, a.n_kv, a.capacity);
    TT_FATAL(a.blocks >= 1 && a.n_kv / 32 % a.blocks == 0, "{}: {} rows in {} blocks", op, a.n_kv, a.blocks);
    TT_FATAL(a.problems >= 1 && a.problems <= 32 && (a.problems == 1 || a.blocks == 1) && (a.head_blocks == 1 || a.q_heads == 32) &&
                 a.head_blocks >= 1 && a.stream_step <= 1 && a.problems * a.n_kv / 32 <= SCORE_TILES,
             "{}: {} problems of {} q rows over {} rows", op, a.problems, a.q_heads, a.n_kv);
    const kvq_problem last = problem_of(a, a.problems - 1);
    const auto x = t.x.logical_shape();
    TT_FATAL(t.x.layout() == Layout::TILE && t.x.dtype() == DataType::BFLOAT16 && x.rank() == 4 && x[0] == 1 &&
                 t.x.memory_config().is_dram() && !t.x.is_sharded(),
             "{}: the input must be BFLOAT16 TILE in DRAM", op);
    TT_FATAL(a.q_row0 % 32 == 0 && (a.problems == 1 || a.head_blocks * a.kv_heads == a.heads_total) &&
                 last.head0 + a.kv_heads <= a.heads_total,
             "{}: KV heads {} + {} of {}, q rows from {}", op, last.head0, a.kv_heads, a.heads_total, last.q_row0);
    if (a.pass == 0) {
        TT_FATAL(x[1] > last.slab && x[2] >= last.q_row0 + a.q_heads && x[3] == a.head_dim,
                 "kvq_scores: q must be [1, slabs, rows, {}] with slab {} and rows {} + {} (got {})", a.head_dim,
                 last.slab, last.q_row0, a.q_heads, x);
    } else {
        TT_FATAL(x[1] == 1 && x[2] == a.problems * a.n_kv && x[3] == 32, "kvq_values: the weights must be [1, 1, {}, 32] (got {})",
                 a.problems * a.n_kv, x);
        if (t.out) {
            const auto out = t.out->logical_shape();
            TT_FATAL(t.out->layout() == Layout::TILE && t.out->dtype() == DataType::BFLOAT16 && out.rank() == 4 &&
                         out[0] == 1 && out[1] > last.slab && out[2] >= last.q_row0 + a.q_heads && out[3] == a.head_dim &&
                         t.out->memory_config().is_dram() && !t.out->is_sharded(),
                     "kvq_values: the output must be [1, slabs, rows, {}] BFLOAT16 TILE in DRAM with slab {} and rows {} + {} "
                     "(got {})", a.head_dim, last.slab, last.q_row0, a.q_heads, out);
        } else {
            TT_FATAL(a.problems == 1 && a.q_row0 == 0 && a.slab == 0,
                     "kvq_values: q rows from {} of slab {} with no output to write them into", a.q_row0, a.slab);
        }
    }
    const uint32_t width = a.heads_total * a.head_dim;
    const auto records = t.records.logical_shape();
    TT_FATAL(records.rank() == 4 && records[3] * 4 == kvq::record_bytes(a.type) && records[2] % (width / 32) == 0 &&
                 records[2] / (width / 32) * 32 >= (std::max(a.stream, last.stream) + 1) * a.capacity,
             "{}: the records are not those of a {} cache with stream {} of {} rows of {}", op, ggml_type_name(a.type),
             last.stream, a.capacity, width);
    TT_FATAL(!t.positions || a.pass == 0, "kvq_values: no position page");
    TT_FATAL(!t.stats || t.stats->tensor_spec() == stats_spec(t.x.device(), a.problems),
             "{}: the statistics are not [1, 1, {}, 32] FLOAT32 TILE", op,
             a.problems * kvq_rows_copies * stats_rows(t.x.device()));
    if (t.mask) {
        const auto mask = t.mask->logical_shape();
        TT_FATAL(a.pass == 0 && t.stats && t.mask->layout() == Layout::TILE &&
                     (t.mask->dtype() == DataType::BFLOAT16 || t.mask->dtype() == DataType::FLOAT32) && mask.rank() == 4 &&
                     mask[0] > std::max(a.mask_slab, last.mask_slab) && mask[1] == 1 &&
                     mask[2] > std::max(a.mask_row, last.mask_row) && mask[3] == a.n_kv &&
                     t.mask->memory_config().is_dram() && !t.mask->is_sharded(),
                 "kvq_scores: the mask must be [slabs, 1, rows, {}] BFLOAT16 or FLOAT32 TILE in DRAM holding row {} of slab {}, "
                 "with the statistics (got {})", a.n_kv, last.mask_row, last.mask_slab, mask);
    }
    if (t.positions) {
        TT_FATAL(t.positions->dtype() == DataType::INT32 && t.positions->layout() == Layout::ROW_MAJOR &&
                     t.positions->memory_config().is_dram() && !t.positions->is_sharded(),
                 "kvq_scores: the position page must be INT32 ROW_MAJOR in DRAM");
    }
}

void KvqAttendDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t & a, const tensor_args_t & t) {
    validate_on_program_cache_miss(a, t);
}

KvqAttendDeviceOperation::spec_return_value_t KvqAttendDeviceOperation::compute_output_specs(
    const operation_attributes_t & a, const tensor_args_t & t) {
    if (a.pass == 1 && t.out) {
        return t.out->tensor_spec();
    }
    if (a.pass == 0) {
        return TensorSpec(ttnn::Shape({1, a.problems * a.blocks, rows_padded(a.q_heads), a.n_kv / a.blocks}),
                          TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    }
    return TensorSpec(ttnn::Shape({1, 1, a.q_heads, a.head_dim}),
                      TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

KvqAttendDeviceOperation::tensor_return_value_t KvqAttendDeviceOperation::create_output_tensors(
    const operation_attributes_t & a, const tensor_args_t & t) {
    if (a.pass == 1 && t.out) {
        return *t.out;
    }
    return ttnn::create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t KvqAttendDeviceOperation::compute_program_hash(const operation_attributes_t & a, const tensor_args_t & t) {
    // n_kv, the stream and the addresses are runtime arguments; the weights' shape follows n_kv.
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<KvqAttendDeviceOperation>, a.pass, a.type,
                                                      a.kv_heads, a.head_dim, a.q_heads, a.capacity, a.heads_total, a.problems,
                                                      a.pass == 0 ? t.x.tensor_spec() : t.records.tensor_spec(),
                                                      t.records.tensor_spec(), t.positions.has_value(), t.stats.has_value(),
                                                      t.out.has_value(), t.mask ? t.mask->dtype() : DataType::INVALID);
}

namespace program {

namespace {

void set_args(Program & prog, const KvqAttendProgramFactory::shared_variables_t & v, const operation_attributes_t & a,
              const tensor_args_t & t, const Tensor & out) {
    IDevice * device = t.x.device();
    const uint32_t kt = a.kv_heads * a.head_dim / 32, nt = a.n_kv / 32, dt = a.head_dim / 32;
    // scores: N tiles are token tiles over the KT records of a token tile; values: channel tiles over token tiles;
    // problem p's N tiles after those of the problems before it
    const uint32_t per_problem = a.pass == 0 ? nt : kt, cores = static_cast<uint32_t>(v.cores.size());
    const work_split w = split_units(a.problems * per_problem, a.pass == 0 ? kt : nt, cores);
    const uint32_t pos = t.positions ? static_cast<uint32_t>(t.positions->buffer()->address()) : 0;
    const uint32_t stats = t.stats ? static_cast<uint32_t>(t.stats->buffer()->address()) : 0;
    const uint32_t rows = stats_rows(device);
    const uint32_t mask = t.mask ? static_cast<uint32_t>(t.mask->buffer()->address()) : 0;
    // Each problem's first tile in q (pass 0) or the output (pass 1) (slabs of whole tiles of rows), its stream, its
    // mask row; its first record tile and record.
    const uint32_t slab_rows = a.pass == 0 ? t.x.logical_shape()[2] : t.out ? t.out->logical_shape()[2] : a.q_heads;
    const uint32_t mask_rows = t.mask ? t.mask->logical_shape()[2] : 0;
    std::vector<uint32_t> writer_table, reader_table;
    for (uint32_t p = 0; p < a.problems; p++) {
        const kvq_problem q = problem_of(a, p);
        writer_table.insert(writer_table.end(),
                            {(q.slab * ((slab_rows + 31) / 32) + q.q_row0 / 32) * dt, q.stream,
                             t.mask ? (q.mask_slab * ((mask_rows + 31) / 32) + q.mask_row / 32) * nt : 0, q.mask_row % 32});
        reader_table.insert(reader_table.end(), {q.stream * a.capacity / 32, q.head0 * dt});
    }
    for (uint32_t c = 0; c < cores; c++) {
        const core_work r = work_of(w, c);
        const CoreCoord f = device->worker_core_from_logical_core(v.cores[r.finisher]);
        const auto [row, row2] = stats_rows_of(c, cores, rows);
        TT_FATAL(a.pass == 1 || !t.stats || r.g1 / w.kn - r.g0 / w.kn <= finished_most(cores),
                 "kvq_scores: {} finished tiles on a core", r.g1 / w.kn - r.g0 / w.kn);
        const uint32_t fa = r.g0 / w.kn, fb = r.g1 / w.kn;
        TT_FATAL(a.pass == 0 || !t.stats || fb <= fa || (fb - 1) / per_problem - fa / per_problem < sums_most(a.problems, kt, cores),
                 "kvq_values: a core finishes tiles of {} problems", (fb - 1) / per_problem - fa / per_problem + 1);
        std::vector<uint32_t> reader_args{static_cast<uint32_t>(t.records.buffer()->address()), r.g0, r.g1, w.kn, stats,
                                          c % kvq_rows_copies, a.problems, per_problem};
        reader_args.insert(reader_args.end(), reader_table.begin(), reader_table.end());
        SetRuntimeArgs(prog, v.reader, v.cores[c], reader_args);
        SetRuntimeArgs(prog, v.compute, v.cores[c], {r.g0, r.g1, w.kn, r.parts, per_problem});
        std::vector<uint32_t> writer_args{static_cast<uint32_t>(t.x.buffer()->address()),
                                          static_cast<uint32_t>(out.buffer()->address()),
                                          pos,
                                          r.g0,
                                          r.g1,
                                          w.kn,
                                          r.parts,
                                          static_cast<uint32_t>(f.x),
                                          static_cast<uint32_t>(f.y),
                                          r.slot,
                                          a.q_heads,
                                          stats,
                                          row,
                                          row2,
                                          mask,
                                          a.problems,
                                          per_problem};
        writer_args.insert(writer_args.end(), writer_table.begin(), writer_table.end());
        SetRuntimeArgs(prog, v.writer, v.cores[c], writer_args);
    }
}

CircularBufferConfig cb_config(uint8_t index, tt::DataFormat format, uint32_t page, uint32_t pages,
                               std::optional<Tile> tile = std::nullopt) {
    CircularBufferConfig config = CircularBufferConfig(page * pages, {{index, format}}).set_page_size(index, page);
    if (tile) {
        config.set_tile_dims(index, *tile);
    }
    return config;
}

}  // namespace

KvqAttendProgramFactory::cached_program_t KvqAttendProgramFactory::create(const operation_attributes_t & a,
                                                                         const tensor_args_t & t, Tensor & out) {
    Program prog = CreateProgram();
    IDevice * device = t.x.device();
    const auto grid = device->compute_with_storage_grid_size();
    const CoreRangeSet all(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    const uint32_t kt = a.kv_heads * a.head_dim / 32, dt = a.head_dim / 32, g = a.q_heads / a.kv_heads;
    const bool values = a.pass == 1;
    const uint32_t page = page_bytes(a.type), unit = page_unit(a.type);
    const bool sfpu_pack = a.type == GGML_TYPE_Q4_0;
    const Tile page_tile = unit > 1 ? Tile({32, 32}) : a.type == GGML_TYPE_Q8_0 ? Tile({16, 32}) : Tile({16, 16});
    CreateCircularBuffer(prog, all, cb_config(0, tt::DataFormat::UInt32, page, 4 * BATCH, page_tile));
    // the activation: q's expansion, resident (scores), or the weights' tile a unit (values)
    CreateCircularBuffer(prog, all, cb_config(1, tt::DataFormat::Float16_b, 2048, values ? 16 : kt));
    // scores: q's tiles and the page holding the stream's position; values: the result's rows
    CreateCircularBuffer(prog, all, cb_config(3, tt::DataFormat::Float16_b, 2048, values ? 1 : dt + 1));
    CreateCircularBuffer(prog, all, values ? cb_config(16, tt::DataFormat::Float16_b, 2048, 2)
                                           : cb_config(16, tt::DataFormat::Float32, 4096, 2));
    CreateCircularBuffer(prog, all, cb_config(17, tt::DataFormat::Float32, 4096, 1));
    CreateCircularBuffer(prog, all, cb_config(18, tt::DataFormat::UInt32, 4096, MAX_PARTS, Tile({32, 32})));
    const uint32_t part_sem = CreateSemaphore(prog, all, 0);
    const uint32_t stat_tiles = stats_rows(device) / 32;
    const uint32_t cores = grid.x * grid.y;
    if (t.stats && !values) {
        // the reduce scaler, the masked finished tiles, their row maxima a problem, the row being written
        const uint32_t finished = finished_most(cores);
        CreateCircularBuffer(prog, all, cb_config(2, tt::DataFormat::Float16_b, 2048, 1));
        CreateCircularBuffer(prog, all, cb_config(24, tt::DataFormat::Float32, 4096, finished));
        CreateCircularBuffer(prog, all, cb_config(26, tt::DataFormat::Float32, 4096, std::min(finished, a.problems)));
        CreateCircularBuffer(prog, all, cb_config(19, tt::DataFormat::Float32, 128, 1));
    }
    if (t.stats && values) {
        // the reduce scaler, the sums of every problem a core finishes tiles of, 1 / L as a row, and spread over every
        // row
        const uint32_t problems = sums_most(a.problems, kt, cores);
        CreateCircularBuffer(prog, all, cb_config(2, tt::DataFormat::Float16_b, 2048, 1));
        CreateCircularBuffer(prog, all, cb_config(5, tt::DataFormat::Float32, 4096, problems * stat_tiles));
        CreateCircularBuffer(prog, all, cb_config(6, tt::DataFormat::Float32, 4096, 1));
        CreateCircularBuffer(prog, all, cb_config(7, tt::DataFormat::Float32, 4096, 1));
    }

    const std::map<std::string, std::string> pass = {
        {"KVQ_PASS", std::to_string(a.pass)}, {"KVQ_STATS", t.stats ? "1" : "0"}, {"KVQ_MT", std::to_string(stat_tiles)},
        {"KVQ_MASK", t.mask ? (t.mask->dtype() == DataType::FLOAT32 ? "4" : "2") : "0"}};
    if (t.mask) {  // the mask row being read
        CreateCircularBuffer(prog, all, cb_config(21, tt::DataFormat::Float32, 256, 1));
    }
    std::vector<uint32_t> reader_ct{a.heads_total * dt, kvq::record_bytes(a.type), page, BATCH};
    TensorAccessorArgs(*t.records.buffer()).append_to(reader_ct);
    std::vector<uint32_t> writer_ct{kt, dt, g, part_sem};
    TensorAccessorArgs(*t.x.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*out.buffer()).append_to(writer_ct);
    if (t.stats) {
        if (values) {
            reader_ct.push_back(stat_tiles);
            TensorAccessorArgs(*t.stats->buffer()).append_to(reader_ct);
        } else {
            TensorAccessorArgs(*t.stats->buffer()).append_to(writer_ct);
        }
    }
    if (t.mask) {
        TensorAccessorArgs(*t.mask->buffer()).append_to(writer_ct);
    }
    shared_variables_t v;
    DataMovementConfig reader;
    reader.processor = DataMovementProcessor::RISCV_1;
    reader.noc = NOC::RISCV_1_default;
    reader.compile_args = reader_ct;
    reader.defines = pass;
    DataMovementConfig writer;
    writer.processor = DataMovementProcessor::RISCV_0;
    writer.noc = NOC::RISCV_0_default;
    writer.compile_args = writer_ct;
    writer.defines = pass;
    ComputeConfig compute;
    compute.math_fidelity = MathFidelity::HiFi4;
    compute.fp32_dest_acc_en = true;
    compute.dst_full_sync_en = true;
    compute.defines = {{"GGUF_FMT", a.type == GGML_TYPE_Q8_0 ? "1" : "2"},
                       {"GGUF_MROWS", "32"},
                       {"GGUF_PAGE_UNIT", std::to_string(unit)},
                       {"GGUF_SFPU_PACK", sfpu_pack ? "1" : "0"},
                       {"GGUF_PAGE_ENTRIES", std::to_string(page / 128)},
                       {"KVQ_ACT_RESIDENT", values ? "0" : "1"},
                       {"KVQ_VALUES", values ? "1" : "0"},
                       {"KVQ_STATS", t.stats ? "1" : "0"},
                       {"KVQ_MT", std::to_string(stat_tiles)}};
    v.reader = CreateMetaliumKernel(prog, "kvq_attend_reader", all, reader);
    v.writer = CreateMetaliumKernel(prog, "kvq_attend_writer", all, writer);
    v.compute = CreateMetaliumKernel(prog, "kvq_attend_compute", all, compute);
    v.cores = corerange_to_cores(all, grid.x * grid.y, true);
    set_args(prog, v, a, t, out);
    return {std::move(prog), std::move(v)};
}

void KvqAttendProgramFactory::override_runtime_arguments(cached_program_t & cached, const operation_attributes_t & a,
                                                         const tensor_args_t & t, Tensor & out) {
    set_args(cached.program, cached.shared_variables, a, t, out);
}

}  // namespace program

}  // namespace kvq_attend_device

namespace kvq_softmax_device {

namespace {

// The problems of the statistics: a block of rows each.
uint32_t softmax_problems(const tensor_args_t & t) {
    return t.maxima.logical_shape()[2] / (kvq_rows_copies * stats_rows(t.scores.device()));
}

}  // namespace

KvqSoftmaxDeviceOperation::program_factory_t KvqSoftmaxDeviceOperation::select_program_factory(
    const operation_attributes_t &, const tensor_args_t &) {
    return program::KvqSoftmaxProgramFactory{};
}

void KvqSoftmaxDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t &, const tensor_args_t & t) {
    const auto scores = t.scores.logical_shape();
    TT_FATAL(t.scores.layout() == Layout::TILE && t.scores.dtype() == DataType::FLOAT32 && scores.rank() == 4 &&
                 scores[0] == 1 && scores[2] == 32 && t.scores.memory_config().is_dram() && !t.scores.is_sharded(),
             "kvq_softmax: the scores must be [1, R, 32, W] FLOAT32 TILE in DRAM (got {})", scores);
    TT_FATAL(t.weights.layout() == Layout::TILE && t.weights.dtype() == DataType::BFLOAT16 &&
                 t.weights.logical_shape() == ttnn::Shape({1, 1, scores[1] * scores[3], 32}) &&
                 t.weights.memory_config().is_dram() && !t.weights.is_sharded(),
             "kvq_softmax: the weights must be [1, 1, n_kv, 32] BFLOAT16 TILE in DRAM");
    const uint32_t problems = softmax_problems(t);
    TT_FATAL(problems >= 1 && scores[1] * scores[3] / 32 % problems == 0 && scores[1] * scores[3] / 32 <= SCORE_TILES,
             "kvq_softmax: {} problems over the scores {}", problems, scores);
    for (const Tensor * stats : {&t.maxima, &t.sums}) {
        TT_FATAL(stats->tensor_spec() == stats_spec(t.scores.device(), problems),
                 "kvq_softmax: the statistics are not [1, 1, {}, 32] FLOAT32 TILE",
                 problems * kvq_rows_copies * stats_rows(t.scores.device()));
    }
}

void KvqSoftmaxDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t & a, const tensor_args_t & t) {
    validate_on_program_cache_miss(a, t);
}

KvqSoftmaxDeviceOperation::spec_return_value_t KvqSoftmaxDeviceOperation::compute_output_specs(
    const operation_attributes_t &, const tensor_args_t & t) {
    return t.weights.tensor_spec();
}

KvqSoftmaxDeviceOperation::tensor_return_value_t KvqSoftmaxDeviceOperation::create_output_tensors(
    const operation_attributes_t &, const tensor_args_t & t) {
    return t.weights;
}

ttsl::hash::hash_t KvqSoftmaxDeviceOperation::compute_program_hash(const operation_attributes_t & a, const tensor_args_t &) {
    // The tile count, the split and the addresses are runtime arguments.
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<KvqSoftmaxDeviceOperation>, a.scale);
}

namespace program {

namespace {

void set_args(Program & prog, const KvqSoftmaxProgramFactory::shared_variables_t & v, const tensor_args_t & t) {
    const uint32_t tiles = static_cast<uint32_t>(t.scores.physical_volume() / 1024);
    const uint32_t cores = static_cast<uint32_t>(v.cores.size()), rows = stats_rows(t.scores.device());
    const uint32_t problems = softmax_problems(t), per_problem = tiles / problems;
    for (uint32_t c = 0; c < cores; c++) {
        const uint32_t t0 = uint32_t(uint64_t(tiles) * c / cores), t1 = uint32_t(uint64_t(tiles) * (c + 1) / cores);
        TT_FATAL(t1 - t0 <= SCORE_TILES / cores + 2, "kvq_softmax: {} score tiles on a core", t1 - t0);
        const auto [row, row2] = stats_rows_of(c, cores, rows);
        SetRuntimeArgs(prog, v.reader, v.cores[c],
                       {static_cast<uint32_t>(t.maxima.buffer()->address()),
                        static_cast<uint32_t>(t.scores.buffer()->address()), t0, t1, c % kvq_rows_copies, per_problem});
        SetRuntimeArgs(prog, v.compute, v.cores[c], {t0, t1, per_problem});
        SetRuntimeArgs(prog, v.writer, v.cores[c],
                       {static_cast<uint32_t>(t.weights.buffer()->address()),
                        static_cast<uint32_t>(t.sums.buffer()->address()), t0, t1, row, row2, per_problem, problems});
    }
}

}  // namespace

KvqSoftmaxProgramFactory::cached_program_t KvqSoftmaxProgramFactory::create(const operation_attributes_t & a,
                                                                           const tensor_args_t & t, Tensor &) {
    Program prog = CreateProgram();
    IDevice * device = t.scores.device();
    const auto grid = device->compute_with_storage_grid_size();
    const CoreRangeSet all(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    const uint32_t cores = grid.x * grid.y, stat_tiles = stats_rows(device) / 32;
    // A core's tiles: up to its share of the scores' tile budget (they stay in L1 for the sums).
    const uint32_t most = SCORE_TILES / cores + 2;
    const auto cb = [&](uint8_t index, tt::DataFormat format, uint32_t page, uint32_t pages) {
        CreateCircularBuffer(prog, all, CircularBufferConfig(page * pages, {{index, format}}).set_page_size(index, page));
    };
    cb(0, tt::DataFormat::Float32, 4096, stat_tiles);
    cb(1, tt::DataFormat::Float32, 4096, 2);
    cb(2, tt::DataFormat::Float16_b, 2048, 1);
    cb(3, tt::DataFormat::Float32, 4096, 1);
    cb(4, tt::DataFormat::Float32, 4096, 1);
    cb(16, tt::DataFormat::Float16_b, 2048, 2);
    cb(17, tt::DataFormat::Float16_b, 2048, most);
    cb(18, tt::DataFormat::Float32, 4096, 1);
    cb(19, tt::DataFormat::Float32, 128, 1);
    cb(20, tt::DataFormat::Float16_b, 2048, 1);
    std::vector<uint32_t> reader_ct{stat_tiles};
    TensorAccessorArgs(*t.maxima.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.scores.buffer()).append_to(reader_ct);
    std::vector<uint32_t> writer_ct;
    TensorAccessorArgs(*t.weights.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.sums.buffer()).append_to(writer_ct);
    shared_variables_t v;
    DataMovementConfig reader;
    reader.processor = DataMovementProcessor::RISCV_1;
    reader.noc = NOC::RISCV_1_default;
    reader.compile_args = reader_ct;
    DataMovementConfig writer;
    writer.processor = DataMovementProcessor::RISCV_0;
    writer.noc = NOC::RISCV_0_default;
    writer.compile_args = writer_ct;
    writer.defines = {{"KVQ_MT", std::to_string(stat_tiles)}};
    ComputeConfig compute;
    compute.math_fidelity = MathFidelity::HiFi4;
    compute.fp32_dest_acc_en = true;
    compute.compile_args = {stat_tiles, std::bit_cast<uint32_t>(a.scale)};
    v.reader = CreateMetaliumKernel(prog, "kvq_softmax_reader", all, reader);
    v.writer = CreateMetaliumKernel(prog, "kvq_softmax_writer", all, writer);
    v.compute = CreateMetaliumKernel(prog, "kvq_softmax_compute", all, compute);
    v.cores = corerange_to_cores(all, cores, true);
    set_args(prog, v, t);
    return {std::move(prog), std::move(v)};
}

void KvqSoftmaxProgramFactory::override_runtime_arguments(cached_program_t & cached, const operation_attributes_t &,
                                                         const tensor_args_t & t, Tensor &) {
    set_args(cached.program, cached.shared_variables, t);
}

}  // namespace program

}  // namespace kvq_softmax_device

namespace kvq_rotate_write_device {

KvqRotateWriteDeviceOperation::program_factory_t KvqRotateWriteDeviceOperation::select_program_factory(
    const operation_attributes_t &, const tensor_args_t &) {
    return program::KvqRotateWriteProgramFactory{};
}

void KvqRotateWriteDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t & a, const tensor_args_t & t) {
    TT_FATAL(kv_quant_type(a.type), "kvq_rotate_write: Q8_0 or Q4_0 only (got {})", ggml_type_name(a.type));
    for (const Tensor * operand : {&t.src, &t.rot, &t.index, &t.records}) {
        TT_FATAL(operand->storage_type() == ttnn::StorageType::DEVICE && operand->buffer() != nullptr &&
                     operand->memory_config().is_dram() && !operand->is_sharded(),
                 "kvq_rotate_write: DRAM interleaved operands only");
    }
    const auto rot = t.rot.logical_shape();
    const uint32_t n = rot[-1];
    TT_FATAL(t.rot.layout() == Layout::TILE && rot.rank() == 4 && rot[0] == 1 && rot[1] == 1 && rot[2] == n && n % 32 == 0 &&
                 a.width % n == 0 && (t.rot.dtype() == DataType::FLOAT32 || t.rot.dtype() == DataType::BFLOAT16),
             "kvq_rotate_write: the rotation must be [1, 1, n, n] FLOAT32 or BFLOAT16 TILE dividing {} (got {})", a.width, rot);
    TT_FATAL(t.rot.dtype() == t.src.dtype(), "kvq_rotate_write: the rotation's format must be the source's ({} vs {})",
             t.rot.dtype(), t.src.dtype());
    const auto src = t.src.logical_shape();
    TT_FATAL(t.src.layout() == Layout::TILE && (t.src.dtype() == DataType::BFLOAT16 || t.src.dtype() == DataType::FLOAT32) &&
                 src.rank() == 4 && src[0] == 1 && src[1] == 1 &&
                 (a.heads ? src[2] * src[3] == a.width && src[3] == n && src[2] <= 32 : src[2] == 1 && src[3] == a.width),
             "kvq_rotate_write: the source must be one token as [1, 1, 1, {}] or [1, 1, heads, {}] TILE (got {})", a.width, n,
             src);
    TT_FATAL(t.index.layout() == Layout::ROW_MAJOR && t.index.logical_shape()[-1] == 1 &&
                 (t.index.dtype() == DataType::INT32 || t.index.dtype() == DataType::UINT32),
             "kvq_rotate_write: the index must be one 32-bit cache row");
    const auto records = t.records.logical_shape();
    TT_FATAL(records.rank() == 4 && records[3] * 4 == kvq::record_bytes(a.type) && records[2] * 32 >= uint64_t(a.n_rows) * (a.width / 32),
             "kvq_rotate_write: the records are not those of a {} cache of {} rows of {}", ggml_type_name(a.type), a.n_rows,
             a.width);
}

void KvqRotateWriteDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t & a, const tensor_args_t & t) {
    validate_on_program_cache_miss(a, t);
}

KvqRotateWriteDeviceOperation::spec_return_value_t KvqRotateWriteDeviceOperation::compute_output_specs(
    const operation_attributes_t &, const tensor_args_t & t) {
    return t.records.tensor_spec();
}

KvqRotateWriteDeviceOperation::tensor_return_value_t KvqRotateWriteDeviceOperation::create_output_tensors(
    const operation_attributes_t &, const tensor_args_t & t) {
    return t.records;
}

ttsl::hash::hash_t KvqRotateWriteDeviceOperation::compute_program_hash(const operation_attributes_t & a, const tensor_args_t & t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<KvqRotateWriteDeviceOperation>, a.type, a.width,
                                                      a.n_rows, a.heads, a.fidelity, a.fp32_acc, t.src.tensor_spec(),
                                                      t.rot.tensor_spec(), t.index.tensor_spec(), t.records.tensor_spec());
}

namespace program {

namespace {

void set_args(Program & prog, const KvqRotateWriteProgramFactory::shared_variables_t & v, const tensor_args_t & t) {
    for (uint32_t c = 0; c < v.cores.size(); c++) {
        SetRuntimeArgs(prog, v.reader, v.cores[c],
                       {static_cast<uint32_t>(t.src.buffer()->address()), static_cast<uint32_t>(t.rot.buffer()->address()), c});
        SetRuntimeArgs(prog, v.writer, v.cores[c],
                       {static_cast<uint32_t>(t.index.buffer()->address()), static_cast<uint32_t>(t.records.buffer()->address()),
                        c});
    }
}

}  // namespace

KvqRotateWriteProgramFactory::cached_program_t KvqRotateWriteProgramFactory::create(const operation_attributes_t & a,
                                                                                   const tensor_args_t & t, Tensor & records) {
    Program prog = CreateProgram();
    IDevice * device = t.src.device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t kt = a.width / 32, nt = t.rot.logical_shape()[-1] / 32;
    TT_FATAL(kt <= grid.x * grid.y, "kvq_rotate_write: {} channel tiles over {} cores", kt, grid.x * grid.y);
    // a core a channel tile: the first kt cores of the grid, row by row
    std::vector<CoreRange> ranges;
    for (uint32_t c = 0; c < kt; c += grid.x) {
        ranges.emplace_back(CoreCoord(0, c / grid.x), CoreCoord(std::min<uint32_t>(grid.x, kt - c) - 1, c / grid.x));
    }
    const CoreRangeSet cores(ranges);
    const tt::DataFormat src_format = t.src.dtype() == DataType::FLOAT32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const tt::DataFormat rot_format = t.rot.dtype() == DataType::FLOAT32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const uint32_t src_tile = tt::tile_size(src_format), rot_tile = tt::tile_size(rot_format);
    const uint32_t record = kvq::record_bytes(a.type);
    auto cb = [&](uint8_t index, tt::DataFormat format, uint32_t page, uint32_t pages) {
        CreateCircularBuffer(prog, cores, CircularBufferConfig(page * pages, {{index, format}}).set_page_size(index, page));
    };
    cb(0, src_format, src_tile, nt);    // the head's source tiles
    cb(1, rot_format, rot_tile, nt);    // row d of the rotation's tiles
    cb(16, src_format, src_tile, 1);    // the rotated tile
    cb(24, tt::DataFormat::UInt32, (record + 63) / 64 * 64, 1);  // the record being patched
    cb(25, tt::DataFormat::UInt32, 64, 1);                       // the index page's first 64 bytes
    std::vector<uint32_t> reader_ct{nt, a.heads ? 1u : 0u, src_tile, rot_tile};
    TensorAccessorArgs(*t.src.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.rot.buffer()).append_to(reader_ct);
    std::vector<uint32_t> writer_ct{(uint32_t) a.type, t.src.dtype() == DataType::FLOAT32 ? 4u : 2u, nt, kt, a.heads ? 1u : 0u,
                                    a.n_rows, record};
    TensorAccessorArgs(*t.index.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*records.buffer()).append_to(writer_ct);
    shared_variables_t v;
    DataMovementConfig reader;
    reader.processor = DataMovementProcessor::RISCV_1;
    reader.noc = NOC::RISCV_1_default;
    reader.compile_args = reader_ct;
    DataMovementConfig writer;
    writer.processor = DataMovementProcessor::RISCV_0;
    writer.noc = NOC::RISCV_0_default;
    writer.compile_args = writer_ct;
    ComputeConfig compute;
    compute.math_fidelity = a.fidelity;
    compute.fp32_dest_acc_en = a.fp32_acc;
    compute.compile_args = {nt};
    v.reader = CreateMetaliumKernel(prog, "kvq_rotate_write_reader", cores, reader);
    v.writer = CreateMetaliumKernel(prog, "kvq_rotate_write_writer", cores, writer);
    CreateMetaliumKernel(prog, "kvq_rotate_write_compute", cores, compute);
    v.cores = corerange_to_cores(cores, kt, true);
    set_args(prog, v, t);
    return {std::move(prog), std::move(v)};
}

void KvqRotateWriteProgramFactory::override_runtime_arguments(cached_program_t & cached, const operation_attributes_t &,
                                                             const tensor_args_t & t, Tensor &) {
    set_args(cached.program, cached.shared_variables, t);
}

}  // namespace program

}  // namespace kvq_rotate_write_device

Tensor kvq_rotate_write(const Tensor & src, const Tensor & rot, const Tensor & index, const Tensor & records, ggml_type type,
                        uint32_t width, uint32_t n_rows, tt::tt_metal::MathFidelity fidelity, bool fp32_acc) {
    const bool heads = src.logical_shape()[2] != 1 || src.logical_shape()[3] != width;
    kvq_rotate_write_device::operation_attributes_t attrs{type, width, n_rows, heads, fidelity, fp32_acc};
    kvq_rotate_write_device::tensor_args_t args{src, rot, index, records};
    return ttnn::device_operation::detail::launch<kvq_rotate_write_device::KvqRotateWriteDeviceOperation>(attrs, args);
}

Tensor kvq_scores(const Tensor & q, const Tensor & records, const std::optional<Tensor> & positions, ggml_type type,
                  uint32_t kv_heads, uint32_t head_dim, uint32_t capacity, uint32_t n_kv, uint32_t stream,
                  const std::optional<Tensor> & maxima, uint32_t blocks, kvq_heads heads, kvq_mask mask,
                  kvq_problems problems) {
    const uint32_t q_heads = std::min<uint32_t>(32, q.logical_shape()[2] - heads.q_row0);
    kvq_attend_device::operation_attributes_t attrs{0,
                                                    type,
                                                    kv_heads,
                                                    head_dim,
                                                    q_heads,
                                                    capacity,
                                                    n_kv,
                                                    stream,
                                                    blocks,
                                                    heads.heads_total ? heads.heads_total : kv_heads,
                                                    heads.head0,
                                                    heads.q_row0,
                                                    heads.slab,
                                                    mask.slab,
                                                    mask.row,
                                                    problems.count,
                                                    problems.first,
                                                    problems.head_blocks,
                                                    problems.stream_step,
                                                    problems.mask_per_slab};
    kvq_attend_device::tensor_args_t args{q, records, positions, std::nullopt, maxima,
                                          mask.mask ? std::optional<Tensor>(*mask.mask) : std::nullopt};
    return ttnn::device_operation::detail::launch<kvq_attend_device::KvqAttendDeviceOperation>(attrs, args);
}

Tensor kvq_values(const Tensor & weights, const Tensor & records, ggml_type type, uint32_t kv_heads, uint32_t head_dim,
                  uint32_t q_heads, uint32_t capacity, uint32_t n_kv, uint32_t stream, const std::optional<Tensor> & sums,
                  kvq_heads heads, const std::optional<Tensor> & out, kvq_problems problems) {
    kvq_attend_device::operation_attributes_t attrs{1,
                                                    type,
                                                    kv_heads,
                                                    head_dim,
                                                    q_heads,
                                                    capacity,
                                                    n_kv,
                                                    stream,
                                                    1,
                                                    heads.heads_total ? heads.heads_total : kv_heads,
                                                    heads.head0,
                                                    heads.q_row0,
                                                    heads.slab,
                                                    0,
                                                    0,
                                                    problems.count,
                                                    problems.first,
                                                    problems.head_blocks,
                                                    problems.stream_step,
                                                    problems.mask_per_slab};
    kvq_attend_device::tensor_args_t args{weights, records, std::nullopt, out, sums, std::nullopt};
    return ttnn::device_operation::detail::launch<kvq_attend_device::KvqAttendDeviceOperation>(attrs, args);
}

Tensor kvq_softmax(const Tensor & scores, const Tensor & maxima, const Tensor & weights, const Tensor & sums, float scale) {
    kvq_softmax_device::operation_attributes_t attrs{scale};
    kvq_softmax_device::tensor_args_t args{scores, maxima, weights, sums};
    return ttnn::device_operation::detail::launch<kvq_softmax_device::KvqSoftmaxDeviceOperation>(attrs, args);
}

Tensor kvq_attend_stats(tt::tt_metal::distributed::MeshDevice * device, uint32_t problems) {
    return ttnn::create_device_tensor(stats_spec(device, problems), device);
}

bool kvq_attend_heads(uint32_t q_heads, uint32_t kv_heads) {
    return kv_heads >= 1 && q_heads % kv_heads == 0 &&
           (q_heads <= 32 || (32 % (q_heads / kv_heads) == 0 && kv_heads % (32 / (q_heads / kv_heads)) == 0));
}

Tensor kvq_attend(const Tensor & q, const Tensor & k_records, ggml_type k_type, const Tensor & v_records, ggml_type v_type,
                  const std::optional<Tensor> & positions, uint32_t kv_heads, uint32_t head_dim, uint32_t capacity,
                  uint32_t n_kv, uint32_t first, float scale, const std::optional<Tensor> & mask, bool stream_per_slab) {
    auto * device = q.device();
    const uint32_t slabs = q.logical_shape()[1], q_heads = q.logical_shape()[2];
    TT_FATAL(kvq_attend_heads(q_heads, kv_heads), "kvq_attend: {} q heads over {} KV heads", q_heads, kv_heads);
    // Blocks of KV heads whose q rows fill a tile.
    const uint32_t block = q_heads <= 32 ? kv_heads : 32 / (q_heads / kv_heads);
    std::optional<Tensor> out;
    if (block < kv_heads || slabs > 1) {
        out = ttnn::create_device_tensor(
            TensorSpec(q.logical_shape(), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
            device);
    }
    // Every slab's blocks in one call per pass, problems in (slab, block) order, as many as the scores' budget holds.
    const uint32_t blocks = kv_heads / block, total = slabs * blocks;
    const uint32_t most = std::min<uint32_t>(32, std::max<uint32_t>(1, SCORE_TILES / (n_kv / 32)));
    Tensor result = q;
    for (uint32_t first_problem = 0; first_problem < total; first_problem += most) {
        const kvq_problems problems{std::min(most, total - first_problem), first_problem, blocks, stream_per_slab ? 1u : 0u,
                                    stream_per_slab ? 1u : 0u};
        const kvq_heads heads{kv_heads, 0, 0, 0};
        const kvq_mask rows = mask ? kvq_mask{&*mask, 0, 0} : kvq_mask{};
        const Tensor maxima = kvq_attend_stats(device, problems.count);
        const Tensor sums = kvq_attend_stats(device, problems.count);
        const Tensor scores = kvq_scores(q, k_records, mask ? std::nullopt : positions, k_type, block, head_dim, capacity,
                                         n_kv, first, maxima, 1, heads, rows, problems);
        const Tensor weights = ttnn::create_device_tensor(
            TensorSpec(ttnn::Shape({1, 1, problems.count * n_kv, 32}),
                       TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
            device);
        kvq_softmax(scores, maxima, weights, sums, scale);
        result = kvq_values(weights, v_records, v_type, block, head_dim, std::min<uint32_t>(32, q_heads), capacity, n_kv,
                            first, sums, heads, out, problems);
    }
    return result;
}

}  // namespace ttggml
