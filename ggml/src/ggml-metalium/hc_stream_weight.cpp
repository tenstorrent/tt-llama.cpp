// SPDX-License-Identifier: MIT

// The per-stream weight [n_embd, hc] of held hyper-connection stream rows as whole tiles (hc_stream_weight_tiles path): the
// weight's rows repeated over a tile, [1, hc, 32, n_embd], built once on an eager call and placed in L1 for each multiply.
// The multiply then broadcasts it over the token tiles alone: no row broadcast (whose reader fetches the weight's tile from
// DRAM for every output tile) and no reshape of the weight on every call.

#include "ggml-metalium-internal.hpp"
#include "compute-policy.hpp"

#include <ttnn/operations/core/to_memory_config/to_memory_config_op.hpp>
#include <ttnn/operations/data_movement/repeat/repeat.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>

#include <fmt/format.h>

#include <cstdlib>
#include <map>

namespace {

using tt::tt_metal::DataType;

ggml_metalium_arch_switch tiles_switch() {
    static const ggml_metalium_arch_switch setting =
        ggml_metalium_env_switch("GGML_METALIUM_HC_STREAM_WEIGHT_TILES");
    return setting;
}

// The tiles of a weight leaf, with the upload they were built from (a new upload builds them again). Never freed: the
// device outlives static destructors.
struct WeightTiles {
    std::weak_ptr<ttnn::Tensor> from;
    std::shared_ptr<ttnn::Tensor> tiles;
};

std::map<const ggml_tensor *, WeightTiles> & held() {
    static auto * tiles = new std::map<const ggml_tensor *, WeightTiles>();
    return *tiles;
}

} // namespace

std::optional<ttnn::Tensor> ggml_metalium_hc_stream_weight_product(ggml_backend_metalium_context * ctx, const ggml_tensor * weight,
                                                                   const ttnn::Tensor & streams, uint32_t hc, uint32_t n_embd) {
    const char * refusal = ggml_metalium_hc_stream_weight_tiles_refusal(tiles_switch(), ctx->dev_ctx->admission);
    if (refusal != nullptr) {
        return std::nullopt;
    }
    const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(weight->extra);
    const auto s = streams.padded_shape().to_array_4D();
    if (weight->op != GGML_OP_NONE || weight->view_src != nullptr || meta == nullptr || meta->tensor == nullptr ||
        meta->tensor->storage_type() != ttnn::StorageType::DEVICE || meta->tensor->layout() != tt::tt_metal::Layout::TILE ||
        (streams.dtype() != DataType::BFLOAT16 && streams.dtype() != DataType::FLOAT32) ||
        meta->tensor->dtype() != streams.dtype() || s[1] != hc ||
        s[2] != tt::constants::TILE_HEIGHT || s[3] != n_embd) {
        return std::nullopt;
    }
    WeightTiles & entry = held()[weight];
    if (entry.tiles == nullptr || entry.from.lock() != meta->tensor) {
        if (ggml_metalium_trace_capturing()) {
            return std::nullopt;
        }
        metalium_log_once(fmt::format("hc stream weight tiles: a [{} x {}] per-stream weight held as [1, {}, 32, {}] tiles",
                                      n_embd, hc, hc, n_embd));
        const ttnn::Tensor rows = ttnn::reshape(*meta->tensor, ttnn::Shape({1, hc, 1, n_embd}));
        entry.tiles = std::make_shared<ttnn::Tensor>(ttnn::repeat(rows, ttnn::Shape({1, 1, tt::constants::TILE_HEIGHT, 1})));
        entry.from = meta->tensor;
    }
    const ttnn::Tensor in_l1 = ttnn::to_memory_config(*entry.tiles, ttnn::L1_MEMORY_CONFIG);
    // [T / 32, hc, 32, n] x [1, hc, 32, n]: the weight broadcast over the token tiles only
    return ttnn::multiply(streams, in_l1, streams.dtype() == DataType::FLOAT32 ? std::optional<const DataType>(DataType::FLOAT32)
                                                                                : std::optional<const DataType>{},
                          ttnn::DRAM_MEMORY_CONFIG);
}
