// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>

// The core plan of the hc_stream_norm_split program (hc_stream_norm_split.cpp): hc streams of `cols` tile columns over
// `cores` cores. Each stream gets `group` cores (at most 32: the root's partial sums land in the rows of one tile; at most
// cores / hc; at most cols), core k of a group the stream's tile columns [col0(k), col0(k) + width(k)), the columns
// spread as evenly as they go. A group of 0 means the plan does not fit.
struct ggml_metalium_hc_stream_norm_split_plan {
    uint32_t group = 0;
    uint32_t per = 0;     // cols / group
    uint32_t extra = 0;   // cols % group: the first `extra` cores take one more column
    uint32_t max_width = 0;

    uint32_t col0(uint32_t k) const { return k * per + std::min(k, extra); }
    uint32_t width(uint32_t k) const { return per + (k < extra ? 1 : 0); }
};

inline ggml_metalium_hc_stream_norm_split_plan ggml_metalium_hc_stream_norm_split_plan_of(uint32_t hc, uint32_t cols,
                                                                                        uint32_t cores) {
    ggml_metalium_hc_stream_norm_split_plan p;
    if (hc == 0 || cols == 0) {
        return p;
    }
    p.group = std::min({32u, cores / hc, cols});
    if (p.group < 2) {
        p.group = 0;
        return p;
    }
    p.per = cols / p.group;
    p.extra = cols % p.group;
    p.max_width = p.per + (p.extra > 0 ? 1 : 0);
    return p;
}
