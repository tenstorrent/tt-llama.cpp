// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"

template <typename IsMarked>
inline bool ggml_metalium_swiglu_f32_view_lineage(
        const ggml_tensor * tensor,
        IsMarked is_marked) {
    // A downstream VIEW/RESHAPE can sit between the materialized SWIGLU result and ffn_down. Follow only
    // storage-preserving view lineage so the BF16 consumer boundary is kept without reaching unrelated descendants.
    const ggml_tensor * current = tensor;
    for (int depth = 0; current != nullptr && depth < 64; ++depth) {
        if (current->type != GGML_TYPE_F32) {
            return false;
        }
        if (is_marked(current)) {
            return true;
        }
        const ggml_tensor * next = current->view_src;
        if (next == nullptr &&
            (current->op == GGML_OP_VIEW || current->op == GGML_OP_RESHAPE ||
             current->op == GGML_OP_TRANSPOSE || current->op == GGML_OP_PERMUTE)) {
            next = current->src[0];
        }
        if (next == nullptr || next == current) {
            return false;
        }
        current = next;
    }
    return false;
}
