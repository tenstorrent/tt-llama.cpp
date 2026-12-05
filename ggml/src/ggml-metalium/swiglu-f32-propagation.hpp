// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"

#include <array>

// ADD_ID is the per-expert bias add: its rows and bias table are F32 operands, its ids are not.
inline bool ggml_metalium_swiglu_f32_affine_op(ggml_op op) {
    return op == GGML_OP_ADD || op == GGML_OP_MUL || op == GGML_OP_ADD_ID;
}

// The tensor whose lowering stores an operand's value: the operand itself, or the tensor behind its
// storage-preserving VIEW / RESHAPE / TRANSPOSE / PERMUTE chain and ggml_view_tensor aliases (op NONE with a
// view_src), the steps ggml_metalium_swiglu_f32_producer_sources takes through the same tensors.
inline const ggml_tensor * ggml_metalium_swiglu_f32_operand_storage(const ggml_tensor * tensor) {
    const ggml_tensor * current = tensor;
    for (int depth = 0; current != nullptr && depth < 64; ++depth) {
        const bool view_op = current->op == GGML_OP_VIEW || current->op == GGML_OP_RESHAPE ||
            current->op == GGML_OP_TRANSPOSE || current->op == GGML_OP_PERMUTE;
        if (!view_op && !(current->op == GGML_OP_NONE && current->view_src != nullptr)) {
            return current;
        }
        const ggml_tensor * next = current->src[0] != nullptr
            ? current->src[0]
            : current->view_src;
        if (next == nullptr || next == current) {
            return current;
        }
        current = next;
    }
    return current;
}

inline bool ggml_metalium_swiglu_f32_storage_leaf(const ggml_tensor * tensor) {
    const ggml_tensor * storage = ggml_metalium_swiglu_f32_operand_storage(tensor);
    return storage != nullptr && storage->op == GGML_OP_NONE;
}

// Return the storage/value sources whose F32 residency is part of a marked
// SWIGLU producer.  The caller owns traversal and cycle detection.
inline std::array<ggml_tensor *, 2> ggml_metalium_swiglu_f32_producer_sources(
        ggml_tensor * tensor) {
    if (tensor == nullptr) {
        return {nullptr, nullptr};
    }
    // In-place ADD/MUL tensors also have view_src set.  Follow their semantic
    // inputs first so the second affine operand is not lost at the storage
    // alias boundary.
    if (ggml_metalium_swiglu_f32_affine_op(tensor->op)) {
        return {tensor->src[0], tensor->src[1]};
    }
    if ((tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE ||
         tensor->op == GGML_OP_TRANSPOSE || tensor->op == GGML_OP_PERMUTE) &&
        (tensor->src[0] != nullptr || tensor->view_src != nullptr)) {
        return {tensor->src[0] != nullptr ? tensor->src[0] : tensor->view_src, nullptr};
    }
    if (tensor->op == GGML_OP_NONE && tensor->view_src != nullptr) {
        return {tensor->view_src, nullptr};
    }
    return {nullptr, nullptr};
}
