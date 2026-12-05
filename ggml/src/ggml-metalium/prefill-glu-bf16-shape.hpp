// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"

#include <cstdint>

// The prefill_glu_bf16 shape rule: a prefill GLU keeps its projections and product in BFLOAT16 only where its intermediate
// is at least 2x its input width (over the model's own weight shape, whatever a mesh splits it into). There the [M, N]
// gate, up and product dominate the layer's activation traffic; a narrower GLU (a shared expert) gains little and keeps
// the FLOAT32 intermediates of the swiglu_f32 contract.
constexpr int64_t ggml_metalium_prefill_glu_bf16_min_widening = 2;

// Why a prefill GLU of input width `k` and intermediate width `n` keeps FLOAT32 intermediates under the shape rule, nullptr
// where it may take BFLOAT16.
inline const char * ggml_metalium_prefill_glu_bf16_shape_refusal(int64_t k, int64_t n)
{
    if (k <= 0 || n < ggml_metalium_prefill_glu_bf16_min_widening * k) {
        return "its intermediate is under twice its input width, a small share of the layer's traffic";
    }
    return nullptr;
}

// The rule over a GLU node of the prefill GLU form (ggml_metalium_prefill_glu_form): k is the projections' input width,
// n the GLU's width.
inline const char * ggml_metalium_prefill_glu_bf16_shape_refusal(const ggml_tensor * glu)
{
    const ggml_tensor * x = glu->src[0]->src[1];
    return ggml_metalium_prefill_glu_bf16_shape_refusal(x != nullptr ? x->ne[0] : 0, glu->ne[0]);
}
