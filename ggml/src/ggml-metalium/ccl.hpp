// SPDX-License-Identifier: MIT

#pragma once

// Collectives over one mesh axis: ttnn's all_gather, reduce_scatter and all_reduce behind the placement rules of
// compute-policy.hpp ("Mesh axes and collectives"), and the wiring of each axis of an opened mesh.

#include "compute-policy.hpp"

#include <ttnn/distributed/types.hpp>
#include <ttnn/tensor/tensor.hpp>

#include <array>
#include <cstdint>

// One axis of an opened mesh. `wraps`: a link closes the axis into a ring (never on an axis of two chips). `links`:
// the routing planes the weakest hop along any line of the axis can open; 0 on a one-chip axis.
struct metalium_mesh_axis {
    uint32_t chips = 1;
    bool wraps = false;
    uint32_t links = 0;
};

// The axes of `mesh`, opened with a fabric when it has more than one chip.
std::array<metalium_mesh_axis, 2> metalium_mesh_axes(const ttnn::MeshDevice & mesh);

// `call` on `input`, whose placement is `state`, over the input's mesh; aborts on ggml_metalium_ccl_refusal. A
// FLOAT32 reduce_scatter or all_reduce sums with FLOAT32 adds (an all_gather, then the SFPU) unless the call asks for
// ttnn's FPU sum (ggml_metalium_partial_sum::fp32_fpu), the other dtypes with ttnn's own op. A collective's first call builds its programs and GlobalSemaphores and synchronizes the mesh, which a
// trace capture cannot record, so a call while `capturing` must repeat one that ran eagerly since the mesh's program
// cache was last cleared (aborts otherwise).
ttnn::Tensor metalium_ccl(
    const ttnn::Tensor & input,
    const ggml_metalium_ccl_call & call,
    const ggml_metalium_split_state & state,
    bool capturing);

// After `mesh`'s program cache was cleared: every collective's next call builds again.
void metalium_ccl_forget(const ttnn::MeshDevice * mesh);
