// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

// GGML backend for using Tenstorrent's tt-Metalium and TTNN libraries


#ifdef  __cplusplus
extern "C" {
#endif

// backend API

GGML_BACKEND_API bool ggml_backend_is_metalium(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_metalium_buffer_type(int device_id);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_metalium_reg();

enum ggml_backend_metalium_arch {
    GGML_BACKEND_METALIUM_ARCH_WORMHOLE_B0,
    GGML_BACKEND_METALIUM_ARCH_BLACKHOLE,
};

// Per-architecture type table applied by the production supports_op path to every tensor: true when the type is admitted
// in any role. Does not open a device. Blackhole also admits F16 and BF16 as a MUL_MAT weight leaf and a GET_ROWS table
// leaf (a role-bound admission this predicate cannot express), so it reports both as refused there.
GGML_BACKEND_API bool ggml_backend_metalium_supports_type(
        enum ggml_type type,
        enum ggml_backend_metalium_arch arch);

// The architecture of an opened Metalium device, for tools and tests that read the per-architecture admission table. False
// for a device of another backend or an architecture the table does not name.
GGML_BACKEND_API bool ggml_backend_metalium_device_arch(
        ggml_backend_dev_t dev,
        enum ggml_backend_metalium_arch * arch);

// TTNN trace (capture/replay) control. Default ON; seeded from GGML_METALIUM_TRACE (0 turns it off). The setting at device
// open selects the trace allocation mode: on = dynamic (trace_region_size 0), off = a fixed reserved region. Switching it
// later only decides whether a graph_compute call captures or replays.
GGML_BACKEND_API void ggml_backend_metalium_set_tracing(bool enable);
GGML_BACKEND_API bool ggml_backend_metalium_tracing_enabled(void);

#ifdef  __cplusplus
}
#endif
