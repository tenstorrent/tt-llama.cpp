// SPDX-License-Identifier: MIT

#pragma once

// Can this process run the Metalium backend? Decided before tt-metal is touched, so that a host that loads every
// backend skips this one instead of aborting in tt-metal. No tt-metal here: unit tested without a device.

#include <string>
#include <vector>

// The tt-metal runtime root: the directory that holds tt_metal/ (the kernel sources compiled at run time). Search order:
//   1. TT_METAL_RUNTIME_ROOT (`env_root`, null when unset): when set it is the answer or the refusal, and needs only tt_metal/.
//   2. Next to the backend library (`module_path`): <dir>/tt-metalium, then <dir>/../libexec/tt-metalium.
//   3. The runtime root of the tt-metal install the build linked (`install_root`).
// A searched root (2 or 3) counts only if it holds tt_metal/ and every file of ggml_metalium_runtime_root_kernels(); the
// refusal names what each searched root lacks.
struct ggml_metalium_runtime_root {
    std::string path;
    std::string source;
    std::string refusal;  // empty when found
};

ggml_metalium_runtime_root ggml_metalium_probe_runtime_root(
        const char * env_root, const std::string & module_path, const std::string & install_root);

// Kernel sources (relative to a runtime root) of ops the backend runs that older tt-metal installs do not ship (their
// install rules took only the headers of these kernels). A root without them would pass the search and then abort in the
// first graph that uses the op ("Kernel file ... doesn't exist in any of the searched paths"). One file per op family.
const std::vector<std::string> & ggml_metalium_runtime_root_kernels();

// Why no visible device can run the backend; empty when one can. The visible set is the one UMD opens: the numbered
// entries of `dev_dir` in PCI address order, filtered by TT_VISIBLE_DEVICES (`visible`, null when unset). Each visible
// device must be a Wormhole B0 or a Blackhole; a device without a readable sysfs entry passes.
std::string ggml_metalium_probe_devices(const std::string & dev_dir, const std::string & sys_dir, const char * visible);
