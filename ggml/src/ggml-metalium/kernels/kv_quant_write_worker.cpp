// SPDX-License-Identifier: MIT

#include <cstdint>
#include "kvq/kvq_jobs.h"
// Worker 1 of the K/V writer's jobs (kvq/kvq_jobs.h, loaded by kv_quant_write_io). Compile args: 0 type, 1 esize.

void kernel_main() {
    constexpr uint32_t type = get_compile_time_arg_val(0);
    constexpr uint32_t esize = get_compile_time_arg_val(1);
    const kvq::Jobs<type, esize> jobs{get_write_ptr(0)};
    jobs.serve(1);
}
