// SPDX-License-Identifier: MIT

// Workers 2-4 of the K/V writer's jobs (kvq/kvq_jobs.h, loaded by kv_quant_write_io): the three TRISCs, scalar code
// only. The unpack and pack threads find the job area (c_0) from their CB interfaces, the math thread from the unpack
// thread's mailbox. Defines: KVQ_TYPE, KVQ_ESIZE.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "kvq/kvq_jobs.h"

void kernel_main() {
    std::uint32_t base = 0;
    std::uint32_t w = 0;
    UNPACK(({
        base = get_local_cb_interface(0).fifo_rd_ptr << cb_addr_shift;
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, base);
        w = 2;
    }));
    MATH(({
        base = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        w = 3;
    }));
    PACK(({
        base = get_local_cb_interface(0).fifo_wr_ptr << cb_addr_shift;
        w = 4;
    }));
    const kvq::Jobs<KVQ_TYPE, KVQ_ESIZE> jobs{base};
    jobs.serve(w);
}
