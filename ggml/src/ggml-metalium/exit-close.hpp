// SPDX-License-Identifier: MIT

#pragma once

// What the process-exit handler does with the open devices. exit() destroys the exiting thread's thread_local objects
// before the atexit handlers run, and tt-metal keeps its graph processors thread_local on the thread that opened the
// device, so a later buffer deallocation reads a destroyed processor list. A backend freed before the exit is fine; a live
// one (an exit() before teardown, as in llama-server's second interrupt) leaves its device to tt-metal's exit.

enum class ggml_metalium_exit_close {
    close,                ///< give the traces back and close the devices
    skip_teardown_holds,  ///< a teardown on another thread holds the lifetime lock
    skip_device_call,     ///< a device call is under way
    skip_thread_state,    ///< the opening thread's thread_local state is gone while backends still hold device memory
    end_now,              ///< as skip_thread_state, from inside a SIGINT/SIGTERM handler: the process ends at once
};

// in_termination_handler: exit() runs inside an application's SIGINT/SIGTERM handler. The handler may have interrupted a C
// library call holding its locks, which the later exit handlers (tt-metal joins its executor threads) would wait on
// forever; the device is idle, so the process ends at once.
inline ggml_metalium_exit_close ggml_metalium_exit_close_decision(bool lock_taken, bool device_call,
                                                                  bool opening_thread_state_gone, bool backends_live,
                                                                  bool in_termination_handler = false) {
    if (!lock_taken) {
        return ggml_metalium_exit_close::skip_teardown_holds;
    }
    if (device_call) {
        return ggml_metalium_exit_close::skip_device_call;
    }
    if (opening_thread_state_gone && backends_live) {
        return in_termination_handler ? ggml_metalium_exit_close::end_now : ggml_metalium_exit_close::skip_thread_state;
    }
    return ggml_metalium_exit_close::close;
}
