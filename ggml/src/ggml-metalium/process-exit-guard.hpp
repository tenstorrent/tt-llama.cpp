// SPDX-License-Identifier: MIT

#pragma once

// Closes a multi-chip mesh at an exit that the exit handler cannot close on the exiting thread (exit-close.hpp: an exit()
// or a return from main before the backend's teardown, a teardown or a device call on another thread). Left open, the
// mesh goes to tt-metal's exit handler, which resets the chips' cores without stopping the fabric routers first; a
// router whose partner core was reset under it never returns its ethernet core, and the next open of those chips times
// out waiting for it.
//
// The close runs on a closer thread started by arm(): its thread_local state is intact when the exiting thread's is
// gone, and it runs ordinary code when the exit comes from a signal handler. The exiting thread only writes to one pipe
// and polls another. A close that does not finish within the bound ends the process with _exit and the exit status.

#include <atomic>
#include <thread>

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif

struct ggml_metalium_exit_request {
    int status = 0;                   ///< the exit status (128 + signal for an exit from a signal handler)
    int own_device_calls = 0;         ///< device calls under way on the exiting thread; they never finish
    bool lifetime_lock_held = false;  ///< the exiting thread holds the device lifetime lock for the close
};

class ggml_metalium_exit_guard {
  public:
    enum class state : int { unarmed, armed, closing, closed };
    enum class outcome { not_armed, closed, already_closed, timed_out };
    using close_fn = void (*)(const ggml_metalium_exit_request & request);
    using end_fn = void (*)(int status);

    ggml_metalium_exit_guard() = default;
    ~ggml_metalium_exit_guard();
    ggml_metalium_exit_guard(const ggml_metalium_exit_guard &) = delete;
    ggml_metalium_exit_guard & operator=(const ggml_metalium_exit_guard &) = delete;

    // Starts the closer thread. False when already armed or when the thread or pipes cannot be made.
    bool arm(close_fn close, int bound_ms, end_fn end);
    // The backend closed the devices itself: later ends do nothing. False when not armed.
    bool disarm();
    // Closes once and waits for it. Safe to call from a signal handler and from several threads at once. Called on
    // the closer thread (an exit inside the close), it ends the process with the status of the exit under way.
    outcome run(const ggml_metalium_exit_request & request);

    state current() const { return state_.load(std::memory_order_acquire); }
    bool close_threw() const { return close_threw_.load(); }

  private:
    void closer_loop();

    std::atomic<state> state_{state::unarmed};
    std::atomic<int> pending_status_{0};
    std::atomic<bool> close_threw_{false};
    close_fn close_ = nullptr;
    end_fn end_ = nullptr;
    int bound_ms_ = 0;
    int go_[2] = {-1, -1};
    int done_[2] = {-1, -1};
    std::thread closer_;
#if defined(__unix__) || defined(__APPLE__)
    pthread_t closer_handle_{};
#endif
};

// The process's guard (never destroyed).
ggml_metalium_exit_guard & ggml_metalium_process_exit_guard();
