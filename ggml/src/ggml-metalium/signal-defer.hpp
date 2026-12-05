// SPDX-License-Identifier: MIT

#pragma once

// Holds back the application's SIGINT and SIGTERM handlers while the backend frees host memory in its teardown. A handler
// that calls exit() (llama-server's second interrupt) inside free() on the interrupted thread makes exit() run
// thread_local destructors that call free() again and wait forever on the allocator lock. Inside the guard a signal only
// marks itself pending; when the guard ends the application's handlers are restored and each pending signal is raised
// again on the guard's thread, outside any allocator call. Default or ignored dispositions are left alone. A second
// arrival of a pending signal runs the application's handler at once, so a teardown that never ends can be interrupted.

#if defined(__unix__) || defined(__APPLE__)

#include <array>
#include <atomic>
#include <csignal>
#include <mutex>
#include <pthread.h>

namespace ggml_metalium_signal_defer_detail {

inline constexpr std::array<int, 2> deferred_signals = {SIGINT, SIGTERM};

struct state {
    std::mutex mutex;
    int depth = 0;
    std::array<struct sigaction, deferred_signals.size()> saved{};
    std::array<std::atomic<bool>, deferred_signals.size()> installed{};
    std::array<std::atomic<int>, deferred_signals.size()> pending{};
};

inline state & get_state() {
    static state * s = new state;   // used from a signal handler and at exit: never destroyed
    return *s;
}

inline int index_of(int sig) {
    for (size_t i = 0; i < deferred_signals.size(); ++i) {
        if (deferred_signals[i] == sig) {
            return (int) i;
        }
    }
    return -1;
}

inline void call_saved(const struct sigaction & sa, int sig, siginfo_t * info, void * ucontext) {
    if (sa.sa_flags & SA_SIGINFO) {
        if (sa.sa_sigaction != nullptr) {
            sa.sa_sigaction(sig, info, ucontext);
        }
    } else if (sa.sa_handler != SIG_DFL && sa.sa_handler != SIG_IGN && sa.sa_handler != nullptr) {
        sa.sa_handler(sig);
    }
}

inline void on_signal(int sig, siginfo_t * info, void * ucontext) {
    state & s = get_state();
    const int i = index_of(sig);
    if (i < 0) {
        return;
    }
    if (s.pending[i].fetch_add(1) == 0) {
        return;
    }
    if (!s.installed[i].exchange(false)) {
        return;
    }
    sigaction(sig, &s.saved[i], nullptr);
    call_saved(s.saved[i], sig, info, ucontext);
}

inline bool is_application_handler(const struct sigaction & sa) {
    if (sa.sa_flags & SA_SIGINFO) {
        return sa.sa_sigaction != nullptr;
    }
    return sa.sa_handler != SIG_DFL && sa.sa_handler != SIG_IGN && sa.sa_handler != nullptr;
}

}  // namespace ggml_metalium_signal_defer_detail

// The SIGINT or SIGTERM whose application handler this thread is running (the signal is blocked while its handler runs),
// 0 when none.
inline int ggml_metalium_termination_signal_in_handler() {
    namespace d = ggml_metalium_signal_defer_detail;
    sigset_t blocked;
    if (pthread_sigmask(SIG_BLOCK, nullptr, &blocked) != 0) {
        return 0;
    }
    for (int sig : d::deferred_signals) {
        struct sigaction current{};
        if (sigismember(&blocked, sig) == 1 && sigaction(sig, nullptr, &current) == 0 && d::is_application_handler(current)) {
            return sig;
        }
    }
    return 0;
}

class ggml_metalium_signal_defer {
  public:
    ggml_metalium_signal_defer() {
        namespace d = ggml_metalium_signal_defer_detail;
        d::state & s = d::get_state();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.depth++ > 0) {
            return;
        }
        for (size_t i = 0; i < d::deferred_signals.size(); ++i) {
            s.pending[i] = 0;
            s.installed[i] = false;
            struct sigaction current{};
            if (sigaction(d::deferred_signals[i], nullptr, &current) != 0 || !d::is_application_handler(current)) {
                continue;
            }
            s.saved[i] = current;
            struct sigaction hold{};
            hold.sa_sigaction = d::on_signal;
            hold.sa_flags = SA_SIGINFO | SA_RESTART;
            sigemptyset(&hold.sa_mask);
            for (int other : d::deferred_signals) {
                sigaddset(&hold.sa_mask, other);
            }
            s.installed[i] = true;
            if (sigaction(d::deferred_signals[i], &hold, nullptr) != 0) {
                s.installed[i] = false;
            }
        }
    }

    ~ggml_metalium_signal_defer() {
        namespace d = ggml_metalium_signal_defer_detail;
        d::state & s = d::get_state();
        std::array<bool, d::deferred_signals.size()> raise_again{};
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            if (--s.depth > 0) {
                return;
            }
            for (size_t i = 0; i < d::deferred_signals.size(); ++i) {
                if (!s.installed[i].exchange(false)) {
                    continue;
                }
                sigaction(d::deferred_signals[i], &s.saved[i], nullptr);
                raise_again[i] = s.pending[i].exchange(0) > 0;
            }
        }
        for (size_t i = 0; i < d::deferred_signals.size(); ++i) {
            if (raise_again[i]) {
                raise(d::deferred_signals[i]);
            }
        }
    }

    ggml_metalium_signal_defer(const ggml_metalium_signal_defer &) = delete;
    ggml_metalium_signal_defer & operator=(const ggml_metalium_signal_defer &) = delete;
};

#else

class ggml_metalium_signal_defer {};

inline int ggml_metalium_termination_signal_in_handler() {
    return 0;
}

#endif
