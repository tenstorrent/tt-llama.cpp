// SPDX-License-Identifier: MIT

#include "process-exit-guard.hpp"

#include <cerrno>
#include <cstdlib>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <poll.h>
#include <time.h>
#include <unistd.h>

namespace {

bool make_pipe(int fds[2]) {
    if (pipe(fds) != 0) {
        return false;
    }
    fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    fcntl(fds[1], F_SETFD, FD_CLOEXEC);
    return true;
}

void close_fd(int & fd) {
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
}

bool write_all(int fd, const void * data, size_t size) {
    const char * p = static_cast<const char *>(data);
    while (size > 0) {
        const ssize_t n = write(fd, p, size);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        p += n;
        size -= (size_t) n;
    }
    return true;
}

bool read_all(int fd, void * data, size_t size) {
    char * p = static_cast<char *>(data);
    while (size > 0) {
        const ssize_t n = read(fd, p, size);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        p += n;
        size -= (size_t) n;
    }
    return true;
}

int64_t now_ms() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

// The done pipe is never read, so it stays readable for every waiter once the closer writes to it.
bool wait_readable(int fd, int bound_ms) {
    const int64_t deadline = now_ms() + bound_ms;
    for (;;) {
        const int64_t left = deadline - now_ms();
        if (left <= 0) {
            return false;
        }
        struct pollfd p{fd, POLLIN, 0};
        const int r = poll(&p, 1, (int) left);
        if (r > 0) {
            return true;
        }
        if (r < 0 && errno != EINTR) {
            return false;
        }
    }
}

}  // namespace

ggml_metalium_exit_guard::~ggml_metalium_exit_guard() {
    close_fd(go_[1]);  // the closer's read ends
    if (closer_.joinable()) {
        closer_.join();
    }
    close_fd(go_[0]);
    close_fd(done_[0]);
    close_fd(done_[1]);
}

bool ggml_metalium_exit_guard::arm(close_fn close, int bound_ms, end_fn end) {
    if (state_.load() != state::unarmed || closer_.joinable() || close == nullptr || end == nullptr) {
        return false;
    }
    if (!make_pipe(go_)) {
        return false;
    }
    if (!make_pipe(done_)) {
        close_fd(go_[0]);
        close_fd(go_[1]);
        return false;
    }
    close_ = close;
    end_ = end;
    bound_ms_ = bound_ms;
    try {
        closer_ = std::thread([this] { closer_loop(); });
    } catch (...) {
        close_fd(go_[0]);
        close_fd(go_[1]);
        close_fd(done_[0]);
        close_fd(done_[1]);
        return false;
    }
    closer_handle_ = closer_.native_handle();
    state_.store(state::armed, std::memory_order_release);
    return true;
}

bool ggml_metalium_exit_guard::disarm() {
    state expected = state::armed;
    return state_.compare_exchange_strong(expected, state::closed);
}

void ggml_metalium_exit_guard::closer_loop() {
    ggml_metalium_exit_request request;
    if (!read_all(go_[0], &request, sizeof(request))) {
        return;
    }
    try {
        close_(request);
    } catch (...) {
        close_threw_ = true;
    }
    state_.store(state::closed, std::memory_order_release);
    const char done = 1;
    write_all(done_[1], &done, 1);
}

ggml_metalium_exit_guard::outcome ggml_metalium_exit_guard::run(const ggml_metalium_exit_request & request) {
    state s = state_.load(std::memory_order_acquire);
    if (s == state::unarmed) {
        return outcome::not_armed;
    }
    if (pthread_equal(pthread_self(), closer_handle_)) {
        end_(pending_status_.load());
        return outcome::timed_out;
    }
    if (s == state::closed) {
        return outcome::already_closed;
    }
    if (s == state::armed) {
        if (state_.compare_exchange_strong(s, state::closing)) {
            pending_status_ = request.status;
            if (!write_all(go_[1], &request, sizeof(request))) {
                state_.store(state::closed);
                return outcome::already_closed;
            }
        } else if (s == state::closed) {
            return outcome::already_closed;
        }
    }
    if (!wait_readable(done_[0], bound_ms_)) {
        static const char said[] = "Metalium: the mesh close at the process end did not finish in time; ending now\n";
        const ssize_t written = write(STDERR_FILENO, said, sizeof(said) - 1);
        (void) written;
        end_(request.status);
        return outcome::timed_out;
    }
    return outcome::closed;
}

ggml_metalium_exit_guard & ggml_metalium_process_exit_guard() {
    static ggml_metalium_exit_guard * guard = new ggml_metalium_exit_guard;
    return *guard;
}

#else

ggml_metalium_exit_guard::~ggml_metalium_exit_guard() = default;
bool ggml_metalium_exit_guard::arm(close_fn close, int bound_ms, end_fn end) {
    (void) close;
    (void) bound_ms;
    (void) end;
    return false;
}
bool ggml_metalium_exit_guard::disarm() { return false; }
void ggml_metalium_exit_guard::closer_loop() {}
ggml_metalium_exit_guard::outcome ggml_metalium_exit_guard::run(const ggml_metalium_exit_request & request) {
    (void) request;
    return outcome::not_armed;
}
ggml_metalium_exit_guard & ggml_metalium_process_exit_guard() {
    static ggml_metalium_exit_guard * guard = new ggml_metalium_exit_guard;
    return *guard;
}

#endif
