// SPDX-License-Identifier: MIT

#pragma once

// Backend messages go through ggml's logger: GGML_LOG_* for printf-style text, metalium_log for fmt-style text.

#include "../ggml-impl.h"

#include <fmt/format.h>

#include <cstdio>
#include <utility>

template <typename... Args>
void metalium_log(ggml_log_level level, fmt::format_string<Args...> format, Args &&... args) {
    ggml_log_internal(level, "%s\n", fmt::format(format, std::forward<Args>(args)...).c_str());
}

// A diagnostic line under an opt-in switch (GGML_METALIUM_PRINT_REJECTED_OPS): straight to stderr, printf-style, since a
// host's log callback may drop INFO (llama-bench keeps only errors) and the admission runner reads these lines from any tool.
#define METALIUM_DIAG(...) std::fprintf(stderr, __VA_ARGS__)
