// SPDX-License-Identifier: MIT

#pragma once

// The backend's environment configuration. Every GGML_METALIUM_* variable is read through one of the readers below, one
// per kind of value; a caller reads a variable once and keeps the value in a static. Unset or empty gives the caller's
// default; a value outside the kind aborts with the variable's name and the values it takes.
//
//   ggml_metalium_env_flag      on / off: 1, true, yes, on / 0, false, no, off (any case)
//   ggml_metalium_env_switch    on / off over an admission path: unset takes the device's verdict (arch_default);
//                               with `calibrate`, the value calibrate is also on
//   ggml_metalium_env_int       a decimal integer in [min, max]
//   ggml_metalium_env_enum      one of a list of words
//   ggml_metalium_env_value     a value with its own grammar (a fidelity, a mesh shape, a list), parsed by `parse`;
//   ggml_metalium_env_optional  the same, nullopt when unset
//   ggml_metalium_env_string    the raw value (a path, a list of names); nullptr when unset
//
// GGML_METALIUM_PRECISE=1 is the precise mode: each variable of ggml_metalium_precise_values that is unset reads as its
// precise value, so every op computes at the most accurate setting the backend has (BFLOAT8_B quantized stores, FP32
// softmax and prefill attention accumulation, HiFi4 block-float matmuls, GGML_PREC_F32 honoured). A variable that is set
// keeps its own value.
//
// The public variables are listed in docs/backend/Metalium.md; the others are developer switches.

#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

enum class ggml_metalium_arch_switch : uint8_t {
    arch_default,
    off,
    on,
};

constexpr const char * ggml_metalium_flag_values = "1, true, yes, on, 0, false, no or off (any case)";

inline std::optional<bool> ggml_metalium_parse_flag(std::string_view value)
{
    const auto is = [value](std::string_view word) {
        return value.size() == word.size() && std::equal(value.begin(), value.end(), word.begin(), [](char a, char b) {
            return std::tolower(static_cast<unsigned char>(a)) == b;
        });
    };
    if (is("1") || is("true") || is("yes") || is("on")) {
        return true;
    }
    if (is("0") || is("false") || is("no") || is("off")) {
        return false;
    }
    return std::nullopt;
}

struct ggml_metalium_precise_value {
    std::string_view name;
    const char * value;
};

constexpr ggml_metalium_precise_value ggml_metalium_precise_values[] = {
    {"GGML_METALIUM_QUANT_STORAGE_DTYPE", "BFLOAT8_B"},
    {"GGML_METALIUM_SOFT_MAX_FP32", "1"},
    {"GGML_METALIUM_PREFILL_SDPA_STREAMING", "0"},
    {"GGML_METALIUM_PREC_F32", "1"},
    {"GGML_METALIUM_BF8_MATMUL_FIDELITY", "HiFi4"},
    {"GGML_METALIUM_BF4_MATMUL_FIDELITY", "HiFi4"},
};

inline bool ggml_metalium_precise_mode()
{
    static const bool on = [] {
        const char * value = std::getenv("GGML_METALIUM_PRECISE");
        if (value == nullptr || value[0] == '\0') {
            return false;
        }
        const std::optional<bool> parsed = ggml_metalium_parse_flag(value);
        if (!parsed.has_value()) {
            GGML_ABORT("GGML_METALIUM_PRECISE must be %s, found '%s'", ggml_metalium_flag_values, value);
        }
        return *parsed;
    }();
    return on;
}

inline const char * ggml_metalium_env_string(const char * name)
{
    const char * value = std::getenv(name);
    if (value != nullptr || !ggml_metalium_precise_mode()) {
        return value;
    }
    for (const ggml_metalium_precise_value & precise : ggml_metalium_precise_values) {
        if (precise.name == name) {
            return precise.value;
        }
    }
    return nullptr;
}

// The value of `name` for the typed readers below: nullptr when unset or empty.
inline const char * ggml_metalium_env_set_value(const char * name)
{
    const char * value = ggml_metalium_env_string(name);
    return value != nullptr && value[0] != '\0' ? value : nullptr;
}

// nullptr is arch_default; `calibrate` also takes "calibrate" as on.
inline std::optional<ggml_metalium_arch_switch> ggml_metalium_parse_switch(const char * value, bool calibrate = false)
{
    if (value == nullptr) {
        return ggml_metalium_arch_switch::arch_default;
    }
    if (calibrate && std::string_view(value) == "calibrate") {
        return ggml_metalium_arch_switch::on;
    }
    const std::optional<bool> on = ggml_metalium_parse_flag(value);
    if (!on.has_value()) {
        return std::nullopt;
    }
    return *on ? ggml_metalium_arch_switch::on : ggml_metalium_arch_switch::off;
}

inline std::optional<int64_t> ggml_metalium_parse_int(std::string_view value, int64_t min, int64_t max)
{
    int64_t parsed = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (value.empty() || error != std::errc() || end != value.data() + value.size() || parsed < min || parsed > max) {
        return std::nullopt;
    }
    return parsed;
}

inline bool ggml_metalium_env_flag(const char * name, bool fallback = false)
{
    const char * value = ggml_metalium_env_set_value(name);
    if (value == nullptr) {
        return fallback;
    }
    const std::optional<bool> on = ggml_metalium_parse_flag(value);
    if (!on.has_value()) {
        GGML_ABORT("%s must be %s, found '%s'", name, ggml_metalium_flag_values, value);
    }
    return *on;
}

inline ggml_metalium_arch_switch ggml_metalium_env_switch(const char * name, bool calibrate = false)
{
    const char * value = ggml_metalium_env_set_value(name);
    const std::optional<ggml_metalium_arch_switch> setting = ggml_metalium_parse_switch(value, calibrate);
    if (!setting.has_value()) {
        GGML_ABORT("%s must be %s%s, found '%s'", name, ggml_metalium_flag_values, calibrate ? " or calibrate" : "", value);
    }
    return *setting;
}

inline int64_t ggml_metalium_env_int(const char * name, int64_t fallback, int64_t min, int64_t max)
{
    const char * value = ggml_metalium_env_set_value(name);
    if (value == nullptr) {
        return fallback;
    }
    const std::optional<int64_t> parsed = ggml_metalium_parse_int(value, min, max);
    if (!parsed.has_value()) {
        GGML_ABORT("%s must be an integer from %lld to %lld, found '%s'", name, (long long) min, (long long) max, value);
    }
    return *parsed;
}

// `values` maps each accepted word (case sensitive) to its value.
template <typename T>
T ggml_metalium_env_enum(const char * name, T fallback, std::initializer_list<std::pair<std::string_view, T>> values)
{
    const char * value = ggml_metalium_env_set_value(name);
    if (value == nullptr) {
        return fallback;
    }
    std::string accepted;
    size_t at = 0;
    for (const auto & [word, setting] : values) {
        if (word == value) {
            return setting;
        }
        accepted += at == 0 ? "" : at + 1 == values.size() ? " or " : ", ";
        accepted += word;
        at++;
    }
    GGML_ABORT("%s must be %s, found '%s'", name, accepted.c_str(), value);
}

// `parse` takes the set value and returns std::optional<T>, nullopt for a value it does not take; `accepted` names the
// values it takes for the abort.
template <typename T, typename Parse>
T ggml_metalium_env_value(const char * name, T fallback, Parse parse, const char * accepted)
{
    const char * value = ggml_metalium_env_set_value(name);
    if (value == nullptr) {
        return fallback;
    }
    const std::optional<T> parsed = parse(value);
    if (!parsed.has_value()) {
        GGML_ABORT("%s must be %s, found '%s'", name, accepted, value);
    }
    return *parsed;
}

template <typename Parse>
auto ggml_metalium_env_optional(const char * name, Parse parse, const char * accepted) -> decltype(parse(name))
{
    const char * value = ggml_metalium_env_set_value(name);
    if (value == nullptr) {
        return std::nullopt;
    }
    const auto parsed = parse(value);
    if (!parsed.has_value()) {
        GGML_ABORT("%s must be %s, found '%s'", name, accepted, value);
    }
    return parsed;
}
