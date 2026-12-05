# SPDX-License-Identifier: MIT
# The built-in path admission table: ggml/src/ggml-metalium/admission/admission.json (the verdicts recorded by the
# maintainers' calibration runs, never edited by hand) projected into a C++ row array the backend
# compiles in (admission.hpp ggml_metalium_admission_row), so the verdicts are part of the binary's identity
# and no file is read at device open. One row per (path, architecture); an architecture without a run is an
# uncalibrated row whose decided_by names the missing run. A path name that is not in the enum fails to
# compile, which is the right failure.
#
# Included from the ggml-metalium CMakeLists (ADMISSION_JSON and ADMISSION_TABLE_OUTPUT set there), or run as a
# script:
#   cmake -DADMISSION_JSON=<admission.json> -DADMISSION_TABLE_OUTPUT=<out.inc> -P admission_table.cmake
cmake_minimum_required(VERSION 3.19)   # string(JSON)

if(NOT ADMISSION_JSON OR NOT ADMISSION_TABLE_OUTPUT)
    message(FATAL_ERROR "admission_table.cmake needs ADMISSION_JSON and ADMISSION_TABLE_OUTPUT")
endif()
if(NOT EXISTS "${ADMISSION_JSON}")
    message(FATAL_ERROR "the admission artifact is missing: ${ADMISSION_JSON}")
endif()

file(READ "${ADMISSION_JSON}" _admission_json)
file(SHA256 "${ADMISSION_JSON}" _admission_sha256)

string(JSON _admission_schema GET "${_admission_json}" schema)
string(JSON _admission_schema_version GET "${_admission_json}" schema_version)
string(JSON _admission_rules GET "${_admission_json}" rules)
if(NOT _admission_schema STREQUAL "ggml-metalium.admission" OR NOT _admission_schema_version EQUAL 1)
    message(FATAL_ERROR "${ADMISSION_JSON}: schema ${_admission_schema} version ${_admission_schema_version} is not ggml-metalium.admission v1")
endif()

# A JSON string as a C++ string literal: the calibration runs write one-line ASCII, the escapes keep a stray quote or
# backslash from breaking the literal.
function(_admission_cxx_literal value out)
    string(REPLACE "\\" "\\\\" value "${value}")
    string(REPLACE "\"" "\\\"" value "${value}")
    string(REPLACE "\n" " " value "${value}")
    set(${out} "\"${value}\"" PARENT_SCOPE)
endfunction()

set(_admission_rows "")
set(_admission_row_count 0)
string(JSON _admission_paths GET "${_admission_json}" paths)
string(JSON _admission_path_count LENGTH "${_admission_paths}")
math(EXPR _admission_last "${_admission_path_count} - 1")
if(_admission_path_count GREATER 0)
    foreach(_index RANGE 0 ${_admission_last})
        string(JSON _path MEMBER "${_admission_paths}" ${_index})
        string(JSON _path_entry GET "${_admission_paths}" "${_path}")
        foreach(_architecture IN ITEMS blackhole wormhole_b0)
            string(JSON _entry GET "${_path_entry}" "${_architecture}")
            string(JSON _verdict GET "${_entry}" verdict)
            string(JSON _decided_by GET "${_entry}" decided_by)
            string(JSON _run_id ERROR_VARIABLE _run_id_error GET "${_entry}" run_id)
            if(_run_id_error OR _run_id STREQUAL "NOTFOUND")
                set(_run_id "")
            endif()
            if(NOT _verdict MATCHES "^(admitted|refused|uncalibrated)$")
                message(FATAL_ERROR "${ADMISSION_JSON}: paths.${_path}.${_architecture}.verdict is '${_verdict}'")
            endif()
            # A verdict is a calibration run's or it does not build: a decided (admitted / refused) entry carries at least one
            # calibrated die class and a run id of the stage's form; an entry without a class is uncalibrated with no run;
            # and the entry's verdict is the worst over its classes (refused < uncalibrated < admitted), each class an
            # object with its rows, so a hand flip at either level fails to configure.
            set(_classes "")
            set(_worst 3)
            string(JSON _class_count ERROR_VARIABLE _class_error LENGTH "${_entry}" die_classes)
            if(_class_error)
                set(_class_count 0)
            endif()
            if(_class_count GREATER 0)
                math(EXPR _class_last "${_class_count} - 1")
                foreach(_class_index RANGE 0 ${_class_last})
                    string(JSON _class GET "${_entry}" die_classes ${_class_index} die_class)
                    string(JSON _class_verdict GET "${_entry}" die_classes ${_class_index} verdict)
                    string(JSON _class_rows_type ERROR_VARIABLE _class_rows_error TYPE "${_entry}" die_classes ${_class_index} rows)
                    if(NOT _class MATCHES "^${_architecture}-[0-9]+x[0-9]+-[0-9]+g$")
                        message(FATAL_ERROR "${ADMISSION_JSON}: paths.${_path}.${_architecture}.die_classes[${_class_index}] is '${_class}', not a die class of ${_architecture}")
                    endif()
                    if(_class_rows_error OR NOT _class_rows_type STREQUAL "OBJECT")
                        message(FATAL_ERROR "${ADMISSION_JSON}: paths.${_path}.${_architecture}.die_classes[${_class_index}] (${_class}) has no rows: not written by a calibration run")
                    endif()
                    if(_class_verdict STREQUAL "refused")
                        set(_rank 0)
                    elseif(_class_verdict STREQUAL "uncalibrated")
                        set(_rank 1)
                    elseif(_class_verdict STREQUAL "admitted")
                        set(_rank 2)
                    else()
                        message(FATAL_ERROR "${ADMISSION_JSON}: paths.${_path}.${_architecture}.die_classes[${_class_index}].verdict is '${_class_verdict}'")
                    endif()
                    if(_rank LESS _worst)
                        set(_worst ${_rank})
                    endif()
                    if(_classes STREQUAL "")
                        set(_classes "${_class}")
                    else()
                        set(_classes "${_classes},${_class}")
                    endif()
                endforeach()
                # CMake's regex has no {n} quantifier: the run id is <8 digits>T<6 digits>Z-<8 hex>
                set(_digit "[0-9]")
                set(_hex "[0-9a-f]")
                if(NOT _run_id MATCHES "^${_digit}${_digit}${_digit}${_digit}${_digit}${_digit}${_digit}${_digit}T${_digit}${_digit}${_digit}${_digit}${_digit}${_digit}Z-${_hex}${_hex}${_hex}${_hex}${_hex}${_hex}${_hex}${_hex}$")
                    message(FATAL_ERROR "${ADMISSION_JSON}: paths.${_path}.${_architecture} has measured die classes but run_id '${_run_id}' is not a stage run id")
                endif()
                if((_verdict STREQUAL "refused" AND NOT _worst EQUAL 0) OR (_verdict STREQUAL "uncalibrated" AND NOT _worst EQUAL 1) OR (_verdict STREQUAL "admitted" AND NOT _worst EQUAL 2))
                    message(FATAL_ERROR "${ADMISSION_JSON}: paths.${_path}.${_architecture}.verdict '${_verdict}' is not the worst over its die classes (${_classes}): not written by a calibration run")
                endif()
            else()
                if(NOT _verdict STREQUAL "uncalibrated")
                    message(FATAL_ERROR "${ADMISSION_JSON}: paths.${_path}.${_architecture}.verdict '${_verdict}' has no measured die class: not written by a calibration run")
                endif()
                if(NOT _run_id STREQUAL "")
                    message(FATAL_ERROR "${ADMISSION_JSON}: paths.${_path}.${_architecture} names run '${_run_id}' without a die class")
                endif()
            endif()
            _admission_cxx_literal("${_architecture}" _architecture_literal)
            _admission_cxx_literal("${_run_id}" _run_id_literal)
            _admission_cxx_literal("${_decided_by}" _decided_by_literal)
            _admission_cxx_literal("${_classes}" _classes_literal)
            string(APPEND _admission_rows
                "    {ggml_metalium_arch_path::${_path}, ${_architecture_literal}, ggml_metalium_admission_verdict::${_verdict}, ${_run_id_literal}, ${_decided_by_literal}, ${_classes_literal}},\n")
            math(EXPR _admission_row_count "${_admission_row_count} + 1")
        endforeach()
    endforeach()
endif()

set(_admission_table_content
"// Generated by cmake/admission_table.cmake from admission/admission.json at configure; do not edit or check in.
// Every verdict here was recorded by the maintainers' calibration runs (rules ${_admission_rules}).
// Include admission.hpp before this file.
#pragma once

constexpr char GGML_METALIUM_ADMISSION_SOURCE_SHA256[] = \"${_admission_sha256}\";
constexpr char GGML_METALIUM_ADMISSION_RULES[] = \"${_admission_rules}\";
constexpr size_t GGML_METALIUM_ADMISSION_ROW_COUNT = ${_admission_row_count};
constexpr ggml_metalium_admission_row GGML_METALIUM_ADMISSION_ROWS[GGML_METALIUM_ADMISSION_ROW_COUNT > 0 ? GGML_METALIUM_ADMISSION_ROW_COUNT : 1] = {
${_admission_rows}};
")

# Write through a staging file so an unchanged table does not touch the include's timestamp.
set(_admission_table_stage "${ADMISSION_TABLE_OUTPUT}.stage")
file(WRITE "${_admission_table_stage}" "${_admission_table_content}")
configure_file("${_admission_table_stage}" "${ADMISSION_TABLE_OUTPUT}" COPYONLY)
file(REMOVE "${_admission_table_stage}")
