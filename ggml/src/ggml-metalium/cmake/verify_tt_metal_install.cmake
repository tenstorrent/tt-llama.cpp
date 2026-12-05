# SPDX-License-Identifier: MIT
if(NOT DEFINED TT_METAL_SOURCE_ROOT OR NOT DEFINED TT_METAL_INSTALL_ROOT OR
   NOT DEFINED TT_METAL_BUILD_ROOT OR NOT DEFINED TT_METAL_INSTALL_MANIFEST OR
   NOT DEFINED TT_METAL_LINKED_LIBRARIES OR NOT DEFINED TT_METAL_EXPECTED_COMMIT)
    message(
        FATAL_ERROR
        "tt-metal source, build, install, manifest, and linked libraries are required"
    )
endif()
if(NOT EXISTS "${TT_METAL_INSTALL_MANIFEST}")
    message(FATAL_ERROR "tt-metal install manifest is missing: ${TT_METAL_INSTALL_MANIFEST}")
endif()

file(REAL_PATH "${TT_METAL_SOURCE_ROOT}" _tt_metal_source_root_real)
file(REAL_PATH "${TT_METAL_BUILD_ROOT}" _tt_metal_build_root_real)
file(REAL_PATH "${TT_METAL_INSTALL_ROOT}" _tt_metal_install_root_real)
if(_tt_metal_source_root_real STREQUAL _tt_metal_build_root_real OR
   _tt_metal_source_root_real STREQUAL _tt_metal_install_root_real)
    message(FATAL_ERROR "tt-metal source cannot alias its build or install root")
endif()
string(LENGTH "${TT_METAL_EXPECTED_COMMIT}" _tt_metal_expected_commit_length)
if(NOT _tt_metal_expected_commit_length EQUAL 40 OR
   NOT TT_METAL_EXPECTED_COMMIT MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "reviewed tt-metal commit must be a full lowercase SHA-1")
endif()
find_program(_tt_metal_git NAMES git REQUIRED)
execute_process(
    COMMAND "${_tt_metal_git}" -C "${_tt_metal_source_root_real}" rev-parse HEAD
    RESULT_VARIABLE _tt_metal_commit_status
    OUTPUT_VARIABLE _tt_metal_source_commit
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE _tt_metal_commit_error
)
execute_process(
    COMMAND "${_tt_metal_git}" -C "${_tt_metal_source_root_real}" rev-parse "HEAD^{tree}"
    RESULT_VARIABLE _tt_metal_tree_status
    OUTPUT_VARIABLE _tt_metal_source_tree
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE _tt_metal_tree_error
)
execute_process(
    COMMAND
        "${_tt_metal_git}" -C "${_tt_metal_source_root_real}"
        status --porcelain=v1 --untracked-files=all
    RESULT_VARIABLE _tt_metal_worktree_status
    OUTPUT_VARIABLE _tt_metal_worktree_changes
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE _tt_metal_worktree_error
)
execute_process(
    COMMAND
        "${_tt_metal_git}" -C "${_tt_metal_source_root_real}"
        submodule status --recursive
    RESULT_VARIABLE _tt_metal_submodule_status
    OUTPUT_VARIABLE _tt_metal_submodule_identity
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE _tt_metal_submodule_error
)
if(NOT _tt_metal_commit_status EQUAL 0 OR NOT _tt_metal_tree_status EQUAL 0 OR
   NOT _tt_metal_worktree_status EQUAL 0 OR NOT _tt_metal_submodule_status EQUAL 0)
    message(
        FATAL_ERROR
        "cannot establish exact tt-metal source identity: ${_tt_metal_commit_error} "
        "${_tt_metal_tree_error} ${_tt_metal_worktree_error} ${_tt_metal_submodule_error}"
    )
endif()
if(NOT _tt_metal_source_commit STREQUAL TT_METAL_EXPECTED_COMMIT)
    message(
        FATAL_ERROR
        "tt-metal source commit does not match the reviewed pin: "
        "${_tt_metal_source_commit} != ${TT_METAL_EXPECTED_COMMIT}"
    )
endif()
if(_tt_metal_worktree_changes)
    message(
        FATAL_ERROR
        "tt-metal source or submodule worktree has tracked or untracked changes"
    )
endif()
if(_tt_metal_submodule_identity MATCHES "(^|\n)[-+U]")
    message(FATAL_ERROR "tt-metal submodules are uninitialized or not at recorded commits")
endif()
string(
    SHA256 TT_METAL_SOURCE_FINGERPRINT
    "commit:${_tt_metal_source_commit}:tree:${_tt_metal_source_tree}:submodules:${_tt_metal_submodule_identity}"
)

# A build/install pair can be internally identical while still having been
# produced from an older checkout at the same path. Verify the read-only record
# emitted by the controlled build transaction before using any of its inputs.
set(
    TT_METAL_BUILD_PROVENANCE
    "${TT_METAL_BUILD_ROOT}/tt-metal-eval-build-provenance.json"
)
set(_tt_metal_build_cache "${TT_METAL_BUILD_ROOT}/CMakeCache.txt")
if(NOT EXISTS "${_tt_metal_build_cache}")
    message(FATAL_ERROR "tt-metal build cache is missing: ${_tt_metal_build_cache}")
endif()
if(DEFINED TT_METAL_WRITE_BUILD_PROVENANCE)
    message(
        FATAL_ERROR
        "tt-metal provenance verification is read-only; the provenance record must be "
        "emitted by the controlled tt-metal build/install transaction"
    )
elseif(NOT EXISTS "${TT_METAL_BUILD_PROVENANCE}")
    message(
        FATAL_ERROR
        "tt-metal build has no exact-source provenance record: ${TT_METAL_BUILD_PROVENANCE}; "
        "use a fresh reviewed build/install before configuring ggml"
    )
else()
    set(
        _tt_metal_provenance_tool
        "${CMAKE_CURRENT_LIST_DIR}/../tools/build_tt_metal_with_source_id.py"
    )
    if(NOT EXISTS "${_tt_metal_provenance_tool}")
        message(FATAL_ERROR "reviewed tt-metal provenance verifier is missing")
    endif()
    find_program(_tt_metal_provenance_python NAMES python3 REQUIRED)
    execute_process(
        COMMAND
            "${_tt_metal_provenance_python}" "${_tt_metal_provenance_tool}" verify
            --source-root "${_tt_metal_source_root_real}"
            --build-root "${_tt_metal_build_root_real}"
            --install-root "${_tt_metal_install_root_real}"
            --expected-commit "${TT_METAL_EXPECTED_COMMIT}"
            --record "${TT_METAL_BUILD_PROVENANCE}"
        RESULT_VARIABLE _tt_metal_provenance_status
        OUTPUT_VARIABLE _tt_metal_provenance_output
        ERROR_VARIABLE _tt_metal_provenance_error
    )
    if(NOT _tt_metal_provenance_status EQUAL 0)
        message(
            FATAL_ERROR
            "tt-metal build provenance does not match the fresh controlled build transaction: "
            "${_tt_metal_provenance_error}${_tt_metal_provenance_output}"
        )
    endif()
endif()
file(SHA256 "${TT_METAL_BUILD_PROVENANCE}" TT_METAL_BUILD_PROVENANCE_SHA256)
file(READ "${TT_METAL_BUILD_PROVENANCE}" _tt_metal_build_provenance_json)
string(
    JSON _tt_metal_compiler_inputs_path
    GET "${_tt_metal_build_provenance_json}" compiler_inputs path
)

# Build a content-addressed index from Git-tracked source/submodule headers and
# the checksum-validated controlled-build inputs. Do not recursively scan
# arbitrary checkout children: an old build directory or Python environment
# must never satisfy the installed tree's source comparison.
execute_process(
    COMMAND
        "${_tt_metal_git}" -C "${_tt_metal_source_root_real}"
        ls-files -- "*.h" "*.hpp"
    RESULT_VARIABLE _tt_metal_tracked_headers_status
    OUTPUT_VARIABLE _tt_metal_tracked_header_paths
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE _tt_metal_tracked_headers_error
)
if(NOT _tt_metal_tracked_headers_status EQUAL 0)
    message(
        FATAL_ERROR
        "cannot enumerate tracked tt-metal headers: ${_tt_metal_tracked_headers_error}"
    )
endif()
string(REPLACE "\n" ";" _tt_metal_tracked_header_paths "${_tt_metal_tracked_header_paths}")
set(_tt_metal_source_headers "")
foreach(_tracked_relative IN LISTS _tt_metal_tracked_header_paths)
    if(_tracked_relative)
        list(APPEND _tt_metal_source_headers "${_tt_metal_source_root_real}/${_tracked_relative}")
    endif()
endforeach()
string(REPLACE "\n" ";" _tt_metal_submodule_lines "${_tt_metal_submodule_identity}")
foreach(_submodule_line IN LISTS _tt_metal_submodule_lines)
    if(NOT _submodule_line MATCHES "^[ +]?[0-9a-f]+ ([^ ]+)")
        continue()
    endif()
    set(_submodule_relative "${CMAKE_MATCH_1}")
    set(_submodule_root "${_tt_metal_source_root_real}/${_submodule_relative}")
    execute_process(
        COMMAND
            "${_tt_metal_git}" -C "${_submodule_root}"
            ls-files -- "*.h" "*.hpp"
        RESULT_VARIABLE _submodule_headers_status
        OUTPUT_VARIABLE _submodule_header_paths
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_VARIABLE _submodule_headers_error
    )
    if(NOT _submodule_headers_status EQUAL 0)
        message(
            FATAL_ERROR
            "cannot enumerate tt-metal submodule headers: ${_submodule_headers_error}"
        )
    endif()
    string(REPLACE "\n" ";" _submodule_header_paths "${_submodule_header_paths}")
    foreach(_submodule_header IN LISTS _submodule_header_paths)
        if(_submodule_header)
            list(
                APPEND _tt_metal_source_headers
                "${_submodule_root}/${_submodule_header}"
            )
        endif()
    endforeach()
endforeach()
file(
    GLOB_RECURSE _tt_metal_cpm_headers
    LIST_DIRECTORIES FALSE
    "${_tt_metal_source_root_real}/.cpmcache/*.h"
    "${_tt_metal_source_root_real}/.cpmcache/*.hpp"
)
list(APPEND _tt_metal_source_headers ${_tt_metal_cpm_headers})
set(_tt_metal_extract_header_hashes [=[
import json
import pathlib
import sys

inventory = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
install_root = pathlib.Path(sys.argv[2]).resolve()
hashes = set()
for entry in inventory["entries"]:
    path = pathlib.Path(entry["resolved_path"])
    try:
        path.resolve().relative_to(install_root)
    except ValueError:
        pass
    else:
        continue
    if path.suffix in {".h", ".hpp"}:
        hashes.add(entry["sha256"])
sys.stdout.write("\n".join(sorted(hashes)))
]=])
execute_process(
    COMMAND
        "${_tt_metal_provenance_python}" -c "${_tt_metal_extract_header_hashes}"
        "${_tt_metal_compiler_inputs_path}" "${_tt_metal_install_root_real}"
    RESULT_VARIABLE _tt_metal_header_hash_status
    OUTPUT_VARIABLE _tt_metal_controlled_header_hashes
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE _tt_metal_header_hash_error
)
if(NOT _tt_metal_header_hash_status EQUAL 0 OR NOT _tt_metal_controlled_header_hashes)
    message(
        FATAL_ERROR
        "cannot extract controlled tt-metal header inputs: ${_tt_metal_header_hash_error}"
    )
endif()
string(REPLACE "\n" ";" _tt_metal_controlled_header_hashes "${_tt_metal_controlled_header_hashes}")
list(REMOVE_DUPLICATES _tt_metal_source_headers)
set(_tt_metal_source_header_count 0)
set(_tt_metal_source_header_identities "")
foreach(_controlled_header_sha256 IN LISTS _tt_metal_controlled_header_hashes)
    string(LENGTH "${_controlled_header_sha256}" _controlled_header_sha256_length)
    if(NOT _controlled_header_sha256_length EQUAL 64 OR
       NOT _controlled_header_sha256 MATCHES "^[0-9a-f]+$")
        message(FATAL_ERROR "controlled tt-metal header input has an invalid SHA-256")
    endif()
    set("_tt_metal_source_header_${_controlled_header_sha256}" TRUE)
    list(
        APPEND _tt_metal_source_header_identities
        "controlled-build-input:${_controlled_header_sha256}"
    )
    math(EXPR _tt_metal_source_header_count "${_tt_metal_source_header_count} + 1")
endforeach()
foreach(_source_header IN LISTS _tt_metal_source_headers)
    file(REAL_PATH "${_source_header}" _source_header_real)
    string(FIND "${_source_header_real}" "${_tt_metal_build_root_real}/" _in_build_root)
    string(FIND "${_source_header_real}" "${_tt_metal_install_root_real}/" _in_install_root)
    if(_in_build_root EQUAL 0 OR _in_install_root EQUAL 0)
        continue()
    endif()
    file(SHA256 "${_source_header_real}" _source_sha256)
    file(
        RELATIVE_PATH _source_header_relative
        "${_tt_metal_source_root_real}"
        "${_source_header_real}"
    )
    set("_tt_metal_source_header_${_source_sha256}" TRUE)
    list(
        APPEND _tt_metal_source_header_identities
        "${_source_header_relative}:${_source_sha256}"
    )
    math(EXPR _tt_metal_source_header_count "${_tt_metal_source_header_count} + 1")
endforeach()
if(_tt_metal_source_header_count EQUAL 0)
    message(FATAL_ERROR "tt-metal source header inventory is empty")
endif()
list(SORT _tt_metal_source_header_identities)
string(
    SHA256 TT_METAL_SOURCE_HEADER_FINGERPRINT
    "${_tt_metal_source_header_identities}"
)

file(
    GLOB_RECURSE _tt_metal_installed_headers
    LIST_DIRECTORIES FALSE
    "${TT_METAL_INSTALL_ROOT}/include/*.h"
    "${TT_METAL_INSTALL_ROOT}/include/*.hpp"
)
set(_tt_metal_compared_headers 0)
set(_tt_metal_header_identities "")
foreach(_installed_header IN LISTS _tt_metal_installed_headers)
    if(IS_SYMLINK "${_installed_header}")
        message(FATAL_ERROR "tt-metal installed header must not be a symlink: ${_installed_header}")
    endif()
    file(
        RELATIVE_PATH _header_relative
        "${TT_METAL_INSTALL_ROOT}/include"
        "${_installed_header}"
    )
    file(SHA256 "${_installed_header}" _installed_sha256)
    if(NOT DEFINED _tt_metal_source_header_${_installed_sha256})
        # xtensor generates one umbrella header from the dependency's reviewed
        # header list during configuration. Bind its installed copy to the
        # distinct generated build output and to the exact generator input.
        # Every other installed C/C++ header must be source-identical.
        if(_header_relative STREQUAL "xtensor.hpp")
            set(_generated_header "${TT_METAL_BUILD_ROOT}/xtensor.hpp")
            if(NOT EXISTS "${_generated_header}")
                message(FATAL_ERROR "generated xtensor header is missing: ${_generated_header}")
            endif()
            file(REAL_PATH "${_generated_header}" _generated_header_real)
            file(REAL_PATH "${_installed_header}" _installed_header_real)
            if(_generated_header_real STREQUAL _installed_header_real)
                message(FATAL_ERROR "generated and installed xtensor headers alias the same file")
            endif()
            file(SHA256 "${_generated_header_real}" _generated_sha256)
            if(NOT _generated_sha256 STREQUAL _installed_sha256)
                message(FATAL_ERROR "installed xtensor header differs from its generated build output")
            endif()
            file(
                GLOB _xtensor_generator_candidates
                LIST_DIRECTORIES FALSE
                "${_tt_metal_source_root_real}/.cpmcache/xtensor/*/CMakeLists.txt"
            )
            list(LENGTH _xtensor_generator_candidates _xtensor_generator_count)
            if(NOT _xtensor_generator_count EQUAL 1)
                message(FATAL_ERROR "expected exactly one pinned xtensor header generator")
            endif()
            list(GET _xtensor_generator_candidates 0 _xtensor_generator)
            file(READ "${_xtensor_generator}" _xtensor_generator_source)
            if(NOT _xtensor_generator_source MATCHES
               "file\\(WRITE \"\\$\\{CMAKE_BINARY_DIR\\}/xtensor\\.hpp\"")
                message(FATAL_ERROR "pinned xtensor source does not define the reviewed umbrella generator")
            endif()
            file(SHA256 "${_xtensor_generator}" _xtensor_generator_sha256)
            list(
                APPEND _tt_metal_header_identities
                "${_header_relative}:${_installed_sha256}:generated-by:${_xtensor_generator_sha256}"
            )
        else()
            message(
                FATAL_ERROR
                "unbound or stale tt-metal installed header: ${_installed_header} has no "
                "content-identical source/dependency counterpart outside the install tree"
            )
        endif()
    else()
        list(
            APPEND _tt_metal_header_identities
            "${_header_relative}:${_installed_sha256}:source-identical"
        )
    endif()
    math(EXPR _tt_metal_compared_headers "${_tt_metal_compared_headers} + 1")
endforeach()
if(_tt_metal_compared_headers EQUAL 0)
    message(FATAL_ERROR "no installed tt-metal headers could be bound to the source/build tree")
endif()
list(SORT _tt_metal_header_identities)
string(
    SHA256 TT_METAL_HEADER_FINGERPRINT
    "source:${TT_METAL_SOURCE_FINGERPRINT}:source-headers:${TT_METAL_SOURCE_HEADER_FINGERPRINT}:headers:${_tt_metal_header_identities}"
)
set(TT_METAL_COMPARED_HEADER_COUNT "${_tt_metal_compared_headers}")

file(STRINGS "${TT_METAL_INSTALL_MANIFEST}" _tt_metal_install_entries)
set(TT_METAL_VERIFIED_INSTALLED_LIBRARIES "")
set(_tt_metal_library_identities "")

# A library's link identity: its GNU build ID (the linker's hash of the output, which CMake's install leaves alone) and
# its dynamic table without RPATH/RUNPATH (the one part install rewrites, in place). readelf or llvm-readelf print both
# the same way. Without them, `<prefix>_FAILURE` says why: no readelf, readelf failed, or no build ID.
function(_tt_metal_read_elf_identity _library _prefix)
    set(_readelf "${CMAKE_READELF}")
    if(NOT _readelf)
        unset(_readelf)
        unset(_readelf CACHE)
        find_program(_readelf NAMES readelf llvm-readelf)
    endif()
    if(NOT _readelf)
        set("${_prefix}_FAILURE" "no readelf or llvm-readelf to read their build IDs" PARENT_SCOPE)
        return()
    endif()
    execute_process(
        COMMAND "${_readelf}" -n "${_library}"
        RESULT_VARIABLE _notes_status
        OUTPUT_VARIABLE _notes
        ERROR_VARIABLE _notes_error
    )
    execute_process(
        COMMAND "${_readelf}" --dynamic --wide "${_library}"
        RESULT_VARIABLE _dynamic_status
        OUTPUT_VARIABLE _dynamic
        ERROR_VARIABLE _dynamic_error
    )
    if(NOT _notes_status EQUAL 0 OR NOT _dynamic_status EQUAL 0)
        string(STRIP "${_notes_error} ${_dynamic_error}" _readelf_error)
        set(
            "${_prefix}_FAILURE"
            "${_readelf} failed on ${_library} (${_notes_status}, ${_dynamic_status}): ${_readelf_error}"
            PARENT_SCOPE
        )
        return()
    endif()
    string(REGEX MATCH "Build ID: ([0-9A-Fa-f]+)" _build_id_match "${_notes}")
    if(NOT _build_id_match)
        set(
            "${_prefix}_FAILURE"
            "${_library} has no GNU build ID; link tt-metal with -Wl,--build-id (lld and mold write none by default)"
            PARENT_SCOPE
        )
        return()
    endif()
    set(_build_id "${CMAKE_MATCH_1}")
    string(
        REGEX REPLACE
        "[^\n]*\\((RPATH|RUNPATH)\\)[^\n]*(\n|$)"
        ""
        _dynamic_without_runtime_path
        "${_dynamic}"
    )
    string(SHA256 _dynamic_sha256 "${_dynamic_without_runtime_path}")
    set("${_prefix}_BUILD_ID" "${_build_id}" PARENT_SCOPE)
    set("${_prefix}_DYNAMIC_SHA256" "${_dynamic_sha256}" PARENT_SCOPE)
endfunction()

foreach(_linked_library IN LISTS TT_METAL_LINKED_LIBRARIES)
    if(NOT EXISTS "${_linked_library}")
        message(FATAL_ERROR "tt-metal linked build library is missing: ${_linked_library}")
    endif()
    get_filename_component(_linked_name "${_linked_library}" NAME)
    unset(_installed_library CACHE)
    find_file(
        _installed_library
        NAMES "${_linked_name}"
        PATHS
            "${TT_METAL_INSTALL_ROOT}/lib"
            "${TT_METAL_INSTALL_ROOT}/lib64"
        NO_DEFAULT_PATH
    )
    if(NOT _installed_library)
        message(
            FATAL_ERROR
            "tt-metal install is missing linked library ${_linked_name}; reinstall the "
            "exact build before configuring ggml"
        )
    endif()
    file(REAL_PATH "${_installed_library}" _installed_library_real)
    file(REAL_PATH "${_linked_library}" _linked_library_real)
    if(_linked_library_real STREQUAL _installed_library_real)
        message(
            FATAL_ERROR
            "tt-metal linked and installed libraries alias the same file: "
            "${_linked_library_real}"
        )
    endif()
    set(_library_is_manifested FALSE)
    foreach(_manifest_entry IN LISTS _tt_metal_install_entries)
        if(NOT EXISTS "${_manifest_entry}")
            continue()
        endif()
        file(REAL_PATH "${_manifest_entry}" _manifest_entry_real)
        if(_manifest_entry_real STREQUAL _installed_library_real)
            set(_library_is_manifested TRUE)
            break()
        endif()
    endforeach()
    if(NOT _library_is_manifested)
        message(
            FATAL_ERROR
            "tt-metal installed library is absent from install_manifest.txt: "
            "${_installed_library_real}"
        )
    endif()
    file(SHA256 "${_linked_library_real}" _linked_sha256)
    file(SHA256 "${_installed_library_real}" _installed_library_sha256)
    set(_library_content_matches FALSE)
    set(
        _library_content_identity
        "build-sha256:${_linked_sha256}:installed-sha256:${_installed_library_sha256}"
    )
    if(_linked_sha256 STREQUAL _installed_library_sha256)
        set(_library_content_matches TRUE)
    else()
        # CMake's install rewrites RUNPATH in place, so the copy is the build artifact when the link identities match.
        foreach(_elf IN ITEMS _linked_elf _installed_elf)
            unset(${_elf}_BUILD_ID)
            unset(${_elf}_DYNAMIC_SHA256)
            unset(${_elf}_FAILURE)
        endforeach()
        _tt_metal_read_elf_identity("${_linked_library_real}" _linked_elf)
        _tt_metal_read_elf_identity("${_installed_library_real}" _installed_elf)
        foreach(_elf IN ITEMS _linked_elf _installed_elf)
            if(DEFINED ${_elf}_FAILURE)
                message(
                    FATAL_ERROR
                    "cannot bind ${_installed_library_real} to ${_linked_library}: they differ (RUNPATH "
                    "rewrite?) and ${${_elf}_FAILURE}; or install it byte-identical"
                )
            endif()
        endforeach()
        if(_linked_elf_BUILD_ID STREQUAL _installed_elf_BUILD_ID AND
           _linked_elf_DYNAMIC_SHA256 STREQUAL _installed_elf_DYNAMIC_SHA256)
            set(_library_content_matches TRUE)
            string(
                CONCAT
                _library_content_identity
                "build-sha256:${_linked_sha256}:installed-sha256:${_installed_library_sha256}:"
                "elf-build-id:${_installed_elf_BUILD_ID}:"
                "dynamic-sha256:${_installed_elf_DYNAMIC_SHA256}"
            )
        endif()
    endif()
    if(NOT _library_content_matches)
        message(
            FATAL_ERROR
            "stale tt-metal installed library: ${_installed_library_real} differs from "
            "${_linked_library}; reinstall the exact build before configuring ggml"
        )
    endif()
    list(APPEND TT_METAL_VERIFIED_INSTALLED_LIBRARIES "${_installed_library_real}")
    list(APPEND _tt_metal_library_identities "${_linked_name}:${_library_content_identity}")
endforeach()
list(LENGTH TT_METAL_VERIFIED_INSTALLED_LIBRARIES _tt_metal_verified_library_count)
list(LENGTH TT_METAL_LINKED_LIBRARIES _tt_metal_linked_library_count)
if(NOT _tt_metal_verified_library_count EQUAL _tt_metal_linked_library_count)
    message(FATAL_ERROR "not every linked tt-metal library was content-bound to its install")
endif()
list(SORT _tt_metal_library_identities)
string(
    SHA256 TT_METAL_LIBRARY_FINGERPRINT
    "source:${TT_METAL_SOURCE_FINGERPRINT}:libraries:${_tt_metal_library_identities}"
)
