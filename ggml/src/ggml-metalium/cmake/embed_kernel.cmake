# SPDX-License-Identifier: MIT
# Called by add_custom_command
# A kernel compiled from a string has no directory on the include path, so a quoted #include that resolves next to the
# including file (kernels/gguf/, kernels/hc/) is inlined, under a guard that keeps #pragma once's meaning.
function(inline_local_includes path out)
    get_filename_component(dir "${path}" DIRECTORY)
    file(READ "${path}" text)
    string(REGEX MATCHALL "#include \"[^\"]+\"" lines "${text}")
    foreach(line IN LISTS lines)
        string(REGEX REPLACE "#include \"([^\"]+)\"" "\\1" name "${line}")
        get_filename_component(header "${dir}/${name}" ABSOLUTE)
        if(EXISTS "${header}")
            inline_local_includes("${header}" body)
            string(MAKE_C_IDENTIFIER "GGML_METALIUM_INLINED_${name}" guard)
            string(REPLACE "${line}" "#ifndef ${guard}\n#define ${guard}\n${body}\n#endif" text "${text}")
        endif()
    endforeach()
    string(REPLACE "#pragma once" "" text "${text}")
    set(${out} "${text}" PARENT_SCOPE)
endfunction()

inline_local_includes("${INPUT}" KERNEL_CONTENT)

file(WRITE "${OUTPUT}" "
#include <string>
#include <unordered_map>

extern std::unordered_map<std::string, std::string>& ggml_metalium_get_kernel_map();

static const std::string ${NAME}_src = R\"(${KERNEL_CONTENT})\";
void metalium_kernel_register_${NAME}() {
    ggml_metalium_get_kernel_map().emplace(\"${NAME}\", ${NAME}_src);
}
")
