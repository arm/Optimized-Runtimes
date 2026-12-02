# Verify the deployment boundary of a built native runtime binary. readelf
# inspects the dynamic section without loading the library and confirms that it
# names only the expected system dependencies. nm confirms that the library
# exports exactly the public C ABI. CTest invokes this script for the library
# produced by the CMake target.

if(NOT DEFINED NATIVE_RUNTIME OR NOT EXISTS "${NATIVE_RUNTIME}")
  message(FATAL_ERROR "Native runtime does not exist: ${NATIVE_RUNTIME}")
endif()

find_program(READELF_EXECUTABLE readelf REQUIRED)
find_program(NM_EXECUTABLE nm REQUIRED)

# Dynamic-library boundary
execute_process(
  COMMAND "${READELF_EXECUTABLE}" --dynamic --wide "${NATIVE_RUNTIME}"
  OUTPUT_VARIABLE dynamic_section
  COMMAND_ERROR_IS_FATAL ANY)
set(expected_libraries
  libc.so.6
  libgcc_s.so.1
  libm.so.6
  libstdc++.so.6)
set(actual_libraries)
string(REPLACE "\n" ";" dynamic_section_lines "${dynamic_section}")
foreach(line IN LISTS dynamic_section_lines)
  if(line MATCHES "\\(NEEDED\\).*\\[([^]]+)\\]")
    list(APPEND actual_libraries "${CMAKE_MATCH_1}")
  endif()
endforeach()
# Debian's stack protector reads __stack_chk_guard from the system loader.
# Allow the loader dependency only when the library imports that guard.
list(FIND actual_libraries "ld-linux-aarch64.so.1" loader_index)
if(NOT loader_index EQUAL -1)
  execute_process(
    COMMAND "${NM_EXECUTABLE}" -D --undefined-only "${NATIVE_RUNTIME}"
    OUTPUT_VARIABLE undefined_symbols
    COMMAND_ERROR_IS_FATAL ANY)
  if(undefined_symbols MATCHES "__stack_chk_guard@")
    list(APPEND expected_libraries ld-linux-aarch64.so.1)
  endif()
endif()
list(SORT expected_libraries)
list(SORT actual_libraries)
if(NOT actual_libraries STREQUAL expected_libraries)
  message(FATAL_ERROR
    "Unexpected native runtime dependencies. "
    "Expected: ${expected_libraries}. Actual: ${actual_libraries}")
endif()

# Public-symbol boundary
execute_process(
  COMMAND "${NM_EXECUTABLE}" -D --defined-only "${NATIVE_RUNTIME}"
  OUTPUT_VARIABLE nm_output
  COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL "[0-9A-Fa-f]+ [A-Za-z] ([A-Za-z0-9_]+)" symbol_rows "${nm_output}")
set(actual_exports)
foreach(row IN LISTS symbol_rows)
  string(REGEX REPLACE ".* " "" symbol "${row}")
  list(APPEND actual_exports "${symbol}")
endforeach()
set(expected_exports
  arm_runtime_create
  arm_runtime_destroy
  arm_runtime_execute
  arm_runtime_get_input_info
  arm_runtime_get_output_info
  arm_runtime_status_message
  y26_native_arena_bytes
  y26_native_preprocess_image_no_resize)
# Compare symbol names independently of nm output and declaration order.
list(SORT actual_exports)
list(SORT expected_exports)
if(NOT actual_exports STREQUAL expected_exports)
  message(FATAL_ERROR "Unexpected native runtime exports: ${actual_exports}")
endif()
