# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Adds a test for shared libraries under a common path.
# PATH: Common path (relative to CMAKE_CURRENT_BINARY_DIR if not absolute)
# LIB_NAMES: Library names to validate
function(therock_test_validate_shared_lib)
  cmake_parse_arguments(
    PARSE_ARGV 0 ARG
    ""
    "PATH"
    "LIB_NAMES"
  )

  # Skip shared-library dlopen validation for sanitizer builds.
  if(NOT "${THEROCK_SANITIZER}" STREQUAL "")
    return()
  endif()

  if(WIN32)
    # This helper is Linux only. In the future, we can have separate DLL_NAMES
    # and verify.
    return()
  endif()

  if(NOT IS_ABSOLUTE ARG_PATH)
    cmake_path(ABSOLUTE_PATH ARG_PATH BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  endif()

  foreach(lib_name ${ARG_LIB_NAMES})
    add_test(
      NAME therock-validate-shared-lib-${lib_name}
      COMMAND
        "${Python3_EXECUTABLE}" "${THEROCK_SOURCE_DIR}/build_tools/validate_shared_library.py"
          "${ARG_PATH}/${lib_name}"
    )
  endforeach()
endfunction()

# Adds a test that a Windows executable or DLL imports only the DLLs it is
# allowed to.  Does nothing on other platforms.
# NAME: Test name
# FILE: The executable or DLL to check
# READOBJ: Path to llvm-readobj
# ALLOW: Regular expressions for the allowed DLL names, in lowercase.  Each is
#   matched against a whole name, lowercased.
#
# The test fails naming every imported DLL, delay-loaded ones included, that no
# expression matches.  A DLL the build machine has but a user's machine may not,
# such as one from MSYS2's ucrt64/bin, loads fine where the binary was built and
# only fails to start elsewhere, so nothing else would notice it.
function(therock_test_validate_imports)
  cmake_parse_arguments(
    PARSE_ARGV 0 ARG
    ""
    "NAME;FILE;READOBJ"
    "ALLOW"
  )

  if(NOT WIN32)
    return()
  endif()

  list(JOIN ARG_ALLOW "|" _allow)
  # The test runs this file as a script, which does the check below.
  add_test(
    NAME "${ARG_NAME}"
    COMMAND "${CMAKE_COMMAND}"
      "-DFILE=${ARG_FILE}"
      "-DREADOBJ=${ARG_READOBJ}"
      "-DALLOW=${_allow}"
      -P "${CMAKE_CURRENT_FUNCTION_LIST_FILE}"
  )
endfunction()

# Adds a test that a Windows driver build staged the Comgr and HIP/OpenCL
# runtime binaries it ships.  Does nothing outside Windows driver builds.  The
# test checks build outputs, so it is added even when THEROCK_BUILD_TESTING is
# OFF.
function(therock_test_validate_windows_driver)
  if(NOT WIN32 OR NOT THEROCK_FLAG_WINDOWS_DRIVER_BUILD)
    return()
  endif()

  set(_comgr_dll_name "${THEROCK_COMGR_DLL_NAME}")
  if(NOT _comgr_dll_name)
    set(_comgr_dll_name "amd_comgr.dll")
  endif()

  add_test(
    NAME therock-validate-windows-driver
    COMMAND
      "${Python3_EXECUTABLE}" "${THEROCK_SOURCE_DIR}/cmake/tests/validate_windows_driver.py"
        --build-dir "${THEROCK_BINARY_DIR}"
        --comgr-dll-name "${_comgr_dll_name}"
  )
endfunction()

# The check that therock_test_validate_imports() registers, run as
#
#   cmake -DFILE=<exe or dll> -DREADOBJ=<llvm-readobj> -DALLOW=<regex>
#         -P cmake/therock_testing.cmake
#
# ALLOW is a single expression, the alternatives joined with "|".
function(_therock_check_imports)
  foreach(_var FILE READOBJ ALLOW)
    if(NOT ${_var})
      message(FATAL_ERROR "FILE, READOBJ and ALLOW are all required")
    endif()
  endforeach()
  if(NOT EXISTS "${READOBJ}")
    message(FATAL_ERROR "llvm-readobj not found: ${READOBJ}")
  endif()

  execute_process(
    COMMAND "${READOBJ}" --coff-imports "${FILE}"
    RESULT_VARIABLE _result
    OUTPUT_VARIABLE _output
    ERROR_VARIABLE _error)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "${READOBJ} --coff-imports ${FILE} failed: ${_error}")
  endif()

  # Each Import and DelayImport record has one "Name: <dll>" line.  The symbols
  # under it are "Symbol: ..." lines, so they do not match.
  string(REGEX MATCHALL "(^|\n)[ \t]*Name: [^\r\n]+" _lines "${_output}")
  set(_bad)
  set(_count 0)
  foreach(_line IN LISTS _lines)
    string(REGEX REPLACE "^[\r\n \t]*Name: " "" _dll "${_line}")
    string(TOLOWER "${_dll}" _dll)
    math(EXPR _count "${_count} + 1")
    if(NOT _dll MATCHES "^(${ALLOW})$")
      list(APPEND _bad "${_dll}")
    endif()
  endforeach()

  # Every Windows binary imports something, so an empty list means the output
  # was not what this check expects, not that the binary is clean.
  if(_count EQUAL 0)
    message(FATAL_ERROR
      "Found no imports in ${FILE}, llvm-readobj's output being:\n${_output}")
  endif()
  if(_bad)
    list(JOIN _bad ", " _bad)
    message(FATAL_ERROR "${FILE} imports DLLs outside the allowed set: ${_bad}")
  endif()
  message(STATUS "${FILE}: all ${_count} imported DLLs allowed")
endfunction()

# Run as a script by the test, as opposed to included by a CMakeLists.txt, or
# by another script.
if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
  _therock_check_imports()
endif()
