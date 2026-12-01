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

# This packaging check also applies when subproject test binaries are disabled.
function(therock_add_windows_driver_validation)
  if(NOT WIN32 OR NOT THEROCK_FLAG_WINDOWS_DRIVER_BUILD)
    return()
  endif()

  set(_comgr_dll_name "${THEROCK_COMGR_DLL_NAME}")
  if(NOT _comgr_dll_name)
    set(_comgr_dll_name "amd_comgr.dll")
  endif()

  add_custom_target(therock-validate-windows-driver
    COMMAND
      "${Python3_EXECUTABLE}" "${THEROCK_SOURCE_DIR}/cmake/tests/validate_windows_driver.py"
        --build-dir "${THEROCK_BINARY_DIR}"
        --comgr-dll-name "${_comgr_dll_name}"
    DEPENDS amd-comgr+stage hip-clr+stage ocl-clr+stage
    COMMENT "Validating Windows driver Comgr and runtime artifacts"
    VERBATIM
  )
endfunction()
