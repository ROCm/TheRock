# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# The CPU-only HRR test suites install to share/hrr/test, not bin, so their
# RPATH must be computed relative to that directory to find libamdhip64.
foreach(_target ${THEROCK_EXECUTABLE_TARGETS})
  if(_target STREQUAL "hrr-unit-tests" OR _target STREQUAL "hrr-handler-tests")
    set_target_properties("${_target}" PROPERTIES
      THEROCK_INSTALL_RPATH_ORIGIN "share/hrr/test")
  endif()
endforeach()
