# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(WIN32 AND THEROCK_BUILD_COMGR_TESTS AND COMGR_BUILD_SHARED_LIBS)
  add_custom_target(therock-comgr-test-runtime ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "$<TARGET_FILE:amd_comgr>" "${CMAKE_CURRENT_BINARY_DIR}/test/"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "$<TARGET_FILE:amd_comgr>" "${CMAKE_CURRENT_BINARY_DIR}/test-lit/"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "$<TARGET_FILE:amd_comgr>" "${CMAKE_CURRENT_BINARY_DIR}/test-unit/"
    DEPENDS amd_comgr
    VERBATIM
  )
  add_dependencies(check-comgr therock-comgr-test-runtime)
  add_dependencies(test-lit therock-comgr-test-runtime)
  if(TARGET test-unit)
    add_dependencies(test-unit therock-comgr-test-runtime)
  endif()
endif()

# install(TARGETS) does not install PDBs, so install the comgr PDB explicitly.
if(MSVC AND THEROCK_FLAG_WINDOWS_DRIVER_BUILD AND TARGET amd_comgr)
  get_target_property(_comgr_target_type amd_comgr TYPE)
  if(_comgr_target_type STREQUAL "SHARED_LIBRARY")
    install(
      FILES "$<TARGET_PDB_FILE:amd_comgr>"
      DESTINATION "${CMAKE_INSTALL_BINDIR}"
      COMPONENT amd-comgr
      OPTIONAL
    )
  endif()
endif()
