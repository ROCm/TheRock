# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.25)
project(rocjitsu_embed_package LANGUAGES NONE)

foreach(_required_file ROCJITSU_EMBED_LIBRARY ROCJITSU_EMBED_HELPER)
  if(NOT EXISTS "${${_required_file}}")
    message(FATAL_ERROR
      "${_required_file} does not exist: ${${_required_file}}"
    )
  endif()
endforeach()

install(FILES "${ROCJITSU_EMBED_LIBRARY}" DESTINATION lib)
install(PROGRAMS "${ROCJITSU_EMBED_HELPER}"
  DESTINATION libexec/rocjitsu-embed
)
