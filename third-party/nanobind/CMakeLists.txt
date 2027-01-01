# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

therock_subproject_fetch(therock-nanobind-sources
  CMAKE_PROJECT
  # Source distribution includes the bundled robin-map headers.
  URL https://files.pythonhosted.org/packages/source/n/nanobind/nanobind-2.9.0.tar.gz
  URL_HASH SHA256=c8d5154c4f44a52cccbc18fdb824c6e9ce55ee97a2f52e80116b65ef7ca34fd8
)

therock_cmake_subproject_declare(therock-nanobind
  USE_DIST_AMDGPU_TARGETS
  BACKGROUND_BUILD
  EXCLUDE_FROM_ALL
  NO_MERGE_COMPILE_COMMANDS
  OUTPUT_ON_FAILURE
  EXTERNAL_SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/source"
  CMAKE_ARGS
    -DNB_TEST=OFF
    -DNB_USE_SUBMODULE_DEPS=ON
)
therock_cmake_subproject_provide_package(therock-nanobind nanobind nanobind/cmake)
therock_cmake_subproject_activate(therock-nanobind)
