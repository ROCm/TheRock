# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    # When included in TheRock, we download sources and set up the sub-project.
    set(SQLITE3_VERSION "3.51.3")
    # SQLite encodes the version in amalgamation download URLs as MMNNPP00,
    # with zero-padded minor/patch (e.g. 3.51.3 -> 3510300).
    set(SQLITE3_AMALGAMATION_VERSION "3510300")

    set(_source_dir "${CMAKE_CURRENT_BINARY_DIR}/source")
    cmake_path(RELATIVE_PATH _source_dir BASE_DIRECTORY "${THEROCK_BINARY_DIR}" OUTPUT_VARIABLE _source_dir_arg)
    set(_download_stamp "${_source_dir}/download.stamp")

    therock_subproject_fetch(therock-sqlite3-sources
      SOURCE_DIR "${_source_dir}"
      # Originally mirrored from: "https://sqlite.org/2026/sqlite-amalgamation-${SQLITE3_AMALGAMATION_VERSION}.zip"
      URL "https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/sqlite-amalgamation-${SQLITE3_AMALGAMATION_VERSION}.zip"
      URL_HASH "SHA256=acb1e6f5d832484bf6d32b681e858c38add8b2acdfd42ac5df24b8afb46552b4"
      TOUCH "${_download_stamp}"
    )

    therock_cmake_subproject_declare(therock-sqlite3
      USE_DIST_AMDGPU_TARGETS
      EXTERNAL_SOURCE_DIR .
      FPRINT_SOURCE_DIR "${_source_dir}"
      FPRINT_FILE_GLOBS "${CMAKE_CURRENT_LIST_DIR}/*"
      BINARY_DIR build
      NO_MERGE_COMPILE_COMMANDS
      BACKGROUND_BUILD
      OUTPUT_ON_FAILURE
      CMAKE_ARGS
        "-DSOURCE_DIR=${_source_dir_arg}"
        "-DSQLITE3_VERSION=${SQLITE3_VERSION}"
      INSTALL_DESTINATION
        lib/rocm_sysdeps
      INTERFACE_LINK_DIRS
        lib/rocm_sysdeps/lib
      INTERFACE_PKG_CONFIG_DIRS
        lib/rocm_sysdeps/lib/pkgconfig
      EXTRA_DEPENDS
        "${_download_stamp}"
    )
    therock_cmake_subproject_provide_package(therock-sqlite3 SQLite3 lib/rocm_sysdeps/lib/cmake/SQLite3)
    therock_cmake_subproject_activate(therock-sqlite3)

    therock_test_validate_shared_lib(
      PATH build/dist/lib/rocm_sysdeps/lib
      LIB_NAMES libsqlite3.so
    )
    return()
endif()

# Otherwise, this is the sub-project build.
cmake_minimum_required(VERSION 3.25)
project(SQLITE3_BUILD)

if(THEROCK_BINARY_DIR AND NOT IS_ABSOLUTE "${SOURCE_DIR}")
  cmake_path(ABSOLUTE_PATH SOURCE_DIR BASE_DIRECTORY "${THEROCK_BINARY_DIR}" NORMALIZE)
endif()
include(CMakeDependentOption)

set(BUILD_SHARED_LIBS ON)
set(INSTALL_SHLIB_DIR "lib")
if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(BUILD_SHARED_LIBS OFF)
  set(INSTALL_SHLIB_DIR "bin")
endif()

find_package(Threads REQUIRED)

add_library(
  rocm_sysdeps_sqlite3
  ${SOURCE_DIR}/sqlite3.c
)

if(NOT WIN32)
    add_custom_command(
    TARGET rocm_sysdeps_sqlite3
    POST_BUILD
    COMMAND
        "${CMAKE_COMMAND}" -E create_symlink librocm_sysdeps_sqlite3.so
        ${CMAKE_CURRENT_BINARY_DIR}/libsqlite3.so
    BYPRODUCTS libsqlite3.so
    )
    target_link_options(rocm_sysdeps_sqlite3 PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/version.lds")
endif()
target_link_libraries(rocm_sysdeps_sqlite3 PRIVATE
  ${CMAKE_DL_LIBS}
  Threads::Threads
)

install(TARGETS rocm_sysdeps_sqlite3)
if(NOT WIN32)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/libsqlite3.so TYPE LIB)
endif()
install(FILES "${SOURCE_DIR}/sqlite3.h" TYPE INCLUDE)
install(FILES "${SOURCE_DIR}/sqlite3ext.h" TYPE INCLUDE)

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/sqlite3-config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/sqlite3-config.cmake
  @ONLY
)

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/sqlite3-config-version.cmake"
  VERSION "${SQLITE3_VERSION}"
  COMPATIBILITY SameMajorVersion
)

install(
  FILES
    "${CMAKE_CURRENT_BINARY_DIR}/sqlite3-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/sqlite3-config-version.cmake"
  DESTINATION lib/cmake/SQLite3
)
