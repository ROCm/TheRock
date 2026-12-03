# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    # When included in TheRock, we download sources and set up the sub-project.
    set(_source_dir "${CMAKE_CURRENT_BINARY_DIR}/source")
    set(_download_stamp "${_source_dir}/download.stamp")

    therock_subproject_fetch(therock-userspace-rcu-sources
      SOURCE_DIR "${_source_dir}"
      # Originally from: https://lttng.org/files/urcu/userspace-rcu-0.14.0.tar.bz2
      URL "https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/userspace-rcu-0.14.0.tar.bz2"
      URL_HASH "SHA256=ca43bf261d4d392cff20dfae440836603bf009fce24fdc9b2697d837a2239d4f"
      TOUCH "${_download_stamp}"
      # Preserve extracted-source timestamps so the build does not spuriously
      # try to re-run autotools.
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )

    therock_cmake_subproject_declare(therock-userspace-rcu
      USE_DIST_AMDGPU_TARGETS
      EXTERNAL_SOURCE_DIR .
      FPRINT_SOURCE_DIR "${_source_dir}"
      FPRINT_FILE_GLOBS "${CMAKE_CURRENT_LIST_DIR}/*"
      BINARY_DIR build
      NO_MERGE_COMPILE_COMMANDS
      BACKGROUND_BUILD
      OUTPUT_ON_FAILURE
      CMAKE_ARGS
        "-DSOURCE_DIR=${_source_dir}"
        "-DPATCHELF=${PATCHELF}"
        "-DPython3_EXECUTABLE=${Python3_EXECUTABLE}"
      INSTALL_DESTINATION
        lib/rocm_sysdeps
      INTERFACE_LINK_DIRS
        lib/rocm_sysdeps/lib
      INTERFACE_INSTALL_RPATH_DIRS
        lib/rocm_sysdeps/lib
      INTERFACE_PKG_CONFIG_DIRS
        lib/rocm_sysdeps/lib/pkgconfig
      INTERFACE_INCLUDE_DIRS
        lib/rocm_sysdeps/include
      EXTRA_DEPENDS
        "${_download_stamp}"
    )
    therock_cmake_subproject_activate(therock-userspace-rcu)

    # userspace-rcu builds eight related flavors; validate the two that
    # lttng-ust links against plus the common base.
    therock_test_validate_shared_lib(
      PATH build/dist/lib/rocm_sysdeps/lib
      LIB_NAMES liburcu.so liburcu-common.so liburcu-bp.so liburcu-cds.so
                liburcu-mb.so liburcu-memb.so liburcu-qsbr.so liburcu-signal.so
    )

    add_test(
      NAME userspace-rcu_header_test
      COMMAND ls "${CMAKE_CURRENT_BINARY_DIR}/build/dist/lib/rocm_sysdeps/include/urcu.h"
    )

    return()
endif()

# Otherwise, this is the sub-project build.
cmake_minimum_required(VERSION 3.25)
project(USERSPACE_RCU_BUILD VERSION "0.14.0")
include(GNUInstallDirs)

include(ProcessorCount)
ProcessorCount(PAR_JOBS)

find_program(ACLOCAL aclocal)
if(NOT ACLOCAL)
  message(FATAL_ERROR "userspace-rcu cannot be reliably built without autotools (on Ubuntu: apt install automake autoconf libtool)")
endif()

if(NOT PATCHELF)
  message(FATAL_ERROR "Missing PATCHELF from super-project")
endif()

add_custom_target(
  build ALL
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  COMMAND
    "${CMAKE_COMMAND}" -E rm -rf -- "${CMAKE_INSTALL_PREFIX}" "${CMAKE_CURRENT_BINARY_DIR}/s"
  COMMAND
    # We patch the sources, so make a fresh writable copy.
    "${CMAKE_COMMAND}" -E copy_directory "${SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/s"
  COMMAND
    # Rename the eight libraries to the rocm_sysdeps_ prefix and install the
    # AMDROCM_SYSDEPS symbol-version script (patches Makefile.am, so autoreconf
    # must run afterwards).
    bash "${CMAKE_CURRENT_SOURCE_DIR}/patch_source.sh" "${CMAKE_CURRENT_BINARY_DIR}/s"
  COMMAND
    # Reconfigure since the available autotools version may differ from the one
    # that produced the shipped configure, and because patch_source.sh edited
    # Makefile.am.
    autoreconf -f -i "${CMAKE_CURRENT_BINARY_DIR}/s"
  COMMAND
    "${CMAKE_COMMAND}" -E env
      # RUNPATH $ORIGIN at link time, as expat and gmp do. Escaping: double $
      # for CMake, then double $ for configure, then escaped single quotes for
      # the linker command line.
      "LDFLAGS=${CMAKE_SHARED_LINKER_FLAGS} -Wl,-rpath=\\'\\$$\\$$ORIGIN\\' -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/../version.lds"
      --
    "${CMAKE_CURRENT_BINARY_DIR}/s/configure"
      --prefix "${CMAKE_INSTALL_PREFIX}"
      --libdir "${CMAKE_INSTALL_PREFIX}/lib"
      --disable-static
  COMMAND
    # The libraries link each other, so libtool would also record the build and
    # staging directories in their RUNPATH (and relink them at install to
    # change it). $ORIGIN is all they need.
    sed -i "s/^hardcode_into_libs=yes/hardcode_into_libs=no/" libtool
  COMMAND
    make -j "${PAR_JOBS}" V=1
  COMMAND
    make install
  COMMAND
    "${CMAKE_COMMAND}" -E env
      "PATCHELF=${PATCHELF}"
      "THEROCK_SOURCE_DIR=${THEROCK_SOURCE_DIR}"
      "Python3_EXECUTABLE=${Python3_EXECUTABLE}" --
    "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/patch_install.py" ${CMAKE_INSTALL_PREFIX}
  COMMAND
    # The license texts, shipped with the binaries (the doc component); after
    # patch_install.py, which drops the rest of the installed documentation.
    "${CMAKE_COMMAND}" -E make_directory "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_DATAROOTDIR}/doc/userspace-rcu"
  COMMAND
    "${CMAKE_COMMAND}" -E copy
      "${SOURCE_DIR}/LICENSE"
      "${SOURCE_DIR}/lgpl-2.1.txt"
      "${SOURCE_DIR}/gpl-2.0.txt"
      "${SOURCE_DIR}/lgpl-relicensing.txt"
      "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_DATAROOTDIR}/doc/userspace-rcu"
)
