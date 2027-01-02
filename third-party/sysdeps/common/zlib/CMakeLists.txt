# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    # When included in TheRock, we download sources and set up the sub-project.
    set(_source_dir "${CMAKE_CURRENT_BINARY_DIR}/source")
    set(_download_stamp "${_source_dir}/download.stamp")

    therock_subproject_fetch(therock-zlib-sources
      SOURCE_DIR "${_source_dir}"
      # Originally mirrored from: "https://www.zlib.net/zlib-1.3.2.tar.gz"
      URL "https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/zlib-1.3.2.tar.gz"
      URL_HASH "SHA256=bb329a0a2cd0274d05519d61c667c062e06990d72e125ee2dfa8de64f0119d16"
      TOUCH "${_download_stamp}"
    )

    therock_cmake_subproject_declare(therock-zlib
      USE_DIST_AMDGPU_TARGETS
      EXTERNAL_SOURCE_DIR .
      FPRINT_SOURCE_DIR "${_source_dir}"
      FPRINT_FILE_GLOBS
        "${CMAKE_CURRENT_LIST_DIR}/*"
        ${THEROCK_INSTALL_WINDOWS_DLLS_SCRIPT}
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
      EXTRA_DEPENDS
        "${_download_stamp}"
        ${THEROCK_INSTALL_WINDOWS_DLLS_SCRIPT}
    )
    therock_cmake_subproject_provide_package(therock-zlib ZLIB lib/rocm_sysdeps/lib/cmake/ZLIB)
    therock_cmake_subproject_activate(therock-zlib)

    # On Linux zlib is a static archive with hidden symbols (see below). The
    # sysdeps-zlib-private test in third-party/sysdeps/linux checks it, together
    # with the shared sysdeps that link it.
    return()
endif()

# Otherwise, this is the sub-project build.
cmake_minimum_required(VERSION 3.25)
project(
  ZLIB_BUILD
  VERSION 1.3.2
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT PATCHELF)
  message(FATAL_ERROR "Missing PATCHELF from super-project")
endif()

# Apply patch source only on Linux
set(patch_source_commands)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND patch_source_commands   COMMAND
    bash "${CMAKE_CURRENT_SOURCE_DIR}/patch_source.sh" "${CMAKE_CURRENT_BINARY_DIR}/s")
endif()

# On Linux build only the static library, with hidden symbols (see
# zlib_include.cmake), so each consumer links a private copy. A shared
# librocm_sysdeps_z exported the zlib API under default-version names, and
# other libraries' unversioned zlib references (gzgets, gzclose, ...) bound to
# it while their versioned ones (gzopen64@ZLIB_1.2.3.3) bound to the system
# zlib, mixing two zlib builds on one gzFile; see
# https://github.com/ROCm/TheRock/issues/10488.
set(linux_static_args)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND linux_static_args -DZLIB_BUILD_SHARED=OFF)
endif()

# Driver builds link zlib into comgr, which uses the static MSVC runtime.
set(driver_msvc_runtime_args)
if(WIN32 AND THEROCK_FLAG_WINDOWS_DRIVER_BUILD)
  list(APPEND driver_msvc_runtime_args
    -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
    -DCMAKE_POLICY_DEFAULT_CMP0091=NEW
  )
endif()

# zlib provides a CMakeLists.txt, however, we have to do some post-processing
# of the libraries in order to prepare them for our use, so we invoke it as
# a sub-build. We do this uniformly across all platforms because it is easier
# to have common code paths. We write directly into the install prefix at
# build time since this build is only ever used in a one shot way.
set(POST_INSTALL_COMMANDS)
if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
  # The DLL installs under this sub-project's private prefix, where the Windows
  # loader will not look for it.  Copy it to the stage's bin/ as well.
  set(POST_INSTALL_COMMANDS
    COMMAND
      "${CMAKE_COMMAND}"
        "-DPREFIX=${CMAKE_INSTALL_PREFIX}"
        "-DSTAGE_DIR=${THEROCK_STAGE_INSTALL_ROOT}"
        -P "${THEROCK_SOURCE_DIR}/cmake/therock_install_windows_dlls.cmake"
  )
endif()

add_custom_target(
  build ALL
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  COMMAND
    "${CMAKE_COMMAND}" -E rm -rf -- "${CMAKE_INSTALL_PREFIX}" "${CMAKE_CURRENT_BINARY_DIR}/s"
  COMMAND
    "${CMAKE_COMMAND}" -E copy_directory "${SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/s"
  COMMAND
    ${patch_source_commands}
  COMMAND
    "${CMAKE_COMMAND}"
      "-G${CMAKE_GENERATOR}"
      "-S${CMAKE_CURRENT_BINARY_DIR}/s"
      "-B${CMAKE_CURRENT_BINARY_DIR}/b"
      "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=${CMAKE_CURRENT_SOURCE_DIR}/zlib_include.cmake"
      "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
      "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
      "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
      "-DTHEROCK_SOURCE_DIR=${THEROCK_SOURCE_DIR}"
      "-DTHEROCK_HARDENING_POLICY=${THEROCK_HARDENING_POLICY}"
      "-DTHEROCK_HARDENING_EXCLUDED=${THEROCK_HARDENING_EXCLUDED}"
      # Do not forward THEROCK_SANITIZER until this nested build also receives
      # the sanitizer compile and link options from its wrapper.
      -DTHEROCK_COMPILER_HARDENING_PROJECT_INCLUDE=ON
      "-DCMAKE_PROJECT_INCLUDE=${THEROCK_SOURCE_DIR}/cmake/therock_compiler_hardening.cmake"
      # Force lib/ to match the hardcoded paths throughout this file.
      -DCMAKE_INSTALL_LIBDIR=lib
      # On Linux build only the static library (see linux_static_args above).
      ${linux_static_args}
      # On Windows build both the static library, for the MSVC-ABI consumers,
      # and a shared library (DLL).  rocgdb is built with mingw gcc, which
      # cannot link the clang/MSVC-ABI static lib (it references MSVC /GS
      # __security_cookie symbols mingw does not provide), so it links the DLL's
      # import lib instead.  zlib's ZLIB_BUILD_SHARED / ZLIB_BUILD_STATIC are
      # independent (both default ON), so leaving both on keeps the static lib
      # available to the MSVC-ABI consumers.  The DLL is given a private name in
      # zlib_include.cmake.
      ${driver_msvc_runtime_args}
      # zlib 1.3.2 dropped SKIP_INSTALL_FILES, so it always installs its own
      # zlib.pc. patch_install.py removes it; we install our own below.

  COMMAND
    "${CMAKE_COMMAND}" --build "${CMAKE_CURRENT_BINARY_DIR}/b"
  COMMAND
    "${CMAKE_COMMAND}" --install "${CMAKE_CURRENT_BINARY_DIR}/b"
  COMMAND
    "${CMAKE_COMMAND}" -E env
      "PATCHELF=${PATCHELF}"
      "THEROCK_SOURCE_DIR=${THEROCK_SOURCE_DIR}" --
    "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/patch_install.py" ${CMAKE_INSTALL_PREFIX}
  ${POST_INSTALL_COMMANDS}
)


# Output cmake and pkgconfig files. Note that the library names are different
# on windows vs linux.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(ZLIB_TYPE "STATIC")
  set(ZLIB_IMPORTED_LOCATION "lib/librocm_sysdeps_z.a")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Windows")
  set(ZLIB_TYPE "STATIC")
  # zlib 1.3.2 appends suffix "s" to the static lib name on Windows.
  set(ZLIB_IMPORTED_LOCATION "lib/zs.lib")
else()
  message(FATAL_ERROR "Unrecognized system type")
endif()

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/zlib-config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/zlib-config.cmake
  @ONLY
)
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/zlib.pc.in
  ${CMAKE_CURRENT_BINARY_DIR}/zlib.pc
  @ONLY
)

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/zlib-config-version.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMajorVersion
)

install(
  FILES
    "${CMAKE_CURRENT_BINARY_DIR}/zlib-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/zlib-config-version.cmake"
  DESTINATION lib/cmake/ZLIB
)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/zlib.pc" DESTINATION lib/pkgconfig)
