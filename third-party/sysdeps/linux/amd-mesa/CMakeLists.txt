# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    # setup submodule project
    set(_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../common/mesa-fork")

    therock_cmake_subproject_declare(therock-amd-mesa
      HARDENING_DEFERRED "amd-mesa (Meson)"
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
        "-DMESON_BUILD=${MESON_BUILD}"
        "-DPython3_EXECUTABLE=${Python3_EXECUTABLE}"
      RUNTIME_DEPS
        therock-elfutils
        therock-libdrm
      INSTALL_DESTINATION
        lib/rocm_sysdeps
      INTERFACE_INCLUDE_DIRS
        lib/rocm_sysdeps/include
      INTERFACE_LINK_DIRS
        lib/rocm_sysdeps/lib
      INTERFACE_INSTALL_RPATH_DIRS
        lib/rocm_sysdeps/lib
      INTERFACE_PKG_CONFIG_DIRS
        lib/rocm_sysdeps/lib/pkgconfig
    )

    therock_cmake_subproject_activate(therock-amd-mesa)

    therock_test_validate_shared_lib(
      PATH build/dist/lib/rocm_sysdeps/lib
      LIB_NAMES
        librocm_sysdeps_gallium_drv_video.so
        librocm_sysdeps_va.so.2
        librocm_sysdeps_va-drm.so.2
        libgallium_drv_video.so
        radeonsi_drv_video.so
        libva.so
        libva-drm.so
    )

    return()
endif()

# Otherwise, this is the sub-project build.
cmake_minimum_required(VERSION 3.25)
project(MESA_BUILD)
if(NOT PATCHELF OR NOT MESON_BUILD)
  message(FATAL_ERROR "Missing PATCHELF or MESON_BUILD from super-project")
endif()

include("${THEROCK_SOURCE_DIR}/cmake/therock_meson_env.cmake")
therock_get_meson_compiler_env(_meson_cc _meson_cxx)

set(PATCH_SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/../patch_source")

# Meson ignores CMAKE_BUILD_TYPE and would otherwise use Mesa's own default
# (debugoptimized, asserts on), so map the super-project build type explicitly.
# b_ndebug follows CMake, which defines NDEBUG for every build type but Debug.
# debug is set explicitly because Meson's minsize enables debug info, while
# CMake's MinSizeRel does not.
string(TOUPPER "${CMAKE_BUILD_TYPE}" _build_type_upper)
if(_build_type_upper STREQUAL "DEBUG")
  set(_meson_buildtype "debug")
  set(_meson_debug "true")
  set(_meson_ndebug "false")
elseif(_build_type_upper STREQUAL "RELWITHDEBINFO")
  set(_meson_buildtype "debugoptimized")
  set(_meson_debug "true")
  set(_meson_ndebug "true")
elseif(_build_type_upper STREQUAL "MINSIZEREL")
  set(_meson_buildtype "minsize")
  set(_meson_debug "false")
  set(_meson_ndebug "true")
elseif(_build_type_upper STREQUAL "RELEASE" OR _build_type_upper STREQUAL "")
  set(_meson_buildtype "release")
  set(_meson_debug "false")
  set(_meson_ndebug "true")
else()
  message(FATAL_ERROR "Unsupported CMAKE_BUILD_TYPE for amd-mesa: ${CMAKE_BUILD_TYPE}")
endif()
message(STATUS "amd-mesa meson buildtype=${_meson_buildtype} debug=${_meson_debug} b_ndebug=${_meson_ndebug}")

add_custom_target(
  meson_build ALL
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  COMMAND
    "${CMAKE_COMMAND}" -E rm -rf -- "${CMAKE_INSTALL_PREFIX}" "${PATCH_SOURCE_DIR}"
  COMMAND
    # We have to patch the sources so make a fresh copy. Use cp -a rather than
    # cmake -E copy_directory so symlinks are preserved instead of dereferenced:
    # mesa ships a dangling symlink that would otherwise abort the copy.
    cp -a "${SOURCE_DIR}" "${PATCH_SOURCE_DIR}"
  COMMAND
    # Step 1: Initial meson setup to download libva-2.22.0 subproject
    # This is required before patching because patch_source.sh modifies files in the libva subproject
    "${CMAKE_COMMAND}" -E env
      "LDFLAGS=-Wl,-rpath='$$ORIGIN'"
      "CC=${_meson_cc}"
      "CXX=${_meson_cxx}"
      --
      "${MESON_BUILD}" setup
        --reconfigure
        --prefix "/"
        "--buildtype=${_meson_buildtype}"
        "-Ddebug=${_meson_debug}"
        "-Db_ndebug=${_meson_ndebug}"
        -Dpkgconfig.relocatable=true
        -Dlibdir=lib
        -Dva-libs-path="/lib"
        -Dallow-fallback-for=libva # NOTE: Use local build of VA library
        -Dforce_fallback_for=libva # NOTE: Enforce local build, if public VA found
        -Dpkg_config_path="${CMAKE_CURRENT_BINARY_DIR}"/../../../libdrm/build/dist/lib/rocm_sysdeps/lib/pkgconfig,"${CMAKE_CURRENT_BINARY_DIR}"/../../../elfutils/build/dist/lib/rocm_sysdeps/lib/pkgconfig
        -Degl=disabled
        -Dgallium-drivers=radeonsi
        -Dgallium-rusticl=false
        -Dgallium-va=enabled
        -Dgbm=disabled
        -Dgles1=disabled
        -Dgles2=disabled
        -Dglvnd=disabled
        -Dglx=disabled
        -Dllvm=disabled
        -Dopengl=false
        -Dvideo-codecs=h264dec,h265dec,av1dec,vp9dec,jpegdec,h264enc,h265enc,av1enc
        -Dvulkan-drivers=
        -Dplatforms=
        -Dlibva:with_glx=no
        -Dlibva:with_wayland=no
        -Dlibva:with_x11=no
        -Dvalgrind=disabled
        -Dspirv-tools=disabled
        -Dzlib=disabled
        -Dzstd=disabled
        -Dshader-cache=disabled
        -Dexpat=disabled
        "${CMAKE_CURRENT_BINARY_DIR}"
        "${PATCH_SOURCE_DIR}"
  COMMAND
    # Step 2: Patch source files including libva driver path configuration
    # Modifies library names and driver search paths for ROCm sysdeps integration
    bash "${CMAKE_CURRENT_SOURCE_DIR}/patch_source.sh" "${PATCH_SOURCE_DIR}"
  COMMAND
    # Step 3: Reconfigure meson to build from patched source
    # This ensures the build system uses the modified source files
    "${CMAKE_COMMAND}" -E env
      "LDFLAGS=-Wl,-rpath='$$ORIGIN'"
      "CC=${_meson_cc}"
      "CXX=${_meson_cxx}"
      --
      "${MESON_BUILD}" setup
        --reconfigure
        --prefix "/"
        "--buildtype=${_meson_buildtype}"
        "-Ddebug=${_meson_debug}"
        "-Db_ndebug=${_meson_ndebug}"
        -Dpkgconfig.relocatable=true
        -Dlibdir=lib
        -Dva-libs-path="/lib"
        -Dallow-fallback-for=libva # NOTE: Use local build of VA library
        -Dforce_fallback_for=libva # NOTE: Enforce local build, if public VA found
        -Dpkg_config_path="${CMAKE_CURRENT_BINARY_DIR}"/../../../libdrm/build/dist/lib/rocm_sysdeps/lib/pkgconfig,"${CMAKE_CURRENT_BINARY_DIR}"/../../../elfutils/build/dist/lib/rocm_sysdeps/lib/pkgconfig
        -Degl=disabled
        -Dgallium-drivers=radeonsi
        -Dgallium-rusticl=false
        -Dgallium-va=enabled
        -Dgbm=disabled
        -Dgles1=disabled
        -Dgles2=disabled
        -Dglvnd=disabled
        -Dglx=disabled
        -Dllvm=disabled
        -Dopengl=false
        -Dvideo-codecs=h264dec,h265dec,av1dec,vp9dec,jpegdec,h264enc,h265enc,av1enc
        -Dvulkan-drivers=
        -Dplatforms=
        -Dlibva:with_glx=no
        -Dlibva:with_wayland=no
        -Dlibva:with_x11=no
        -Dvalgrind=disabled
        -Dspirv-tools=disabled
        -Dzlib=disabled
        -Dzstd=disabled
        -Dshader-cache=disabled
        -Dexpat=disabled
        "${CMAKE_CURRENT_BINARY_DIR}"
        "${PATCH_SOURCE_DIR}"
  COMMAND
    "${MESON_BUILD}" compile --verbose
  COMMAND
    "${CMAKE_COMMAND}" -E env "DESTDIR=${CMAKE_INSTALL_PREFIX}" --
      "${MESON_BUILD}" install
  COMMAND
    "${CMAKE_COMMAND}" -E env
      "PATCHELF=${PATCHELF}"
      "THEROCK_SOURCE_DIR=${THEROCK_SOURCE_DIR}"
      "Python3_EXECUTABLE=${Python3_EXECUTABLE}" --
    "${CMAKE_CURRENT_SOURCE_DIR}/patch_install.sh" ${CMAKE_INSTALL_PREFIX}
)
