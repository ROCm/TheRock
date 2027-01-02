# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Right now we only support OpenBLAS as the host BLAS library.
# This will be extended later, including allowing to use the system BLAS of
# your choice.

# Note that this project is a bit unique in third-party:
#   a. It builds shared on both Linux and Windows. Most of our third-party
#      deps, we build static on Windows and use symbol/soname alterations on
#      Linux to make them cooperate.
#   b. It populates the lib/host-math directory instead of the root. This
#      is a self contained prefix.
#   c. On Windows, it puts runtime files (i.e. DLLs) in the root install bin/
#      directory. On Windows, all of the DLLs go in the same location, and
#      only development files are scoped to lib/host-math.
#   d. It publishes its own cblas package, delegating to the OpenBLAS::OpenBLAS
#      library.

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    # When included in TheRock, we download sources and set up the sub-project.
    set(_source_dir "${CMAKE_CURRENT_BINARY_DIR}/source")
    set(_download_stamp "${_source_dir}/download.stamp")

    therock_subproject_fetch(therock-OpenBLAS-sources
      CMAKE_PROJECT
      SOURCE_DIR "${_source_dir}"
      # Originally mirrored from: https://github.com/OpenMathLib/OpenBLAS/archive/93a2969ea669278b463ce8c73e501ca804ed9f56.tar.gz
      URL https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/OpenBLAS-93a2969.tar.gz
      URL_HASH SHA256=5e7bb74c0a2c83bc1e66cdaa7eb78da396a4baf6a2c8d1cd981ec03cf70f87c3
      PATCH_COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/build_tools/patch_third_party_source.py ${CMAKE_SOURCE_DIR}/patches/third-party/host-blas
      TOUCH "${_download_stamp}"
    )

    # MSVC does not support VLA and AT&T assembly which are required by DYNAMIC_ARCH
    # See: https://github.com/OpenMathLib/OpenBLAS/issues/2826#issuecomment-814170090
    # Multi-arch support on Windows seems to be a problem not limited to MSVC
    # See: https://github.com/OpenMathLib/OpenBLAS/issues/3985
    if(WIN32)
      set(_enable_dynamicArch "OFF")
    else()
      set(_enable_dynamicArch "ON")
    endif()

    # Threading. On Linux, both builds (LP64 and ILP64) use amdclang + libomp
    # (USE_OPENMP=ON). OpenBLAS's default pthreads pool runs beside the
    # OpenMP pool of its callers (e.g. PyTorch's), and with both at one thread
    # per CPU, CPU-side work between BLAS calls slows down 10x or more.
    # OpenMP builds (with libomp or with GCC's libgomp) don't.
    # Windows keeps the default toolchain without OpenMP: there, amdclang +
    # libomp broke the cblas symbol exports of OpenBLAS's ctest programs
    # (found in #2875). OpenBLAS builds ctest and utest whenever CBLAS is on,
    # even with BUILD_TESTING=OFF, which only drops LAPACK's own test suite.
    # The variables hold values only; the keywords stay written out in the
    # declarations below, where build_tools' static consumer-graph parser
    # finds them. Empty on Windows, they pass nothing.
    if(NOT WIN32)
      set(_host_blas_compiler_toolchain amd-llvm)
      # librocm-openblas.so is built with amdclang and USE_OPENMP=ON, so it
      # has a runtime dependency on libomp.so from therock-amd-llvm. Declaring
      # that here propagates therock-amd-llvm's INTERFACE_LINK_DIRS (lib/llvm/lib)
      # transitively to all consumers, providing the correct -rpath-link at
      # their link time so the linker can resolve libomp.so transitively.
      set(_host_blas_runtime_deps amd-llvm)
      # libomp.so (from amdclang) lives in lib/llvm/lib. TheRock's RPATH
      # infrastructure will compute the correct $ORIGIN-relative path from
      # lib/host-math/lib (i.e. $ORIGIN/../../llvm/lib).
      set(_host_blas_rpath_dirs "lib/llvm/lib")
      set(_host_blas_openmp_cmake_args -DUSE_OPENMP=ON -DNOFORTRAN=1)
    else()
      set(_host_blas_compiler_toolchain)
      set(_host_blas_runtime_deps)
      set(_host_blas_rpath_dirs)
      set(_host_blas_openmp_cmake_args)
    endif()

    ##############################################################################
    # LP64 OpenBLAS
    ##############################################################################
    set(_host_blas_subproject_names)
    therock_cmake_subproject_declare(therock-host-blas
      USE_DIST_AMDGPU_TARGETS
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/host-blas"
      BACKGROUND_BUILD
      EXCLUDE_FROM_ALL
      NO_MERGE_COMPILE_COMMANDS
      OUTPUT_ON_FAILURE
      EXTERNAL_SOURCE_DIR .
      INTERFACE_LINK_DIRS "lib/host-math/lib"
      # RPATH logic needs to know that executables/libs for this project are in
      # a non-default location.
      INSTALL_RPATH_EXECUTABLE_DIR "lib/host-math/bin"
      INSTALL_RPATH_LIBRARY_DIR "lib/host-math/lib"
      INTERFACE_INSTALL_RPATH_DIRS "lib/host-math/lib"
      INSTALL_RPATH_DIRS ${_host_blas_rpath_dirs}
      CMAKE_ARGS
        "-DSOURCE_DIR=${_source_dir}"
        -DBUILD_SHARED_LIBS=ON
        -DC_LAPACK=ON
        # Use OpenBLAS's own suppression of unused/uninitialized C warnings.
        -DQUIET_MAKE=ON
        # https://github.com/OpenMathLib/OpenBLAS?tab=readme-ov-file#x86x86-64
        # Picking HASWELL as a baseline that supports modern AMD and Intel CPUs
        -DTARGET=HASWELL
        -DDYNAMIC_ARCH=${_enable_dynamicArch}
        -DBUILD_TESTING=OFF
        ${_host_blas_openmp_cmake_args}
      COMPILER_TOOLCHAIN ${_host_blas_compiler_toolchain}
      RUNTIME_DEPS ${_host_blas_runtime_deps}
      EXTRA_DEPENDS
        "${_download_stamp}"
    )
    therock_cmake_subproject_provide_package(therock-host-blas OpenBLAS lib/host-math/lib/cmake/OpenBLAS)
    therock_cmake_subproject_provide_package(therock-host-blas cblas lib/host-math/lib/cmake/OpenBLAS)
    therock_cmake_subproject_activate(therock-host-blas)

    therock_test_validate_shared_lib(
      PATH host-blas/dist/lib/host-math/lib
      LIB_NAMES librocm-openblas.so
    )
    if(NOT WIN32 AND NOT THEROCK_SANITIZER)
      add_test(
        NAME therock-host-blas-concurrent-callers
        COMMAND
          "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/check_concurrent_callers.py"
            "${CMAKE_CURRENT_BINARY_DIR}/host-blas/dist/lib/host-math/lib/librocm-openblas.so"
      )
    endif()

    list(APPEND _host_blas_subproject_names therock-host-blas)

    ##############################################################################
    # ILP64 OpenBLAS
    ##############################################################################
    therock_cmake_subproject_declare(therock-host-blas64
      USE_DIST_AMDGPU_TARGETS
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/host-blas64"
      BACKGROUND_BUILD
      EXCLUDE_FROM_ALL
      NO_MERGE_COMPILE_COMMANDS
      OUTPUT_ON_FAILURE
      EXTERNAL_SOURCE_DIR .
      INTERFACE_LINK_DIRS "lib/host-math/lib"
      # RPATH logic needs to know that executables/libs for this project are in
      # a non-default location.
      INSTALL_RPATH_EXECUTABLE_DIR "lib/host-math/bin"
      INSTALL_RPATH_LIBRARY_DIR "lib/host-math/lib"
      INTERFACE_INSTALL_RPATH_DIRS "lib/host-math/lib"
      INSTALL_RPATH_DIRS ${_host_blas_rpath_dirs}
      CMAKE_ARGS
        "-DSOURCE_DIR=${_source_dir}"
        -DBUILD_SHARED_LIBS=ON
        -DC_LAPACK=ON
        # Use OpenBLAS's own suppression of unused/uninitialized C warnings.
        -DQUIET_MAKE=ON
        # https://github.com/OpenMathLib/OpenBLAS?tab=readme-ov-file#x86x86-64
        # Picking HASWELL as a baseline that supports modern AMD and Intel CPUs
        -DTARGET=HASWELL
        -DDYNAMIC_ARCH=${_enable_dynamicArch}
        -DBUILD_TESTING=OFF
        -DINTERFACE64=1
        ${_host_blas_openmp_cmake_args}
      COMPILER_TOOLCHAIN ${_host_blas_compiler_toolchain}
      RUNTIME_DEPS ${_host_blas_runtime_deps}
      EXTRA_DEPENDS
        "${_download_stamp}"
    )
    therock_cmake_subproject_provide_package(therock-host-blas64 OpenBLAS64 lib/host-math/lib/cmake/OpenBLAS64)
    therock_cmake_subproject_provide_package(therock-host-blas64 cblas64 lib/host-math/lib/cmake/OpenBLAS64)
    therock_cmake_subproject_activate(therock-host-blas64)

    therock_test_validate_shared_lib(
      PATH host-blas64/dist/lib/host-math/lib
      LIB_NAMES librocm-openblas64.so
    )
    if(NOT WIN32 AND NOT THEROCK_SANITIZER)
      add_test(
        NAME therock-host-blas64-concurrent-callers
        COMMAND
          "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/check_concurrent_callers.py"
            "${CMAKE_CURRENT_BINARY_DIR}/host-blas64/dist/lib/host-math/lib/librocm-openblas64.so"
      )
    endif()

    list(APPEND _host_blas_subproject_names therock-host-blas64)

    therock_provide_artifact(host-blas
      DESCRIPTOR artifact-host-OpenBLAS.toml
      TARGET_NEUTRAL
      COMPONENTS
        dbg
        dev
        doc
        lib
        run
      SUBPROJECT_DEPS ${_host_blas_subproject_names}
    )
    return()
endif()

# Otherwise, this is the sub-project build.
cmake_minimum_required(VERSION 3.25)
project(OpenBLAS_BUILD)

if(INTERFACE64)
  set(_SUFFIX64 64)
  set(_SUFFIX64_UNDERSCORE _64)
endif()

# Note that we install to the top-level but want our development assets and Posix
# runfiles to install to lib/host-math. Since we are building shared, on Windows,
# we want the DLL to go to the root bin/ dir so that it can be dynamically
# loaded by ROCm binaries. This is a bit of an abuse.
if(WIN32)
  set(CMAKE_INSTALL_BINDIR "bin")
else()
  set(CMAKE_INSTALL_BINDIR "lib/host-math/bin")
endif()
set(CMAKE_INSTALL_LIBDIR "lib/host-math/lib")
set(CMAKE_INSTALL_INCLUDEDIR "lib/host-math/include")

add_subdirectory(${SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/build-openblas)

# Alterations.
# We would like this to be a library scoped to ROCm, so give it a custom
# name.
# TODO: Also set Linux symbol versioning flags.
set_target_properties(openblas${_SUFFIX64_UNDERSCORE}_shared PROPERTIES
  # Private SONAME/DLL name.
  OUTPUT_NAME rocm-openblas${_SUFFIX64}
  # Install location in the library is hard-coded to include in the install root.
  INTERFACE_INCLUDE_DIRECTORIES $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/openblas${_SUFFIX64}>
)

# With USE_OPENMP, OpenBLAS links OpenMP::OpenMP_C publicly: that target carries
# -fopenmp and libomp for OpenBLAS's own sources and test programs. Its installed
# OpenBLASTargets.cmake would then name OpenMP::OpenMP_C too, a target that only a
# project that finds OpenMP itself has. The library already lists libomp as a
# NEEDED entry, so keep the target for this build only and leave it out of the
# installed package.
if(USE_OPENMP)
  foreach(_openblas_target
      openblas${_SUFFIX64_UNDERSCORE}_shared openblas${_SUFFIX64_UNDERSCORE}_static)
    if(NOT TARGET ${_openblas_target})
      continue()
    endif()
    get_target_property(_openblas_iface ${_openblas_target} INTERFACE_LINK_LIBRARIES)
    if(NOT _openblas_iface)
      continue()
    endif()
    set(_openblas_iface_new)
    foreach(_lib IN LISTS _openblas_iface)
      if(_lib MATCHES "^OpenMP::OpenMP_(C|Fortran)$")
        list(APPEND _openblas_iface_new "$<BUILD_INTERFACE:${_lib}>")
      else()
        list(APPEND _openblas_iface_new "${_lib}")
      endif()
    endforeach()
    set_target_properties(${_openblas_target} PROPERTIES
      INTERFACE_LINK_LIBRARIES "${_openblas_iface_new}")
  endforeach()
endif()

# Some of the test targets do not build with an altered library name on
# Windows. Just uniformly exclude them from the build.
set_target_properties(openblas_utest PROPERTIES EXCLUDE_FROM_ALL TRUE)
set_target_properties(openblas_utest_ext PROPERTIES EXCLUDE_FROM_ALL TRUE)

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cblas-config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/cblas${_SUFFIX64}-config.cmake
  @ONLY
)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/cblas${_SUFFIX64}-config.cmake" DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/OpenBLAS${_SUFFIX64})
