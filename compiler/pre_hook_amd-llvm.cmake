# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# TheRock-only overrides for amd-llvm.
#
# clang/cmake/caches/ROCm.cmake is the base ROCm LLVM configuration: projects,
# runtimes, targets, the tool allow-list, Clang defaults, and the install
# distributions. A direct -C ROCm.cmake build uses this file alone.
#
# clang/cmake/caches/TheRock.cmake is what this superbuild passes to -C. It
# includes ROCm.cmake, then adds TheRock source paths (device-libs, SPIR-V,
# sqtt), the distribution components for those projects, and settings that
# come from a THEROCK_* option or from how TheRock packages the install.
#
# Do not FORCE cache-owned options here. This hook runs after -C, and FORCE
# replaces the value the cache set.
#
# Note that in LLVM "BUILD_SHARED_LIBS" enables an unsupported development mode.
# The flag you want for a shared library build is LLVM_BUILD_LLVM_DYLIB (set by
# the cache).
set(BUILD_SHARED_LIBS OFF)

if(NOT WIN32)
  # The compiler cache disables these objects because stock artifacts omit them.
  # FlyDSL needs them, and artifact-amd-llvm.toml includes them in this SDK.
  set(MLIR_INSTALL_AGGREGATE_OBJECTS ON CACHE BOOL "Install MLIR aggregate object libraries for FlyDSL" FORCE)

  # Dev exports reference MLIR, and Flang links libMLIR. The compiler
  # distribution loads before dev and is staged without dev.
  get_property(_mlir_fortran_components CACHE LLVM_fortran_DISTRIBUTION_COMPONENTS PROPERTY VALUE)
  list(REMOVE_ITEM _mlir_fortran_components MLIR)
  set_property(CACHE LLVM_fortran_DISTRIBUTION_COMPONENTS PROPERTY VALUE "${_mlir_fortran_components}")
  unset(_mlir_fortran_components)

  get_property(_mlir_compiler_components CACHE LLVM_compiler_DISTRIBUTION_COMPONENTS PROPERTY VALUE)
  list(APPEND _mlir_compiler_components MLIR mlir-compiler-cmake-exports)
  list(REMOVE_DUPLICATES _mlir_compiler_components)
  set_property(CACHE LLVM_compiler_DISTRIBUTION_COMPONENTS PROPERTY VALUE "${_mlir_compiler_components}")
  unset(_mlir_compiler_components)

  # The compiler cache initializes these lists before the hook. Avoid
  # duplicating components when CMake reconfigures the same build tree.
  get_property(_mlir_dev_components CACHE LLVM_dev_DISTRIBUTION_COMPONENTS PROPERTY VALUE)
  if(MLIR_ENABLE_BINDINGS_PYTHON)
    list(APPEND _mlir_dev_components MLIRPythonModules mlir-python-sources)
  endif()
  list(REMOVE_DUPLICATES _mlir_dev_components)
  set_property(CACHE LLVM_dev_DISTRIBUTION_COMPONENTS PROPERTY VALUE "${_mlir_dev_components}")
  unset(_mlir_dev_components)

  # Hosts whose C long double is already IEEE-754 binary128 (ppc64le,
  # riscv64, aarch64) do not need libquadmath: flang-rt folds the F128 entry points
  # into libflang_rt.runtime instead of building libflang_rt.quadmath.
  #
  # This must be a typed cache entry, not a normal variable.
  # flang/cmake/modules/FlangCommon.cmake declares the variable with
  # set(... CACHE STRING) and LLVM sets cmake_minimum_required(3.20), so
  # CMP0126 is OLD there and that call would discard a normal variable of
  # the same name, leaving the flang driver and the flang-rt runtimes build
  # with different values. An existing typed cache entry makes the
  # FlangCommon.cmake declaration a no-op, so this selection is
  # authoritative for both.
  #
  # Kept here (not only in ROCm.cmake) so FORCE wins before flang configures,
  # including for riscv64 which the cache file may not yet special-case.
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "ppc64le|riscv64|aarch64|arm64")
    set(FLANG_RUNTIME_F128_MATH_LIB "" CACHE STRING "Library implementing REAL(16) math for flang-rt" FORCE)
  else()
    set(FLANG_RUNTIME_F128_MATH_LIB "libquadmath" CACHE STRING "Library implementing REAL(16) math for flang-rt" FORCE)
  endif()

  # TODO: Enable when HWLOC dependency is figured out.
  # set(LIBOMP_USE_HWLOC ON)
endif()

# TODO2: This mechanism has races in certain situations, failing to create a
# symlink. Revisit once devicemanager code is made more robust.
# TODO: Arrange for the devicelibs to be installed to the clange resource dir
# by default. This corresponds to the layout for ROCM>=7. However, not all
# code (specifically the AMDDeviceLibs.cmake file) has adapted to the new
# location, so we have to also make them available at amdgcn. There are cache
# options to manage this transition but they require knowing the clange resource
# dir. In order to avoid drift, we just fixate that too. This can all be
# removed in a future version.
# set(CLANG_RESOURCE_DIR "../lib/clang/${LLVM_VERSION_MAJOR}" CACHE STRING "Resource dir" FORCE)
# set(ROCM_DEVICE_LIBS_BITCODE_INSTALL_LOC_NEW "lib/clang/${LLVM_VERSION_MAJOR}/amdgcn" CACHE STRING "New devicelibs loc" FORCE)
# set(ROCM_DEVICE_LIBS_BITCODE_INSTALL_LOC_OLD "amdgcn" CACHE STRING "Old devicelibs loc" FORCE)

# Keep CTest/BUILD_TESTING aligned with TheRock's LLVM test toggle. The cache
# uses LLVM_INCLUDE_TESTS (passed from compiler/CMakeLists.txt) for tool/test
# policy; this covers subprojects that still key off BUILD_TESTING.
if(THEROCK_BUILD_LLVM_TESTS)
  set(BUILD_TESTING ON CACHE BOOL "Enable building LLVM tests" FORCE)
else()
  set(BUILD_TESTING OFF CACHE BOOL "DISABLE BUILDING TESTS IN SUBPROJECTS" FORCE)
endif()
