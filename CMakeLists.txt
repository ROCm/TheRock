# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if ("${CMAKE_SOURCE_DIR}" STREQUAL "${CMAKE_BINARY_DIR}")
    message(FATAL_ERROR "In-source builds are not allowed. Please create a separate build directory.")
endif()

cmake_minimum_required(VERSION 3.25)  # Also update in alternative_os_setup.md

# Set the default build type to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

project(THEROCK)

cmake_policy(SET CMP0135 NEW)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CMakeDependentOption)
include(ExternalProject)
include(therock_globals)
include(therock_default_targets)
include(therock_detect_python_versions)
include(therock_amdgpu_targets)
include(therock_artifacts)
include(therock_compiler_config)
include(therock_external_source)
include(therock_features)
include(therock_sanitizers)
include(therock_subproject)
include(therock_job_pools)
include(therock_msys2)
include(therock_autotools)
include(therock_testing)

################################################################################
# Python is used throughout the build. Ensure it is initialized early.
################################################################################

find_package(Python3 3.9 COMPONENTS Interpreter REQUIRED)

################################################################################
# Generate build topology targets
################################################################################
# Track BUILD_TOPOLOGY.toml and related files for changes to trigger reconfigure
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/BUILD_TOPOLOGY.toml"
  "${CMAKE_CURRENT_SOURCE_DIR}/BRANCH_CONFIG.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/build_tools/topology_to_cmake.py"
  "${CMAKE_CURRENT_SOURCE_DIR}/build_tools/_therock_utils/build_topology.py"
  "${CMAKE_CURRENT_SOURCE_DIR}/build_tools/_therock_utils/branch_config.py"
)

block(SCOPE_FOR VARIABLES)
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cmake")
  execute_process(
    COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/build_tools/topology_to_cmake.py"
      "--topology" "${CMAKE_CURRENT_SOURCE_DIR}/BUILD_TOPOLOGY.toml"
      "--branch-config" "${CMAKE_CURRENT_SOURCE_DIR}/BRANCH_CONFIG.json"
      "--output" "${CMAKE_CURRENT_BINARY_DIR}/cmake/therock_topology.cmake"
      "--branch-config-output" "${CMAKE_CURRENT_BINARY_DIR}/cmake/therock_branch_config.cmake"
    OUTPUT_VARIABLE _topology_output
    COMMAND_ERROR_IS_FATAL ANY  # Fail on any error
  )
  message(STATUS "Generated build topology targets from BUILD_TOPOLOGY.toml")
endblock()

include("${CMAKE_CURRENT_SOURCE_DIR}/FLAGS.cmake")

################################################################################
# Notices
# If there are ongoing issues for specific configurations log them here.
################################################################################

#   message(WARNING
#     "*************************************************\n"
#     ".."
#     " The last known good commit on {Windows,Linux} is"
#     " https://github.com/ROCm/TheRock/commit/{HASH}"
#     " See https://github.com/ROCm/TheRock/issues/{ISSUE} for details.\n"
#     "*************************************************")

################################################################################
# Testing Setup
# Does normal CMake setup so that BUILD_TESTING functions as a master control
# switch. Then we set THEROCK_BUILD_TESTING if not explicitly set by the user
# based on the advice here:
#   https://cliutils.gitlab.io/modern-cmake/chapters/testing.html
# THEROCK_BUILD_TESTING is used to condition inclusion of testing binaries, etc.
################################################################################

if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
  include(CTest)
endif()
if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME AND NOT DEFINED THEROCK_BUILD_TESTING)
  set(THEROCK_BUILD_TESTING ${BUILD_TESTING})
endif()
# Defined without tests too, where it builds nothing, so CI can always build it.
therock_add_convenience_target(build-tests)
if(THEROCK_BUILD_TESTING)
  message(STATUS "Enabling building tests")
endif()

################################################################################
# Options
################################################################################
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(THEROCK_BACKGROUND_BUILD_JOBS "0" CACHE STRING "Number of jobs to reserve for projects marked for background building (empty=auto or a number)")

set(THEROCK_PACKAGE_VERSION "git" CACHE STRING "Sets the package version string")
# Disable compatibility symlinks created in default ROCM cmake project wide
set(ROCM_SYMLINK_LIBS OFF)

option(THEROCK_BUNDLE_SYSDEPS "Builds bundled system deps for portable builds into lib/rocm_sysdeps" ON)

# TODO: Set default to true for Linux branch after necessary changes land
cmake_dependent_option(THEROCK_ENABLE_MPI
  "Enables building components with Message Passing Interface (MPI) support"
  OFF "NOT WIN32" OFF)

option(THEROCK_BUILD_LLVM_TOOLS "Enables building all LLVM tools (not just minimum required)" OFF)
option(THEROCK_BUILD_LLVM_TESTS "Enables building LLVM LIT tests" OFF)
option(THEROCK_USE_NEW_HOSTCALL_IMPL "Use the new phase/occupancy-based hostcall implementation in device-libs and clr" OFF)
set(THEROCK_COMGR_DLL_NAME "" CACHE STRING "Override the Comgr DLL name for the comgr build and CLR load (e.g. amd_comgr_opencl.dll); empty = component default")

set(THEROCK_SANITIZER "" CACHE STRING "Enable project wide sanitizer build ('ASAN' for host+device, 'HOST_ASAN' for host-only)")

# Options to control the concurrency for building LLVM.
set(FLANG_PARALLEL_COMPILE_JOBS "" CACHE STRING "Limit parallel compile jobs for Flang (reduces memory usage on systems with many cores)")
set(LLVM_PARALLEL_COMPILE_JOBS "" CACHE STRING
  "Limit parallel compile jobs for LLVM (reduces memory usage on systems with many cores)")
set(LLVM_PARALLEL_LINK_JOBS "" CACHE STRING "Limit parallel link jobs for LLVM (reduces memory usage on systems with many cores)")

# List of python executables to use for multi-version python builds
set(THEROCK_DIST_PYTHON_EXECUTABLES "" CACHE STRING "Build for multiple python versions in supported projects (default to Python3_EXECUTABLE if empty)")

# List of python executables to use for building software that needs to embed
# python (i.e. rocgdb). If this is empty then those components may build without
# embedded python features. For production release, this is often different
# from THEROCK_DIST_PYTHON_EXECUTABLES because the former is built without
# libpython shared library support (because that is the safest way to build
# extensions).
set(THEROCK_SHARED_PYTHON_EXECUTABLES "" CACHE STRING "Build subprojects for embedded python variants (defaults to Python3_EXECUTABLE iff it was built shared)")

# Source settings.
# Use the rocm-libraries superrepo tracked in TheRock's `.gitmodules` or
# allow to specify an alternative source location.
set(THEROCK_ROCM_LIBRARIES_SOURCE_DIR_DEFAULT "${THEROCK_SOURCE_DIR}/rocm-libraries")
set(THEROCK_ROCM_LIBRARIES_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR_DEFAULT}" CACHE STRING "Path to rocm-libraries superrepo")
cmake_path(ABSOLUTE_PATH THEROCK_ROCM_LIBRARIES_SOURCE_DIR NORMALIZE)

set(THEROCK_ROCM_SYSTEMS_SOURCE_DIR_DEFAULT "${THEROCK_SOURCE_DIR}/rocm-systems")
set(THEROCK_ROCM_SYSTEMS_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR_DEFAULT}" CACHE STRING "Path to rocm-systems superrepo")
cmake_path(ABSOLUTE_PATH THEROCK_ROCM_SYSTEMS_SOURCE_DIR NORMALIZE)

# Allow specifying alternative source locations for ROCgdb, amd-dbgapi
# and rocr-debug-agent (including its tests).
therock_enable_external_source("rocgdb" "${THEROCK_SOURCE_DIR}/debug-tools/rocgdb/source" OFF)
therock_enable_external_source("amd-dbgapi" "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocdbgapi" OFF)
therock_enable_external_source("rocr-debug-agent" "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-debug-agent" OFF)

# Overall build settings.
option(THEROCK_VERBOSE "Enables verbose CMake statuses" OFF)
set(THEROCK_DEV_PROJECTS "" CACHE STRING "Semicolon-separated list of subprojects that opt in to source globbing even when otherwise skipped (e.g. amd-llvm).")

# Initialize the install directory.
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX "${THEROCK_SOURCE_DIR}/install" CACHE PATH "" FORCE)
  message(STATUS "Defaulted CMAKE_INSTALL_PREFIX to ${CMAKE_INSTALL_PREFIX}")
endif()

block(PROPAGATE ROCM_MAJOR_VERSION ROCM_MINOR_VERSION ROCM_PATCH_VERSION)
  file(READ ${CMAKE_CURRENT_SOURCE_DIR}/version.json VERSION_JSON_STRING)
  string(JSON VERSION_STRING GET ${VERSION_JSON_STRING} rocm-version)
  string(REGEX MATCH "^([0-9]+)\\.([0-9]+)\\.([0-9]+)" ROCM_VERSION ${VERSION_STRING})
  if(ROCM_VERSION)
    set(ROCM_MAJOR_VERSION ${CMAKE_MATCH_1})
    set(ROCM_MINOR_VERSION ${CMAKE_MATCH_2})
    set(ROCM_PATCH_VERSION ${CMAKE_MATCH_3})
    message(STATUS "ROCm version: ${ROCM_MAJOR_VERSION}.${ROCM_MINOR_VERSION}.${ROCM_PATCH_VERSION}")
  else()
    message(FATAL_ERROR "Failed to determine ROCm version.")
  endif()
endblock()

################################################################################
# Feature flags
# Project wide flags for controlling the build system.
################################################################################

# Flag: -DTHEROCK_FLAG_INCLUDE_PROFILER=OFF
# Note that the profiler is an integral part of the system and disabling it is not
# fully supported. However, in early bringup, it can be useful to disable building
# it, even though that may cause problems in other libraries.
# On some platforms (WIN32 presently), the profiler is always disabled.
cmake_dependent_option(
  THEROCK_FLAG_INCLUDE_PROFILER
  "Allows the profiler to be manually disabled by setting to OFF"
  ON "NOT WIN32" OFF)


################################################################################
# Debug Options
################################################################################

option(THEROCK_SPLIT_DEBUG_INFO "Enables splitting of debug info into dbg artifacts (and strips primary packages)" OFF)
option(THEROCK_MINIMAL_DEBUG_INFO "Enables compiler-specific flags for minimal debug symbols suitable for shipping in packages" OFF)
option(THEROCK_COMPILER_RT_DEBUG "Enables compiler-rt debug build" OFF)
option(THEROCK_QUIET_INSTALL "Enable quiet install logging (install logs only go to the logfile)" ON)
option(THEROCK_USE_SAFE_DEPENDENCY_PROVIDER "Enable the safe dependency provider, performing strict package checks" ON)

################################################################################
# Coverage Options
# -D<PROJECT>_ENABLE_COVERAGE is passed unchanged to the subproject whose
# upper-cased name is <PROJECT> (see therock_cmake_subproject_activate()). The
# group options below set it for every subproject in that group's list. An
# explicit -D<PROJECT>_ENABLE_COVERAGE=OFF still wins.
################################################################################

option(THEROCK_COVERAGE_ROCM_LIBRARIES_ALL
  "Enable coverage instrumentation for all rocm-libraries projects" OFF)
option(THEROCK_COVERAGE_ROCM_SYSTEMS_ALL
  "Enable coverage instrumentation for all rocm-systems projects" OFF)
option(THEROCK_COVERAGE_ALL
  "Enable coverage instrumentation for all coverage-enabled projects" OFF)

# Each listed subproject must implement <PROJECT>_ENABLE_COVERAGE with LLVM
# source-based coverage. hipBLASLt and hipTensor are left out until their
# instrumented builds link. Test subprojects built from a library's source read
# the library's option, so they are not listed either. See
# docs/development/code_coverage.md.
set(THEROCK_COVERAGE_ROCM_LIBRARIES_PROJECTS
  rocRAND hipRAND
  hipCCL rocPRIM hipCUB rocThrust
  rocFFT hipFFT
  rocBLAS hipBLAS
  rocSPARSE hipSPARSELt
  rocSOLVER hipSOLVER
  rocWMMA
  hipDNN
)
set(THEROCK_COVERAGE_ROCM_SYSTEMS_PROJECTS
  rccl
  rocshmem
)

set(_therock_coverage_selected "")
if(THEROCK_COVERAGE_ALL OR THEROCK_COVERAGE_ROCM_LIBRARIES_ALL)
  list(APPEND _therock_coverage_selected ${THEROCK_COVERAGE_ROCM_LIBRARIES_PROJECTS})
endif()
if(THEROCK_COVERAGE_ALL OR THEROCK_COVERAGE_ROCM_SYSTEMS_ALL)
  list(APPEND _therock_coverage_selected ${THEROCK_COVERAGE_ROCM_SYSTEMS_PROJECTS})
endif()

foreach(_proj IN LISTS _therock_coverage_selected)
  string(TOUPPER "${_proj}" _proj_upper)
  # Respect an explicit -D<PROJECT>_ENABLE_COVERAGE=OFF from the command line.
  if(NOT DEFINED ${_proj_upper}_ENABLE_COVERAGE)
    set(${_proj_upper}_ENABLE_COVERAGE ON)
    message(STATUS "Coverage: enabling ${_proj_upper}_ENABLE_COVERAGE")
  endif()
endforeach()

################################################################################
# Feature selection
# Each feature added via therock_add_feature produces a boolean cache variable
# like `THEROCK_ENABLE_${feature_name}` that takes its default value from the
# `THEROCK_ENABLE_${group_name}` if a GROUP is present.
################################################################################
option(THEROCK_ENABLE_ALL "Enables building of all feature groups" ON)
option(THEROCK_ENABLE_CORE "Enable building of core libraries" "${THEROCK_ENABLE_ALL}")
option(THEROCK_ENABLE_COMM_LIBS "Enable building of comm libraries" "${THEROCK_ENABLE_ALL}")
# Computer vision libraries (RPP) build on Linux by default. On Windows they are
# experimental and disabled by default, but can be opted into explicitly with
# -DTHEROCK_ENABLE_CV_LIBS=ON (or -DTHEROCK_ENABLE_RPP=ON).
if(WIN32)
  option(THEROCK_ENABLE_CV_LIBS "Enable building of computer vision libraries" OFF)
else()
  option(THEROCK_ENABLE_CV_LIBS "Enable building of computer vision libraries" "${THEROCK_ENABLE_ALL}")
endif()
option(THEROCK_ENABLE_STORAGE_LIBS "Enable building of storage libraries" "${THEROCK_ENABLE_ALL}")
option(THEROCK_ENABLE_DEBUG_TOOLS "Enable building the ROCm debug tools" "${THEROCK_ENABLE_ALL}")
option(THEROCK_ENABLE_MATH_LIBS "Enable building of math libraries" "${THEROCK_ENABLE_ALL}")
option(THEROCK_ENABLE_ML_LIBS "Enable building of ML libraries" "${THEROCK_ENABLE_ALL}")
option(THEROCK_ENABLE_PROFILER "Enable building the profiler libraries" "${THEROCK_ENABLE_ALL}")
option(THEROCK_ENABLE_DC_TOOLS "Enable building of data center tools" "${THEROCK_ENABLE_ALL}")
option(THEROCK_ENABLE_MEDIA_LIBS "Enable building of Media libraries" "${THEROCK_ENABLE_ALL}")
option(THEROCK_ENABLE_EMULATION "Enable building of emulation tools" "${THEROCK_ENABLE_ALL}")
# Set by a flag in FLAGS.cmake while the Fortran bindings land.
set(THEROCK_ENABLE_FORTRAN_BINDINGS "${THEROCK_FLAG_FORTRAN_BINDINGS}")
option(THEROCK_ENABLE_HOST_MATH "Build all bundled host math libraries by default" OFF)
# LTTng userspace tracing (lttng-ust + userspace-rcu sysdeps). Off by default:
# the HIP/HSA curated-tracepoint integration that consumes it lands
# incrementally, and tracing is opt-in for portable builds.
option(THEROCK_ENABLE_LTTNG "Enable building of LTTng userspace tracing sysdeps" OFF)
option(THEROCK_ENABLE_WSL "Enable building WSL-specific artifacts" OFF)
option(THEROCK_RESET_FEATURES "One-shot flag which forces all feature flags to their default state for this configuration run" OFF)

################################################################################
# Artifact-based features are auto-generated from BUILD_TOPOLOGY.toml
# To modify artifact features, edit BUILD_TOPOLOGY.toml
################################################################################

# Include generated topology (contains feature definitions)
include("${CMAKE_CURRENT_BINARY_DIR}/cmake/therock_topology.cmake")

################################################################################
# Manual features that don't map to artifacts
################################################################################

# Core Features.
# The HIP runtime for ROCm uses different implementations per platform today:
#   * HIP on Linux uses the HSA runtime in ROCR-Runtime, used by CLR.
#   * HIP on Windows uses the PAL runtime included directly as part of CLR.
#     The ROCR-Runtime/rocminfo payload in core-runtime can be enabled
#     experimentally with THEROCK_FLAG_HSA_WINDOWS_SHARED_RUNTIME.
# https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/component-support.html
# Platform-specific dependencies are handled automatically by therock_add_feature().

# Optional sub-features that control behavior within artifacts
cmake_dependent_option(THEROCK_MIOPEN_USE_COMPOSABLE_KERNEL
  "Enables composable kernel in MIOpen" ON
  "THEROCK_ENABLE_COMPOSABLE_KERNEL" OFF)

cmake_dependent_option(THEROCK_ROCWMMA_ENABLE_BENCHMARKS
  "Enables building rocWMMA benchmarks" ON
  "THEROCK_ENABLE_ROCWMMA;THEROCK_BUILD_TESTING;NOT WIN32" OFF)

# Additional manual features that don't map to artifacts

set(THEROCK_ENABLE_EXPERIMENTAL_RUNTIMES OFF)
# TODO: Move ROCDDI_RUNTIMES to BUILD_TOPOLOGY.toml once it produces artifacts.
therock_add_feature(ROCDDI_RUNTIMES
  GROUP EXPERIMENTAL_RUNTIMES
  DESCRIPTION "Enables the rocddi runtimes build target"
  REQUIRES BASE COMPILER
  DISABLE_PLATFORMS windows
)

# Finalize all feature flags.
therock_finalize_features()
# OpenBLAS is only used by the BLAS test clients (SuiteSparse still pulls it in for rocSOLVER).
if(THEROCK_BUILD_TESTING AND THEROCK_ENABLE_BLAS)
  set(THEROCK_ENABLE_HOST_BLAS ON)
endif()
therock_report_features()

# Per-distribution toggles for amd-llvm staging (see clang/cmake/caches/ROCm.cmake).
# The compiler can be enabled implicitly during feature finalization. Compose
# THEROCK_AMD_LLVM_DISTRIBUTION; empty aggregate = full cmake --install.
if(THEROCK_ENABLE_COMPILER)
  option(THEROCK_ENABLE_COMPILER_DISTRIBUTION
    "Stage LLVM 'compiler' distribution for amd-llvm" ON)
  option(THEROCK_ENABLE_COMPILER_RUNTIMES_DISTRIBUTION
    "Stage LLVM 'runtimes' distribution for amd-llvm" ON)
  option(THEROCK_ENABLE_COMPILER_DEV_DISTRIBUTION
    "Stage LLVM 'dev' distribution for amd-llvm" ON)
  option(THEROCK_ENABLE_COMPILER_TOOLS_DISTRIBUTION
    "Stage LLVM 'tools' distribution for amd-llvm" ON)
  cmake_dependent_option(THEROCK_ENABLE_COMPILER_FORTRAN_DISTRIBUTION
    "Stage LLVM 'fortran' distribution for amd-llvm" ON
    "NOT WIN32" OFF)
  cmake_dependent_option(THEROCK_ENABLE_COMPILER_MULTILIBS_DISTRIBUTION
    "Stage LLVM 'multilibs' distribution for amd-llvm" OFF
    "NOT WIN32" OFF)
  # THEROCK_BUILD_COMGR_TESTS is assigned in compiler/CMakeLists.txt, after
  # this option is created. Mirror that default so a testing build stages utils.
  if(DEFINED THEROCK_BUILD_COMGR_TESTS)
    set(_therock_comgr_tests "${THEROCK_BUILD_COMGR_TESTS}")
  elseif(WIN32 AND THEROCK_FLAG_WINDOWS_DRIVER_BUILD)
    set(_therock_comgr_tests OFF)
  else()
    set(_therock_comgr_tests "${THEROCK_BUILD_TESTING}")
  endif()
  set(_therock_utils_dist_default OFF)
  if(THEROCK_BUILD_LLVM_TESTS OR THEROCK_BUILD_LLVM_TOOLS OR _therock_comgr_tests)
    set(_therock_utils_dist_default ON)
  endif()
  option(THEROCK_ENABLE_COMPILER_UTILS_DISTRIBUTION
    "Stage LLVM 'utils' distribution for amd-llvm" ${_therock_utils_dist_default})

  set(_therock_amd_llvm_distribution)
  if(THEROCK_ENABLE_COMPILER_DISTRIBUTION)
    list(APPEND _therock_amd_llvm_distribution compiler)
  endif()
  if(THEROCK_ENABLE_COMPILER_RUNTIMES_DISTRIBUTION)
    list(APPEND _therock_amd_llvm_distribution runtimes)
  endif()
  if(THEROCK_ENABLE_COMPILER_DEV_DISTRIBUTION)
    list(APPEND _therock_amd_llvm_distribution dev)
  endif()
  if(THEROCK_ENABLE_COMPILER_TOOLS_DISTRIBUTION)
    list(APPEND _therock_amd_llvm_distribution tools)
  endif()
  if(THEROCK_ENABLE_COMPILER_FORTRAN_DISTRIBUTION)
    list(APPEND _therock_amd_llvm_distribution fortran)
  endif()
  if(THEROCK_ENABLE_COMPILER_MULTILIBS_DISTRIBUTION)
    list(APPEND _therock_amd_llvm_distribution multilibs)
  endif()
  if(THEROCK_ENABLE_COMPILER_UTILS_DISTRIBUTION)
    list(APPEND _therock_amd_llvm_distribution utils)
  endif()
  # FORCE so toggling THEROCK_ENABLE_COMPILER_*_DISTRIBUTION updates the effective
  # list on reconfigure. Override by flipping the per-distribution options.
  set(THEROCK_AMD_LLVM_DISTRIBUTION "${_therock_amd_llvm_distribution}" CACHE STRING
    "Semicolon-separated LLVM distributions to build/stage for amd-llvm (composed from THEROCK_ENABLE_COMPILER_*_DISTRIBUTION). Empty = full cmake --build + cmake --install. See clang/cmake/caches/ROCm.cmake"
    FORCE)
  unset(_therock_amd_llvm_distribution)
endif()

################################################################################
# GPU target selection
#
# GPU target selection can be done by specifying one of THEROCK_AMDGPU_FAMILIES
# or THEROCK_AMDGPU_TARGETS. Most targets are bundled into families that include
# several related targets.
#
# If exactly one family or target is specified, then that is also taken to be
# the THEROCK_AMDGPU_DIST_BUNDLE_NAME, if omitted (this is the identifier
# embedded into package names). If more than one family or discrete target is
# specified, then the bundle name must be specified manually.
#
# Once cache variable validation is done, THEROCK_AMDGPU_TARGETS will be the
# fully expanded list of targets (as a local variable). For convenience and
# because some parts of the tree use a space separated list,
# THEROCK_AMDGPU_TARGETS_SPACES will also be set.
#
# See therock_amdgpu_targets.cmake for further details.
################################################################################

set(THEROCK_AMDGPU_FAMILIES "" CACHE STRING "AMDGPU target families to build for")
set(THEROCK_AMDGPU_TARGETS "" CACHE STRING "AMDGPU targets to build for")
set(THEROCK_AMDGPU_DIST_BUNDLE_NAME "" CACHE STRING "Distribution bundle name for AMDGPU packages")

# Note that if THEROCK_DIST_AMDGPU_FAMILIES and THEROCK_DIST_AMDGPU_TARGETS are empty, then
# this defaults to the build targets (THEROCK_AMDGPU_FAMILIES). These "dist" targets are used
# for runtime libraries that embed device code and are marked as target-neutral (which typically
# means generate for all supported architectures). They are also reported in dist_info.json
# and consumed by downstream tools such as PyTorch via `rocm-sdk targets`.
set(THEROCK_DIST_AMDGPU_FAMILIES "" CACHE STRING "AMDGPU target families to use for target-neutral dist projects")
set(THEROCK_DIST_AMDGPU_TARGETS "" CACHE STRING "AMDGPU targets for target-neutral dist projects (individual gfx targets in addition to those expanded from THEROCK_DIST_AMDGPU_FAMILIES)")

# Test targets control what architectures TARGET_NEUTRAL test artifacts compile device code for.
# Defaults to all available targets so that a single _generic artifact works on any architecture,
# making classic CI upload races harmless. Does NOT affect dist_info.json.
set(THEROCK_TEST_AMDGPU_FAMILIES "" CACHE STRING "AMDGPU target families to build for TARGET_NEUTRAL test artifacts (default: all available)")
set(THEROCK_TEST_AMDGPU_TARGETS "" CACHE STRING "AMDGPU targets to build for TARGET_NEUTRAL test artifacts (default: all available)")

therock_validate_amdgpu_targets()

################################################################################
# Size reduction options
# Like THEROCK_BUILD_TESTING, defaults are set here in code and an explicit
# -D<OPTION>=ON|OFF on the command line wins. Edit the defaults below to change
# them. All options are OFF for every GPU target, except that these follow
# THEROCK_SLIM_ARTIFACTS: ICF and THEROCK_MIOPEN_PACK_RELATIVE_RELOCS are ON on
# Linux, THEROCK_SLIM_RUNTIME_ONLY is ON, and
# THEROCK_RELEASE_OPT_LEVEL is 2 (empty, i.e. CMake's -O3, otherwise).
################################################################################

# Link without .symtab (only .dynsym) and leave THEROCK_SLIM_EXCLUDES out of artifacts.
if(NOT DEFINED THEROCK_SLIM_ARTIFACTS)
  set(THEROCK_SLIM_ARTIFACTS OFF)
endif()
# Enable LLD identical code folding for AMD toolchains.
if(NOT DEFINED THEROCK_ENABLE_ICF)
  if(THEROCK_SLIM_ARTIFACTS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(THEROCK_ENABLE_ICF ON)
  else()
    set(THEROCK_ENABLE_ICF OFF)
  endif()
endif()
# Hide inline symbols in HIP compilation.
if(NOT DEFINED THEROCK_HIP_HIDE_INLINE_SYMBOLS)
  set(THEROCK_HIP_HIDE_INLINE_SYMBOLS OFF)
endif()
# Pack MIOpen relative relocations; needs glibc 2.36 or newer at runtime.
if(NOT DEFINED THEROCK_MIOPEN_PACK_RELATIVE_RELOCS)
  if(THEROCK_SLIM_ARTIFACTS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(THEROCK_MIOPEN_PACK_RELATIVE_RELOCS ON)
  else()
    set(THEROCK_MIOPEN_PACK_RELATIVE_RELOCS OFF)
  endif()
endif()
# Optimization level of the sub-projects' Release builds; empty keeps CMake's -O3.
if(NOT DEFINED THEROCK_RELEASE_OPT_LEVEL)
  if(THEROCK_SLIM_ARTIFACTS AND NOT MSVC)
    set(THEROCK_RELEASE_OPT_LEVEL 2)
  else()
    set(THEROCK_RELEASE_OPT_LEVEL "")
  endif()
endif()
# Leave the development headers out of every dev component except those listed below.
if(NOT DEFINED THEROCK_SLIM_RUNTIME_ONLY)
  set(THEROCK_SLIM_RUNTIME_ONLY ${THEROCK_SLIM_ARTIFACTS})
endif()
# HIPRTC reads the HIP and OpenCL headers on the target (see build_python_packages.py).
set(THEROCK_RUNTIME_HEADER_ARTIFACTS core-hip core-ocl)
# LLVM C++ API headers only; lib/llvm/include/c++ (libc++) is shipped on purpose by artifact-amd-llvm.toml.
set(THEROCK_SLIM_EXCLUDES "lib/llvm/lib/*.a;lib/libdevice_*_operations.a;lib/librocshmem.a;lib/rdc/grpc/lib/*.a;lib/llvm/include/llvm/**;lib/llvm/include/clang/**;lib/llvm/include/mlir/**;lib/llvm/include/flang/**" CACHE STRING "Patterns relative to each stage dir that THEROCK_SLIM_ARTIFACTS leaves out of artifacts")
# Fuzzing, profiling, hardening and non-asan sanitizer runtimes; not needed to compile or link normal programs.
foreach(_rt memprof scudo_standalone fuzzer xray cfi safestack stats dd dyndd ctx_profile
            tsan msan hwasan nsan dfsan tysan rtsan)
  list(APPEND THEROCK_SLIM_EXCLUDES "lib/llvm/lib/clang/*/lib/linux/libclang_rt.${_rt}*")
endforeach()
# No in-tree consumer of libclang; tblgen only matters with the LLVM headers and static libs left out above.
list(APPEND THEROCK_SLIM_EXCLUDES "lib/llvm/lib/libclang.so*" "lib/llvm/bin/llvm-tblgen" "lib/llvm/bin/clang-tblgen")
# roctracer installs its test programs even when THEROCK_BUILD_TESTING is OFF.
list(APPEND THEROCK_SLIM_EXCLUDES "share/roctracer/test/**")
# Documentation shipped by the bundled system libraries (hwloc PDF manuals, mpfr and expat docs).
list(APPEND THEROCK_SLIM_EXCLUDES "lib/rocm_sysdeps/share/doc/**")

if((THEROCK_ENABLE_ICF OR THEROCK_HIP_HIDE_INLINE_SYMBOLS OR THEROCK_MIOPEN_PACK_RELATIVE_RELOCS) AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "THEROCK_ENABLE_ICF, THEROCK_HIP_HIDE_INLINE_SYMBOLS, and THEROCK_MIOPEN_PACK_RELATIVE_RELOCS are supported only on Linux")
endif()
if(THEROCK_SLIM_RUNTIME_ONLY AND NOT THEROCK_SLIM_ARTIFACTS)
  message(FATAL_ERROR "THEROCK_SLIM_RUNTIME_ONLY needs THEROCK_SLIM_ARTIFACTS=ON")
endif()
if(THEROCK_SLIM_ARTIFACTS AND THEROCK_SPLIT_DEBUG_INFO)
  message(FATAL_ERROR "THEROCK_SLIM_ARTIFACTS drops debug info at link time; THEROCK_SPLIT_DEBUG_INFO would produce empty dbg artifacts")
endif()
message(STATUS "Size options: ICF=${THEROCK_ENABLE_ICF} SLIM_ARTIFACTS=${THEROCK_SLIM_ARTIFACTS} HIP_HIDE_INLINE_SYMBOLS=${THEROCK_HIP_HIDE_INLINE_SYMBOLS} MIOPEN_PACK_RELATIVE_RELOCS=${THEROCK_MIOPEN_PACK_RELATIVE_RELOCS} RELEASE_OPT_LEVEL=${THEROCK_RELEASE_OPT_LEVEL} SLIM_RUNTIME_ONLY=${THEROCK_SLIM_RUNTIME_ONLY}")

################################################################################
# Global setup
################################################################################

set(STAGING_INSTALL_DIR "${CMAKE_CURRENT_BINARY_DIR}/staging_install")

# On some distributions, this will install to lib64. We would like
# consistency in built packages, so hard-code it.
set(CMAKE_INSTALL_LIBDIR "lib")

if(CMAKE_C_VISIBILITY_PRESET)
  list(APPEND DEFAULT_CMAKE_ARGS ${CMAKE_C_VISIBILITY_PRESET})
endif()
if(CMAKE_CXX_VISIBILITY_PRESET)
  list(APPEND DEFAULT_CMAKE_ARGS ${CMAKE_CXX_VISIBILITY_PRESET})
endif()

################################################################################
# patchelf / install_name_tool
# Building with bundled sysdep or rocGDB requires patchelf on Linux and
# install_name_tool on macOS to set RPATH.
################################################################################

if(THEROCK_BUNDLE_SYSDEPS OR THEROCK_ENABLE_ROCGDB)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_program(PATCHELF patchelf)
    if(NOT PATCHELF)
      message(FATAL_ERROR "Building with THEROCK_BUNDLE_SYSDEPS=ON or THEROCK_ENABLE_ROCGDB=ON on Linux requires `patchelf`")
    endif()
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    # macOS uses install_name_tool (from Xcode) instead of patchelf
    find_program(INSTALL_NAME_TOOL install_name_tool)
    if(NOT INSTALL_NAME_TOOL)
      message(FATAL_ERROR "Building with THEROCK_BUNDLE_SYSDEPS=ON or THEROCK_ENABLE_ROCGDB=ON on macOS requires `install_name_tool` (install Xcode Command Line Tools)")
    endif()
  endif()
endif()

################################################################################
# Sysdep bundling
# Each available bundled sysdep is made available with a global variable like
# `THEROCK_BUNDLED_{name}`. This can be included in subproject RUNTIME_DEPS.
# If bundling is enabled, then this will be a target, and otherwise empty.
# Additional platform specific settings may be needed to configure RPATH or
# SxS DLL loading.
# If updating supported libraries here, please update:
#   docs/development/dependencies.md
################################################################################

set(THEROCK_BUNDLED_BZIP2)
set(THEROCK_BUNDLED_ELFUTILS)
set(THEROCK_BUNDLED_EXPAT)
set(THEROCK_BUNDLED_GMP)
set(THEROCK_BUNDLED_HWLOC)
set(THEROCK_BUNDLED_LIBBACKTRACE)
set(THEROCK_BUNDLED_LIBCAP)
set(THEROCK_BUNDLED_LIBDRM)
set(THEROCK_BUNDLED_LIBIBERTY)
set(THEROCK_BUNDLED_LIBICONV)
set(THEROCK_BUNDLED_LIBLZMA)
set(THEROCK_BUNDLED_LIBMNL)
set(THEROCK_BUNDLED_LIBNL)
set(THEROCK_BUNDLED_LTTNG_UST)
set(THEROCK_BUNDLED_LTTNG_TOOLS)
set(THEROCK_BUNDLED_POPT)
set(THEROCK_BUNDLED_LIBXML2)
set(THEROCK_BUNDLED_MPFR)
set(THEROCK_BUNDLED_NCURSES)
set(THEROCK_BUNDLED_NUMACTL)
set(THEROCK_BUNDLED_SQLITE3)
set(THEROCK_BUNDLED_USERSPACE_RCU)
set(THEROCK_BUNDLED_UTIL_LINUX)
set(THEROCK_BUNDLED_ZLIB)
set(THEROCK_BUNDLED_ZSTD)
set(THEROCK_BUNDLED_AMDMESA)


if(THEROCK_BUNDLE_SYSDEPS)
  message(STATUS "Building with bundled system dependencies enabled")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_program(MESON_BUILD meson)
    if(NOT MESON_BUILD)
      message(FATAL_ERROR "Building with THEROCK_BUNDLE_SYSDEPS=ON on Linux requires (easiest: `pip install meson`)")
    endif()
    # Core sysdeps (always part of the 'sysdeps' artifact)
    if(THEROCK_ENABLE_SYSDEPS)
      set(THEROCK_BUNDLED_BZIP2 therock-bzip2)
      set(THEROCK_BUNDLED_ELFUTILS therock-elfutils)
      set(THEROCK_BUNDLED_LIBBACKTRACE therock-libbacktrace)
      set(THEROCK_BUNDLED_LIBCAP therock-libcap)
      set(THEROCK_BUNDLED_LIBDRM therock-libdrm)
      set(THEROCK_BUNDLED_LIBIBERTY therock-libiberty)
      set(THEROCK_BUNDLED_LIBLZMA therock-liblzma)
      set(THEROCK_BUNDLED_LIBMNL therock-libmnl)
      set(THEROCK_BUNDLED_LIBNL therock-libnl)
      set(THEROCK_BUNDLED_NUMACTL therock-numactl)
      set(THEROCK_BUNDLED_SQLITE3 therock-sqlite3)
      set(THEROCK_BUNDLED_ZLIB therock-zlib)
      set(THEROCK_BUNDLED_ZSTD therock-zstd)
    endif()
    # Optional sysdeps (gated on their artifact feature flags)
    if(THEROCK_ENABLE_SYSDEPS_EXPAT)
      set(THEROCK_BUNDLED_EXPAT therock-expat)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_GMP)
      set(THEROCK_BUNDLED_GMP therock-gmp)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_HWLOC)
      set(THEROCK_BUNDLED_HWLOC therock-hwloc)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_MPFR)
      set(THEROCK_BUNDLED_MPFR therock-mpfr)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_NCURSES)
      set(THEROCK_BUNDLED_NCURSES therock-ncurses)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_AMD_MESA)
      set(THEROCK_BUNDLED_AMDMESA therock-amd-mesa)
    endif()
    # userspace-rcu is built whenever it is enabled directly or implicitly as
    # lttng-ust's dependency (mirrors third-party/sysdeps/linux/CMakeLists.txt).
    if(THEROCK_ENABLE_SYSDEPS_USERSPACE_RCU OR THEROCK_ENABLE_SYSDEPS_LTTNG_UST)
      set(THEROCK_BUNDLED_USERSPACE_RCU therock-userspace-rcu)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_LTTNG_UST)
      set(THEROCK_BUNDLED_LTTNG_UST therock-lttng-ust)
    endif()
    # popt and libxml2 are built whenever enabled directly or as lttng-tools'
    # dependencies (mirrors third-party/sysdeps/linux/CMakeLists.txt).
    if(THEROCK_ENABLE_SYSDEPS_POPT OR THEROCK_ENABLE_SYSDEPS_LTTNG_TOOLS)
      set(THEROCK_BUNDLED_POPT therock-popt)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_LIBXML2 OR THEROCK_ENABLE_SYSDEPS_LTTNG_TOOLS)
      set(THEROCK_BUNDLED_LIBXML2 therock-libxml2)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_LTTNG_TOOLS)
      set(THEROCK_BUNDLED_LTTNG_TOOLS therock-lttng-tools)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_UTIL_LINUX)
      set(THEROCK_BUNDLED_UTIL_LINUX therock-util-linux)
    endif()
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    find_program(MESON_BUILD meson)
    if(NOT MESON_BUILD)
      message(FATAL_ERROR "Building with THEROCK_BUNDLE_SYSDEPS=ON on macOS requires `meson` (easiest: `pip install meson`)")
    endif()
    # macOS bundled deps - note: libcap, libdrm, numactl are Linux-specific
    # Core sysdeps
    if(THEROCK_ENABLE_SYSDEPS)
      set(THEROCK_BUNDLED_BZIP2 therock-bzip2)
      set(THEROCK_BUNDLED_ELFUTILS therock-elfutils)
      set(THEROCK_BUNDLED_LIBBACKTRACE therock-libbacktrace)
      set(THEROCK_BUNDLED_LIBLZMA therock-liblzma)
      set(THEROCK_BUNDLED_SQLITE3 therock-sqlite3)
      set(THEROCK_BUNDLED_ZLIB therock-zlib)
      set(THEROCK_BUNDLED_ZSTD therock-zstd)
    endif()
    # Optional sysdeps
    if(THEROCK_ENABLE_SYSDEPS_EXPAT)
      set(THEROCK_BUNDLED_EXPAT therock-expat)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_GMP)
      set(THEROCK_BUNDLED_GMP therock-gmp)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_MPFR)
      set(THEROCK_BUNDLED_MPFR therock-mpfr)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_NCURSES)
      set(THEROCK_BUNDLED_NCURSES therock-ncurses)
    endif()
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Windows")
    if(THEROCK_ENABLE_SYSDEPS)
      set(THEROCK_BUNDLED_BZIP2 therock-bzip2)
      set(THEROCK_BUNDLED_LIBLZMA therock-liblzma)
      set(THEROCK_BUNDLED_SQLITE3 therock-sqlite3)
      set(THEROCK_BUNDLED_ZLIB therock-zlib)
      set(THEROCK_BUNDLED_ZSTD therock-zstd)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_GMP)
      set(THEROCK_BUNDLED_GMP therock-gmp)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_MPFR)
      set(THEROCK_BUNDLED_MPFR therock-mpfr)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_EXPAT)
      set(THEROCK_BUNDLED_EXPAT therock-expat)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_NCURSES)
      set(THEROCK_BUNDLED_NCURSES therock-ncurses)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_LIBICONV)
      set(THEROCK_BUNDLED_LIBICONV therock-libiconv)
    endif()
    if(THEROCK_ENABLE_SYSDEPS_AMD_MESA)
      # meson is only needed to build the amd-mesa/libva sysdep; gate the
      # requirement so bundled-sysdeps builds without mesa don't need it.
      find_program(MESON_BUILD meson)
      if(NOT MESON_BUILD)
        message(FATAL_ERROR "Building with THEROCK_ENABLE_SYSDEPS_AMD_MESA=ON on Windows requires `meson` (easiest: `pip install meson`)")
      endif()
      set(THEROCK_BUNDLED_AMDMESA therock-amd-mesa)
    endif()
  else()
    message(FATAL_ERROR "Bundled system deps not supported on this platform (THEROCK_BUNDLE_SYSDEPS=ON)")
  endif()
endif()

################################################################################
# Priority build targets.
# By declaring these first as part of ALL, we influence build order a little
# bit, helping to ensure that the critical path projects start as soon as
# possible.
################################################################################

add_custom_target(therock-priority-build ALL)
if(THEROCK_ENABLE_COMPILER)
  add_dependencies(therock-priority-build amd-llvm)
endif()

################################################################################
# External project setup
################################################################################

# Add subdirectories in dependency DAG order (which happens to be semi-alpha:
# don't be fooled).
add_subdirectory(third-party/sysdeps)
if(THEROCK_ENABLE_BASE)
  add_subdirectory(base)
endif()
add_subdirectory(third-party/googletest)
add_subdirectory(compiler)
add_subdirectory(third-party)
add_subdirectory(core)
add_subdirectory(debug-tools)
# media-libs (rocdecode/rocjpeg) must be added before profiler: rocprofiler-sdk
# performs optional find_package(rocdecode)/find_package(rocjpeg) for trace
# feature detection.
add_subdirectory(media-libs)
# storage-libs (hipfile) must be added before profiler: rocprofiler-sdk and
# rocprofiler-systems both find_package(hipfile) (SDK for API tracing; systems
# for optional GPU-direct storage I/O telemetry when the package is usable).
add_subdirectory(storage-libs)
# Note that rocprofiler-register is in base and is what higher level clients
# depend on. The profiler itself is independent.
add_subdirectory(profiler)
# Emulation and instrumentation tools.
add_subdirectory(emulation)
# Data center tools (RDC, etc.)
add_subdirectory(dctools)
add_subdirectory(comm-libs)
add_subdirectory(cv-libs)
add_subdirectory(math-libs)
add_subdirectory(ml-libs)
add_subdirectory(bindings/fortran)

if(THEROCK_BUILD_TESTING)
  add_subdirectory(examples)
endif()

################################################################################
# Testing
################################################################################

therock_test_validate_windows_driver()

if(THEROCK_BUILD_TESTING)
  if(NOT WIN32)
    add_executable(
      dlopen-hip
      tests/dlopen-hip.c
    )
    target_link_libraries(dlopen-hip dl)
  else()
    # TODO: Test that is compatible with Windows (LoadLibraryA instead of dlopen)
    #   then add instructions in the README to run with a command like
    #   `./build/dlopen-hip install/amdhip64.dll`
  endif()
endif()

################################################################################
# Finalization
################################################################################
therock_subproject_merge_compile_commands()

# Write artifact→subprojects manifest for Python scripts to use
therock_write_subproject_manifest()

include(therock_emit_consumer_graph)
therock_emit_consumer_graph("${CMAKE_BINARY_DIR}/therock_consumer_graph.json")
