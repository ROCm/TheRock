# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# therock_subproject.cmake
# Facilities for defining build subprojects. This has some similarity to the
# built-in ExternalProject and FetchContent facilities, but it is intended to
# be performant and ergonomic for a super project of our scale where the sources
# of the subprojects are expected to be modified as part of the super-project
# development flow.

include(ExternalProject)
include(therock_compiler_hardening)
therock_initialize_hardening_policy()

# Global properties.
# THEROCK_DEFAULT_CMAKE_VARS:
# List of CMake variables that will be injected by default into the
# project_init.cmake file of each subproject.
set_property(GLOBAL PROPERTY THEROCK_DEFAULT_CMAKE_VARS
  CMAKE_PROGRAM_PATH
  CMAKE_PLATFORM_NO_VERSIONED_SONAME
  Python3_EXECUTABLE
  THEROCK_SOURCE_DIR
  THEROCK_BINARY_DIR
  THEROCK_ROCM_LIBRARIES_SOURCE_DIR
  THEROCK_ROCM_SYSTEMS_SOURCE_DIR
  THEROCK_BUILD_TESTING
  THEROCK_ENABLE_LLVM_TESTS
  LLVM_LIT_ARGS
  THEROCK_USE_SAFE_DEPENDENCY_PROVIDER
  ROCM_SYMLINK_LIBS

  # RPATH handling.
  THEROCK_NO_INSTALL_RPATH
  THEROCK_PRIVATE_INSTALL_RPATH_DIRS
  THEROCK_INSTALL_RPATH_EXECUTABLE_DIR
  THEROCK_INSTALL_RPATH_LIBRARY_DIR

  # Debug info handling.
  THEROCK_SPLIT_DEBUG_INFO

  # Host compiler and linker hardening.
  THEROCK_HARDENING_POLICY
)

# Whenever a new package is advertised by the super-project, it is added here.
# This is used by the sub-project dependency resolver to error if a package
# dep is added but not declared (i.e. if it would fall back to the system
# resolver).
set_property(GLOBAL PROPERTY THEROCK_ALL_PROVIDED_PACKAGES)

set_property(GLOBAL PROPERTY THEROCK_SUBPROJECT_COMPILE_COMMANDS_FILES)

if(CMAKE_C_VISIBILITY_PRESET)
  list(APPEND THEROCK_DEFAULT_CMAKE_VARS ${CMAKE_C_VISIBILITY_PRESET})
endif()
if(CMAKE_CXX_VISIBILITY_PRESET)
  list(APPEND THEROCK_DEFAULT_CMAKE_VARS ${CMAKE_CXX_VISIBILITY_PRESET})
endif()
if(Python3_FIND_VIRTUALENV)
  list(APPEND THEROCK_DEFAULT_CMAKE_VARS Python3_FIND_VIRTUALENV)
endif()

# CXX flags that we hard-code in the toolchain file when building projects
# that use amd-llvm. In these cases, because it is our built toolchain, we
# don't need to probe warning flag availability and just have a hard-coded
# list. We only squelch warnings here that do not signal code correctness
# issues.
# TODO: Clean up warning flags (https://github.com/ROCm/TheRock/issues/47)
set(THEROCK_AMD_LLVM_DEFAULT_CXX_FLAGS
  -Wno-documentation-unknown-command
  -Wno-documentation-pedantic
  -Wno-unused-command-line-argument

  # There are real issues here but rocBLAS and rocSPARSE generate 300-400MB of
  # warning logs with this enabled, practically breaking build tooling.
  -Wno-explicit-specialization-storage-class
)

if(WIN32)
  # TODO(#36): Could we fix these warnings as part of enabling shared library builds?
  # These are frequently set in subproject toolchain-windows.cmake files.
  # Warning example:
  #     __declspec attribute 'dllexport' is not supported
  list(APPEND THEROCK_AMD_LLVM_DEFAULT_CXX_FLAGS -Wno-ignored-attributes)
  # Warning example:
  #     unknown attribute '__dllimport__' ignored
  list(APPEND THEROCK_AMD_LLVM_DEFAULT_CXX_FLAGS -Wno-unknown-attributes)

  # Warning example:
  #     duplicate 'static' declaration specifier
  list(APPEND THEROCK_AMD_LLVM_DEFAULT_CXX_FLAGS -Wno-duplicate-decl-specifier)
endif()

# Generates a command prefix that can be prepended to any custom command line
# to perform log/console redirection and pretty printing.
# LOG_FILE: If given, command output will also be sent to this log file. If
#   not absolute, it will be made absolute relative to logs/ in the project
#   binary directory.
# OUTPUT_ON_FAILURE: Boolean value to indicate whether output should go to the
#   console only on failure.
# LABEL: Label to prefix console output with.
#
# This uses the build_tools/teatime.py script for output management. See that
# script for further details. One thing to note: if TEATIME_LABEL_GH_GROUP=1
# in the environment, console output will be formatted with GitHub action
# begin/end group markers vs log line prefixes. Generally, you want to set
# this in CI jobs.
function(therock_subproject_log_command out_var)
  cmake_parse_arguments(
    PARSE_ARGV 1 ARG
    ""
    "LOG_FILE;LABEL;OUTPUT_ON_FAILURE"
    ""
  )

  set(command
    "${Python3_EXECUTABLE}"
    "${THEROCK_SOURCE_DIR}/build_tools/teatime.py"
    "--log-timestamps"
  )
  if(ARG_LABEL)
    list(APPEND command "--label" "${ARG_LABEL}")
  endif()
  if(ARG_OUTPUT_ON_FAILURE)
    list(APPEND command "--no-interactive")
  else()
    list(APPEND command "--interactive")
  endif()
  if(ARG_LOG_FILE)
    cmake_path(ABSOLUTE_PATH ARG_LOG_FILE BASE_DIRECTORY "${THEROCK_BINARY_DIR}/logs")
    list(APPEND command "${ARG_LOG_FILE}")
  endif()
  list(APPEND command "--")

  set("${out_var}" "${command}" PARENT_SCOPE)
endfunction()

# therock_subproject_fetch
# Fetches arbitrary content. This mostly defers to ExternalProject_Add to get
# content but it performs no actual building.
# All unrecognized options are passed to ExternalProject_Add.
# This can interoperate with therock_cmake_subproject_declare by adding the
# CMAKE_PROJECT option, which makes the CMakeLists.txt in the archive visible
# to CMake (which the subproject depends on). Additional touch byproducts
# can be generated with TOUCH.
function(therock_subproject_fetch target_name)
  cmake_parse_arguments(
    PARSE_ARGV 1 ARG
    "CMAKE_PROJECT"
    "SOURCE_DIR;PREFIX;EXCLUDE_FROM_ALL"
    "TOUCH"
  )

  if(NOT DEFINED ARG_EXCLUDE_FROM_ALL)
    set(ARG_EXCLUDE_FROM_ALL TRUE)
  endif()
  if(NOT DEFINED ARG_PREFIX)
    set(ARG_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/${target_name}_fetch")
  endif()
  if(NOT DEFINED ARG_SOURCE_DIR)
    set(ARG_SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/source")
  endif()

  set(_extra)
  # In order to interop with therock_cmake_subproject_declare, the CMakeLists.txt
  # file must exist so we mark this as a by-product. This serves as the dependency
  # anchor and causes proper ordering of fetch->configure.
  if(ARG_CMAKE_PROJECT)
    list(APPEND ARG_TOUCH "${ARG_SOURCE_DIR}/CMakeLists.txt")
  endif()
  if(ARG_TOUCH)
    list(APPEND _extra
      BUILD_COMMAND "${CMAKE_COMMAND}" -E touch ${ARG_TOUCH}
      BUILD_BYPRODUCTS ${ARG_TOUCH}
    )
  else()
    list(APPEND _extra "BUILD_COMMAND" "")
  endif()

  ExternalProject_Add(
    "${target_name}"
    EXCLUDE_FROM_ALL "${ARG_EXCLUDE_FROM_ALL}"
    PREFIX "${ARG_PREFIX}"
    DOWNLOAD_NO_PROGRESS ON
    LOG_DOWNLOAD ON
    LOG_MERGED_STDOUTERR ON
    LOG_OUTPUT_ON_FAILURE ON
    SOURCE_DIR "${ARG_SOURCE_DIR}"
    CONFIGURE_COMMAND ""
    INSTALL_COMMAND ""
    TEST_COMMAND ""
    ${_extra}
    ${ARG_UNPARSED_ARGUMENTS}
  )

  # Write a .smrev file that is used to compute fingerprints. This matches the
  # logic for the source code control system when it is providing a stable hash
  # for patched source checkouts.
  cmake_path(GET ARG_SOURCE_DIR PARENT_PATH _source_parent)
  cmake_path(GET ARG_SOURCE_DIR FILENAME _source_basename)
  set(_smrev_file "${_source_parent}/.${_source_basename}.smrev")

  # Normalize generated touch paths only in fingerprint metadata.
  # ExternalProject_Add above continues to use the original _extra commands.
  set(_fprint_extra "${_extra}")
  if(ARG_TOUCH)
    _therock_subproject_fprint_paths(
      _fprint_touch "${THEROCK_BINARY_DIR}" "${ARG_TOUCH}")
    set(_fprint_extra
      BUILD_COMMAND "${CMAKE_COMMAND}" -E touch ${_fprint_touch}
      BUILD_BYPRODUCTS ${_fprint_touch}
    )
  endif()

  file(WRITE "${_smrev_file}" "${_fprint_extra};${ARG_UNPARSED_ARGUMENTS}")
endfunction()

# Maps a COMPILER_TOOLCHAIN name to the subproject that backs it: "amd-hip" ->
# hip-clr, "amd-llvm" -> amd-llvm, anything else (or none) -> empty. Used by both
# the consumer-graph registration and the toolchain configuration.
function(therock_compiler_toolchain_subproject out_var compiler_toolchain)
  if(compiler_toolchain STREQUAL "amd-hip")
    set("${out_var}" "hip-clr" PARENT_SCOPE)
  elseif(compiler_toolchain STREQUAL "amd-llvm")
    set("${out_var}" "amd-llvm" PARENT_SCOPE)
  else()
    set("${out_var}" "" PARENT_SCOPE)
  endif()
endfunction()

# therock_cmake_subproject_declare
# This declares a cmake based subproject by setting a number of key properties
# and setting up boiler-plate targets.
#
# Arguments:
# NAME: Globally unique subproject name. This will become the stem of various
#   targets and therefore must be unique (even for nested projects) and a valid
#   target identifier.
# ACTIVATE: Option to signify that this call should end by calling
#   therock_cmake_subproject_activate. Do not specify this option if wishing to
#   further configure the sub-project.
# USE_DIST_AMDGPU_TARGETS: Use the dist GPU targets (THEROCK_DIST_AMDGPU_TARGETS)
#   vs the shard specific GPU targets. Typically this is set on runtime components
#   that are intended to work for all supported targets, whereas it is omitted for
#   components which are meant to be built only for the given targets (typically
#   for kernel libraries).
# USE_TEST_AMDGPU_TARGETS: Use the test GPU targets (THEROCK_TEST_AMDGPU_TARGETS)
#   which default to all available architectures. Set this on test subprojects whose
#   artifacts are marked TARGET_NEUTRAL so that the resulting _generic artifact
#   contains device code for every architecture, making upload races in classic CI
#   harmless. Does not affect dist_info.json (unlike USE_DIST_AMDGPU_TARGETS).
# DISABLE_AMDGPU_TARGETS: Do not set any GPU_TARGETS or AMDGPU_TARGETS variables
#   in the project. This is largely used for broken projects that cannot
#   build with an explicit target list.
# DEFAULT_GPU_TARGETS: List of GPU targets to use as a fallback when all targets
#   are excluded via EXCLUDE_TARGET_PROJECTS in therock_amdgpu_targets.cmake.
#   Most projects should NOT set this and will default to an empty list. Only
#   set this for projects that cannot build with an empty target list. This
#   should only be needed during bringup of new targets and is not intended
#   for production use.
# NO_MERGE_COMPILE_COMMANDS: Option to disable merging of this project's
#   compile_commands.json into the overall project. This is useful for
#   third-party projects that are excluded from all as it eliminates a
#   dependency that forces them to be downloaded/built.
# SOURCE_DIR: Absolute path to the external source directory.
# DIR_PREFIX: By default, directories named "build", "stage", "stamp" are
#   created. But if there are multiple sub-projects in a parent dir, then they
#   all must have a distinct prefix (not recommended).
# INSTALL_DESTINATION: Sub-directory within the stage/dist directory where this
#   sub-project installs. Defaults to empty, meaning that it installs at the top
#   of the namespace.
# CMAKE_ARGS: Additional CMake configure arguments.
# CMAKE_INCLUDES: Additional CMake files to include at the top level.
# BUILD_DEPS: Projects which must build and provide their packages prior to this
#   one.
# RUNTIME_DEPS: Projects which must build prior to this one and whose install
#   files must be distributed with this project's artifacts in order to
#   function.
# INTERFACE_INCLUDE_DIRS: Relative paths within the install tree which dependent
#   sub-projects must have their CPP include path set to include. Use of this
#   is strongly discouraged (deps should be on proper CMake libraries), but
#   some old projects still need this.
# INTERFACE_LINK_DIRS: Relative paths within the install tree which dependent
#   sub-projects must add to their runtime link library path.
# INTERFACE_PROGRAM_DIRS: Relative paths within the install tree which
#   dependent sub-projects must add to their program search path.
# INTERFACE_PKG_CONFIG_DIRS: Relative paths within the install tree which
#   dependent sub-projects must add to their PKG_CONFIG_PATH.
# IGNORE_PACKAGES: List of find_package package names to ignore, even if they
#   are advertised by the super-project. These packages will always fall-through
#   to the system resolver.
# COMPILER_TOOLCHAIN: Uses a compiler toolchain other than the super-project
#   specified C/C++ compiler, reconfiguring CMAKE_C(XX)_COMPILER options.
#   Only a fixed set of toolchains are supported:
#     "amd-llvm", "amd-hip": compilers TheRock builds itself.  These add an
#       implicit dep on the named compiler sub-project, so the subproject does
#       not build until that compiler has been staged.
#     "host-gnu": a GNU compiler already installed on the host, named by
#       EXTERNAL_C_COMPILER/EXTERNAL_CXX_COMPILER below.  There is no compiler
#       sub-project behind it and therefore no implicit dep.  On Windows it
#       suits a sub-project that compiles outside CMake (e.g. an autotools
#       build run through MSYS2), as such a sub-project still inherits
#       MSVC-only settings that only a CMake-built target would use: the
#       /Brepro link option, CMAKE_LINKER, CMAKE_RC_COMPILER and CMAKE_MT.
#       The compiler's directory is also on PATH at configure time only.
# EXTERNAL_C_COMPILER, EXTERNAL_CXX_COMPILER: Absolute paths to the compilers
#   backing COMPILER_TOOLCHAIN "host-gnu".  Required for it, ignored otherwise.
# BACKGROUND_BUILD: Option to indicate that the subproject does low concurrency,
#   high latency build steps. It will be run in the background in a job pool that
#   allows some overlapping of work (controlled by
#   THEROCK_BACKGROUND_BUILD_JOBS).
# CMAKE_LISTS_RELPATH: Relative path within the source directory to the
#   CMakeLists.txt.
# EXTRA_DEPENDS: Extra target dependencies to add to the configure command.
# OUTPUT_ON_FAILURE: If given, build commands will produce no output unless if
#   it fails (logs will still be written). While generally not good to squelch a
#   "chatty" build, some third party libraries are hopeless and provide little
#   signal.
# LOGICAL_TARGET_NAME: If conditional coding is used to alias the actual target
#   name (i.e. foobar-old) but configuration files and directories should be
#   named relative to some other name, then that can be specified here. This
#   affects hooks and default choices of source and binary directories.
# HARDENING_DEFERRED: List of independently configured inner builds
#   without a hardening bridge. BASELINE reports these gaps during top-level
#   configuration, even when child output is suppressed. This metadata does
#   not disable hardening on ordinary CMake targets in the same subproject.
#
# RPATH handling:
# Each subproject has default logic injected which configures the INSTALL_RPATH
# of any defined executable or shared library targets. This default behavior can
# be disabled by setting NO_INSTALL_RPATH.
# *IMPORTANT:* This *overrides* any project local install RPATH configuration.
# While it may seem that this is heavy handed, in practice, almost no library
# on its own does the right thing. If it does, opt it out.
#
# In order to compute a correct RPATH (which we always set as relative to
# the installation prefix), it must be possible to determine each target's
# ORIGIN, as the OS will see it in the install tree. CMake does not have a
# way to determine this, so we use the following heuristic:
#   * Use THEROCK_INSTALL_RPATH_ORIGIN target property if defined.
#   * For executables, use the project level THEROCK_INSTALL_RPATH_EXECUTABLE_DIR.
#   * For shared libraries, use the project level THEROCK_INSTALL_RPATH_LIBRARY_DIR.
#
# We then get the computed private install RPATH dirs (which is the combination
# of any transitive INTERFACE_INSTALL_RPATH_DIRS) and transform them to an
# origin relative path and set them on the INSTALL_RPATH property.
#
# INSTALL_RPATH_DIRS: Install-tree relative paths to runtime shared library
#   dependencies to be used for targets defined directly in this project.
# INTERFACE_INSTALL_RPATH_DIRS: Like INSTALL_RPATH_DIRS but advertises these
#   directories to dependent projects (but does not use them itself).
# INSTALL_RPATH_EXECUTABLE_DIR: Default install-tree relative path to assume
#   that all executables are installed to. Defaults to INSTALL_DESTINATION/bin.
#   Can be overriden on a per target basis by setting
#   THEROCK_INSTALL_RPATH_EXECUTABLE_DIR.
# INSTALL_RPATH_LIBRARY_DIR: Default install-tree relative path to assume
#   that all shared libraries are installed to. Defaults to
#   INSTALL_DESTINATION/lib. Can be overriden on a per target basis by setting
#   THEROCK_INSTALL_RPATH_LIBRARY_DIR.
# INSTALL_OPTIONAL_COMPONENTS: List of CMake component names to pass to cmake
#   --install via --component flags alongside default (all) target. Use this
#   when a project marks certain components as EXCLUDE_FROM_ALL and you need to
#   explicitly request them.
# INSTALL_DISTRIBUTION: LLVM-style multi-distribution name(s) (e.g. "compiler" or
#   "compiler;runtimes;dev;tools"). When set, stage uses
#   `cmake --build --target install-<name>-distribution` for each name
#   (or …-stripped when THEROCK_SPLIT_DEBUG_INFO) instead of `cmake --install`,
#   and the build step targets `<name>-distribution` for each. Distributions are
#   independent install umbrellas (e.g. runtimes does not pull in compiler).
#   Override per project with -D<target>_INSTALL_DISTRIBUTION=…. Requires the
#   subproject to configure LLVM_DISTRIBUTIONS / LLVM_<name>_DISTRIBUTION_COMPONENTS.
#
# Note that all transitive keywords (i.e. "INTERFACE_" prefixes) only consider
# transitive deps along their RUNTIME_DEPS edges, not BUILD_DEPS.
#
# Fingerprinting:
# Various build system caching approaches require each sub-project to be able
# to compute a stable fingerprint (fprint). For normal git-based sub-projects,
# this requires no further configuration. But for exotic situations, more control
# is available:
#
# FPRINT_SOURCE_DIR: Derive the source directory fingerprint from an alternative
#   directory. This uses the usual heuristics of looking for a ".{basename}.smrev"
#   file as a stable fingerprint (this is populated by some source systems and from
#   therock_subproject_fetch). If not given, then the expolitic EXTERNAL_SOURCE_DIR
#   or implicit source dir is used.
# FPRINT_FILE_GLOBS: List of additional file globs to include in the fingerprint.
# FPRINT_SOURCE_HASH: If present, indicates that the source directory should have
#   all files hashed instead of querying the source control system. This is used for
#   certain small, in-tree directories where we don't want them fingerprinted from
#   TheRock's commit but based on content.
# ADDITIONAL_SOURCE_INPUTS: Additional source directories read directly by this sub-project.
#   Relative paths are resolved against the declaring CMake source directory.
#   Each directory uses the usual source identity helper (sibling .smrev or Git),
#   independently of FPRINT_SOURCE_HASH for the primary source directory. A missing
#   directory or invalid identity invalidates the sub-project fingerprint. These
#   are source inputs, not BUILD_DEPS/RUNTIME_DEPS or build-order edges. See
#   "Sources outside the sub-project directory" in docs/development/build_system.md.
function(therock_cmake_subproject_declare target_name)
  cmake_parse_arguments(
    PARSE_ARGV 1 ARG
    "ACTIVATE;USE_DIST_AMDGPU_TARGETS;USE_TEST_AMDGPU_TARGETS;DISABLE_AMDGPU_TARGETS;EXCLUDE_FROM_ALL;BACKGROUND_BUILD;NO_MERGE_COMPILE_COMMANDS;OUTPUT_ON_FAILURE;NO_INSTALL_RPATH;FPRINT_SOURCE_HASH"
    "EXTERNAL_SOURCE_DIR;BINARY_DIR;DIR_PREFIX;INSTALL_DESTINATION;COMPILER_TOOLCHAIN;EXTERNAL_C_COMPILER;EXTERNAL_CXX_COMPILER;INTERFACE_PROGRAM_DIRS;CMAKE_LISTS_RELPATH;INTERFACE_PKG_CONFIG_DIRS;INSTALL_RPATH_EXECUTABLE_DIR;INSTALL_RPATH_LIBRARY_DIR;LOGICAL_TARGET_NAME;FPRINT_SOURCE_DIR"
    "BUILD_DEPS;RUNTIME_DEPS;ADDITIONAL_SOURCE_INPUTS;CMAKE_ARGS;CMAKE_INCLUDES;INTERFACE_INCLUDE_DIRS;INTERFACE_LINK_DIRS;IGNORE_PACKAGES;EXTRA_DEPENDS;INSTALL_RPATH_DIRS;INTERFACE_INSTALL_RPATH_DIRS;DEFAULT_GPU_TARGETS;FPRINT_FILE_GLOBS;INSTALL_OPTIONAL_COMPONENTS;INSTALL_DISTRIBUTION;HARDENING_DEFERRED"
  )
  if(TARGET "${target_name}")
    message(FATAL_ERROR "Cannot declare subproject '${target_name}': a target with that name already exists")
  endif()
  if(NOT ARG_LOGICAL_TARGET_NAME)
    set(ARG_LOGICAL_TARGET_NAME "${target_name}")
  endif()

  cmake_path(IS_ABSOLUTE ARG_EXTERNAL_SOURCE_DIR _source_is_absolute)
  if(_source_is_absolute)
    if(NOT ARG_BINARY_DIR)
      # TODO: Swap these lines once moved.
      set(ARG_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}")
      # message(FATAL_ERROR "If specifying an absolute SOURCE_DIR, BINARY_DIR must be specified")
    endif()
  else()
    if(NOT ARG_BINARY_DIR)
      set(ARG_BINARY_DIR "${ARG_EXTERNAL_SOURCE_DIR}")
    endif()
    cmake_path(ABSOLUTE_PATH ARG_EXTERNAL_SOURCE_DIR)
    cmake_path(ABSOLUTE_PATH ARG_BINARY_DIR BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  endif()

  set(_cmake_source_dir "${ARG_EXTERNAL_SOURCE_DIR}")
  if(ARG_CMAKE_LISTS_RELPATH)
    cmake_path(APPEND _cmake_source_dir "${ARG_CMAKE_LISTS_RELPATH}")
  endif()

  set(_additional_source_inputs "${ARG_ADDITIONAL_SOURCE_INPUTS}")
  _therock_cmake_subproject_absolutize(_additional_source_inputs "${CMAKE_CURRENT_SOURCE_DIR}")
  # The same directory may be named twice (for example once relative, once
  # through a variable); count it once so the fingerprint does not depend on it.
  list(REMOVE_DUPLICATES _additional_source_inputs)

  message(STATUS "Including subproject ${target_name} (from ${_cmake_source_dir})")
  add_custom_target("${target_name}" COMMENT "Top level target to build the ${target_name} sub-project")

  # Build directory.
  set(_binary_dir "${ARG_BINARY_DIR}/${ARG_DIR_PREFIX}build")
  make_directory("${_binary_dir}")

  # Stage directory.
  set(_stage_dir "${ARG_BINARY_DIR}/${ARG_DIR_PREFIX}stage")
  make_directory("${_stage_dir}")
  file(TOUCH "${ARG_BINARY_DIR}/.${ARG_DIR_PREFIX}stage.marker")

  # Dist directory.
  set(_dist_dir "${ARG_BINARY_DIR}/${ARG_DIR_PREFIX}dist")
  make_directory("${_dist_dir}")

  # Stamp directory.
  set(_stamp_dir "${ARG_BINARY_DIR}/${ARG_DIR_PREFIX}stamp")
  make_directory("${_stamp_dir}")

  # Prefix directory.
  set(_prefix_dir "${ARG_BINARY_DIR}/${ARG_DIR_PREFIX}prefix")
  make_directory("${_prefix_dir}")

  # Collect transitive requirements from runtime and build deps.
  # Include, link, program, pkgconfig and configure depends are derived transitively
  # from build and runtime deps. RPATH and transitive runtime deps are only
  # collected from runtime deps.
  _therock_cmake_subproject_collect_build_deps(
      _private_include_dirs
      _private_link_dirs
      _private_program_dirs
      _private_pkg_config_dirs
      _transitive_configure_depend_files
      ${ARG_RUNTIME_DEPS} ${ARG_BUILD_DEPS})
  _therock_cmake_subproject_collect_runtime_deps(
      _interface_install_rpath_dirs
      _transitive_runtime_deps
      ${ARG_RUNTIME_DEPS})

  # Include dirs
  set(_declared_include_dirs "${ARG_INTERFACE_INCLUDE_DIRS}")
  _therock_cmake_subproject_absolutize(_declared_include_dirs "${_stage_dir}")
  set(_interface_include_dirs ${_private_include_dirs} ${_declared_include_dirs})

  # Link dirs
  set(_declared_link_dirs "${ARG_INTERFACE_LINK_DIRS}")
  _therock_cmake_subproject_absolutize(_declared_link_dirs "${_stage_dir}")
  # The link dirs that we advertise combine interface link dirs of runtime deps
  # and any that we declared.
  set(_interface_link_dirs ${_private_link_dirs} ${_declared_link_dirs})

  # Program dirs
  # Collect program dirs from explicit args and RUNTIME_DEPS.
  set(_declared_program_dirs "${ARG_INTERFACE_PROGRAM_DIRS}")
  _therock_cmake_subproject_absolutize(_declared_program_dirs "${_dist_dir}")
  # The program dirs that we advertise combine interface program dirs of
  # runtime deps and any that we declared.
  set(_interface_program_dirs ${_private_program_dirs} ${_declared_program_dirs})

  # PkgConfig dirs
  set(_declared_pkg_config_dirs "${ARG_INTERFACE_PKG_CONFIG_DIRS}")
  _therock_cmake_subproject_absolutize(_declared_pkg_config_dirs "${_stage_dir}")
  set(_interface_pkg_config_dirs ${_private_pkg_config_dirs} ${_declared_pkg_config_dirs})

  # Install RPATH dirs.
  set(_interface_install_rpath_dirs ${_interface_install_rpath_dirs} ${ARG_INTERFACE_INSTALL_RPATH_DIRS})
  set(_private_install_rpath_dirs ${ARG_INSTALL_RPATH_DIRS} ${_interface_install_rpath_dirs})

  # Dedup transitives.
  list(REMOVE_DUPLICATES _private_include_dirs)
  list(REMOVE_DUPLICATES _interface_include_dirs)
  list(REMOVE_DUPLICATES _private_link_dirs)
  list(REMOVE_DUPLICATES _interface_link_dirs)
  list(REMOVE_DUPLICATES _private_program_dirs)
  list(REMOVE_DUPLICATES _interface_program_dirs)
  list(REMOVE_DUPLICATES _transitive_runtime_deps)
  list(REMOVE_DUPLICATES _transitive_configure_depend_files)
  list(REMOVE_DUPLICATES _private_pkg_config_dirs)
  list(REMOVE_DUPLICATES _interface_pkg_config_dirs)
  list(REMOVE_DUPLICATES _interface_install_rpath_dirs)
  list(REMOVE_DUPLICATES _private_install_rpath_dirs)

  # RPATH Executable and Library dir.
  if(NOT ARG_INSTALL_RPATH_EXECUTABLE_DIR)
    if(ARG_INSTALL_DESTINATION)
      set(ARG_INSTALL_RPATH_EXECUTABLE_DIR ARG_INSTALL_DESTINATION)
      cmake_path(APPEND ARG_INSTALL_RPATH_EXECUTABLE_DIR "bin")
    else()
      set(ARG_INSTALL_RPATH_EXECUTABLE_DIR "bin")
    endif()
  endif()
  if(NOT ARG_INSTALL_RPATH_LIBRARY_DIR)
    if(ARG_INSTALL_DESTINATION)
      set(ARG_INSTALL_RPATH_LIBRARY_DIR ARG_INSTALL_DESTINATION)
      cmake_path(APPEND ARG_INSTALL_RPATH_EXECUTABLE_DIR "lib")
    else()
      set(ARG_INSTALL_RPATH_LIBRARY_DIR "lib")
    endif()
  endif()

  # Build pool determination.
  set(_build_pool)
  if(ARG_BACKGROUND_BUILD)
    set(_build_pool "therock_background")
  endif()

  # GPU Targets.
  if(ARG_DISABLE_AMDGPU_TARGETS)
    set(_gpu_targets)
  elseif(ARG_USE_TEST_AMDGPU_TARGETS)
    set(_gpu_targets "${THEROCK_TEST_AMDGPU_TARGETS}")
  elseif(ARG_USE_DIST_AMDGPU_TARGETS)
    set(_gpu_targets "${THEROCK_DIST_AMDGPU_TARGETS}")
  else()
    set(_gpu_targets "${THEROCK_AMDGPU_TARGETS}")
  endif()

  set_target_properties("${target_name}" PROPERTIES
    THEROCK_LOGICAL_TARGET_NAME "${ARG_LOGICAL_TARGET_NAME}"
    THEROCK_SUBPROJECT cmake
    THEROCK_BUILD_POOL "${_build_pool}"
    THEROCK_AMDGPU_TARGETS "${_gpu_targets}"
    THEROCK_DEFAULT_GPU_TARGETS "${ARG_DEFAULT_GPU_TARGETS}"
    THEROCK_DISABLE_AMDGPU_TARGETS "${ARG_DISABLE_AMDGPU_TARGETS}"
    THEROCK_EXCLUDE_FROM_ALL "${ARG_EXCLUDE_FROM_ALL}"
    THEROCK_NO_MERGE_COMPILE_COMMANDS "${ARG_NO_MERGE_COMPILE_COMMANDS}"
    THEROCK_EXTERNAL_SOURCE_DIR "${ARG_EXTERNAL_SOURCE_DIR}"
    THEROCK_BINARY_DIR "${_binary_dir}"
    THEROCK_DIST_DIR "${_dist_dir}"
    THEROCK_STAGE_DIR "${_stage_dir}"
    THEROCK_INSTALL_DESTINATION "${ARG_INSTALL_DESTINATION}"
    THEROCK_STAMP_DIR "${_stamp_dir}"
    THEROCK_PREFIX_DIR "${_prefix_dir}"
    THEROCK_CMAKE_SOURCE_DIR "${_cmake_source_dir}"
    THEROCK_CMAKE_PROJECT_INIT_FILE "${ARG_BINARY_DIR}/${ARG_BUILD_DIR}_init.cmake"
    THEROCK_CMAKE_PROJECT_TOOLCHAIN_FILE "${ARG_BINARY_DIR}/${ARG_BUILD_DIR}_toolchain.cmake"
    THEROCK_CMAKE_ARGS "${ARG_CMAKE_ARGS}"
    THEROCK_CMAKE_INCLUDES "${ARG_CMAKE_INCLUDES}"
    THEROCK_HARDENING_DEFERRED "${ARG_HARDENING_DEFERRED}"
    # Non-transitive build deps.
    THEROCK_BUILD_DEPS "${ARG_BUILD_DEPS}"
    # Transitive runtime deps.
    THEROCK_RUNTIME_DEPS "${_transitive_runtime_deps}"
    # Include dirs that this project compiles with.
    THEROCK_PRIVATE_INCLUDE_DIRS "${_private_include_dirs}"
    # Include dirs that are advertised to dependents.
    THEROCK_INTERFACE_INCLUDE_DIRS "${_interface_include_dirs}"
    # That this project compiles with.
    THEROCK_PRIVATE_LINK_DIRS "${_private_link_dirs}"
    # Link dirs that are advertised to dependents
    THEROCK_INTERFACE_LINK_DIRS "${_interface_link_dirs}"
    # PkgConfig directories that this project must use.
    THEROCK_PRIVATE_PKG_CONFIG_DIRS "${_private_pkg_config_dirs}"
    # Directories that sub-projects must add to their PKG_CONFIG_PATH.
    THEROCK_INTERFACE_PKG_CONFIG_DIRS "${_interface_pkg_config_dirs}"
    # Program dirs that this sub-project must configure with.
    THEROCK_PRIVATE_PROGRAM_DIRS "${_private_program_dirs}"
    # Program dirs that are advertised to dependents.
    THEROCK_INTERFACE_PROGRAM_DIRS "${_interface_program_dirs}"
    THEROCK_IGNORE_PACKAGES "${ARG_IGNORE_PACKAGES}"
    THEROCK_COMPILER_TOOLCHAIN "${ARG_COMPILER_TOOLCHAIN}"
    THEROCK_EXTERNAL_C_COMPILER "${ARG_EXTERNAL_C_COMPILER}"
    THEROCK_EXTERNAL_CXX_COMPILER "${ARG_EXTERNAL_CXX_COMPILER}"
    # Any extra depend files that must be added to the configure phase of dependents.
    THEROCK_INTERFACE_CONFIGURE_DEPEND_FILES "${_transitive_configure_depend_files}"
    THEROCK_EXTRA_DEPENDS "${ARG_EXTRA_DEPENDS}"
    THEROCK_OUTPUT_ON_FAILURE "${ARG_OUTPUT_ON_FAILURE}"
    THEROCK_OPTIONAL_INSTALL_COMPONENTS "${ARG_INSTALL_OPTIONAL_COMPONENTS}"
    THEROCK_INSTALL_DISTRIBUTION "${ARG_INSTALL_DISTRIBUTION}"

    # RPATH
    THEROCK_NO_INSTALL_RPATH "${ARG_NO_INSTALL_RPATH}"
    THEROCK_INTERFACE_INSTALL_RPATH_DIRS "${_interface_install_rpath_dirs}"
    THEROCK_PRIVATE_INSTALL_RPATH_DIRS "${_private_install_rpath_dirs}"
    THEROCK_INSTALL_RPATH_EXECUTABLE_DIR "${ARG_INSTALL_RPATH_EXECUTABLE_DIR}"
    THEROCK_INSTALL_RPATH_LIBRARY_DIR "${ARG_INSTALL_RPATH_LIBRARY_DIR}"

    # Fingeprinting
    THEROCK_FPRINT_SOURCE_DIR "${ARG_FPRINT_SOURCE_DIR}"
    THEROCK_FPRINT_FILE_GLOBS "${ARG_FPRINT_FILE_GLOBS}"
    THEROCK_FPRINT_SOURCE_HASH "${ARG_FPRINT_SOURCE_HASH}"
    THEROCK_ADDITIONAL_SOURCE_INPUTS "${_additional_source_inputs}"
  )

  # Record direct-consumer edges for the consumer graph emitted by
  # therock_emit_consumer_graph(). The compiler is a dependency too, but is
  # declared via COMPILER_TOOLCHAIN rather than BUILD_DEPS/RUNTIME_DEPS.
  set_property(GLOBAL APPEND PROPERTY THEROCK_ALL_SUBPROJECTS "${target_name}")
  set(_consumer_deps ${ARG_BUILD_DEPS} ${ARG_RUNTIME_DEPS})
  therock_compiler_toolchain_subproject(_toolchain_dep "${ARG_COMPILER_TOOLCHAIN}")
  if(_toolchain_dep)
    list(APPEND _consumer_deps "${_toolchain_dep}")
  endif()
  foreach(_dep IN LISTS _consumer_deps)
    if(NOT _dep STREQUAL target_name)  # a project is never its own consumer
      set_property(GLOBAL APPEND PROPERTY "THEROCK_DIRECT_CONSUMERS_OF_${_dep}" "${target_name}")
    endif()
  endforeach()

  if(ARG_ACTIVATE)
    therock_cmake_subproject_activate("${target_name}")
  endif()
endfunction()

# therock_cmake_subproject_provide_package
# Declares that a subproject provides a given package which should be findable
# with `find_package(package_name)` at the given path relative to its install
# directory.
function(therock_cmake_subproject_provide_package target_name package_name relative_path)
string(APPEND CMAKE_MESSAGE_INDENT "  ")
get_property(existing_packages GLOBAL PROPERTY THEROCK_ALL_PROVIDED_PACKAGES)
  if("${package_name}" IN_LIST existing_packages)
    message(SEND_ERROR "Duplicate package provided by ${target_name}: ${package_name}")
  endif()
  set_property(GLOBAL APPEND PROPERTY THEROCK_ALL_PROVIDED_PACKAGES "${package_name}")

  get_target_property(_existing_packages "${target_name}" THEROCK_PROVIDE_PACKAGES)
  if(${package_name} IN_LIST _existing_packages)
    message(FATAL_ERROR "Package defined multiple times on sub-project ${target_name}: ${package_name}")
  endif()
  set_property(TARGET "${target_name}" APPEND PROPERTY THEROCK_PROVIDE_PACKAGES "${package_name}")
  set(_relpath_name THEROCK_PACKAGE_RELPATH_${package_name})
  set_property(TARGET "${target_name}" PROPERTY ${_relpath_name} "${relative_path}")
  if(THEROCK_VERBOSE)
    message(STATUS "PROVIDE ${package_name} = ${relative_path} (from ${target_name})")
  endif()
endfunction()

# therock_cmake_subproject_require_program
# Requires that find_program finds a named program at super-project configure time.
# This is to avoid downstream errors that would otherwise only show up at build time.
# Only to be used by programs that must exist on the host in order to build. Programs
# that are built as part of the project are resolved internally.
function(therock_cmake_subproject_require_host_program target_name)
  _therock_assert_is_cmake_subproject("${target_name}")
  foreach(prog IN LISTS ARGN)
    find_program(found "${prog}" OPTIONAL)
    if(NOT found)
      message(FATAL_ERROR "Building sub-project ${target_name} requires program '${prog}' on the system path but it is not found")
    endif()
  endforeach()
endfunction()

# therock_cmake_subproject_activate
# If using multi-step setup (i.e. without 'ACTIVATE' on the declare), then this
# must be called once all configuration is complete.
function(therock_cmake_subproject_activate target_name)
  _therock_assert_is_cmake_subproject("${target_name}")

  # Get properties.
  get_target_property(_binary_dir "${target_name}" THEROCK_BINARY_DIR)
  get_target_property(_build_deps "${target_name}" THEROCK_BUILD_DEPS)
  get_target_property(_build_pool "${target_name}" THEROCK_BUILD_POOL)
  get_target_property(_compiler_toolchain "${target_name}" THEROCK_COMPILER_TOOLCHAIN)
  get_target_property(_transitive_configure_depend_files "${target_name}" THEROCK_INTERFACE_CONFIGURE_DEPEND_FILES)
  get_target_property(_dist_dir "${target_name}" THEROCK_DIST_DIR)
  get_target_property(_runtime_deps "${target_name}" THEROCK_RUNTIME_DEPS)
  get_target_property(_cmake_args "${target_name}" THEROCK_CMAKE_ARGS)
  get_target_property(_cmake_includes "${target_name}" THEROCK_CMAKE_INCLUDES)
  get_target_property(_cmake_project_init_file "${target_name}" THEROCK_CMAKE_PROJECT_INIT_FILE)
  get_target_property(_cmake_project_toolchain_file "${target_name}" THEROCK_CMAKE_PROJECT_TOOLCHAIN_FILE)
  get_target_property(_cmake_source_dir "${target_name}" THEROCK_CMAKE_SOURCE_DIR)
  get_target_property(_exclude_from_all "${target_name}" THEROCK_EXCLUDE_FROM_ALL)
  get_target_property(_external_source_dir "${target_name}" THEROCK_EXTERNAL_SOURCE_DIR)
  get_target_property(_extra_depends "${target_name}" THEROCK_EXTRA_DEPENDS)
  get_target_property(_ignore_packages "${target_name}" THEROCK_IGNORE_PACKAGES)
  get_target_property(_install_destination "${target_name}" THEROCK_INSTALL_DESTINATION)
  get_target_property(_no_merge_compile_commands "${target_name}" THEROCK_NO_MERGE_COMPILE_COMMANDS)
  get_target_property(_private_include_dirs "${target_name}" THEROCK_PRIVATE_INCLUDE_DIRS)
  get_target_property(_private_link_dirs "${target_name}" THEROCK_PRIVATE_LINK_DIRS)
  get_target_property(_private_pkg_config_dirs "${target_name}" THEROCK_PRIVATE_PKG_CONFIG_DIRS)
  get_target_property(_private_program_dirs "${target_name}" THEROCK_PRIVATE_PROGRAM_DIRS)
  get_target_property(_stage_dir "${target_name}" THEROCK_STAGE_DIR)
  get_target_property(_sources "${target_name}" SOURCES)
  get_target_property(_stamp_dir "${target_name}" THEROCK_STAMP_DIR)
  get_target_property(_prefix_dir "${target_name}" THEROCK_PREFIX_DIR)
  get_target_property(_output_on_failure "${target_name}" THEROCK_OUTPUT_ON_FAILURE)
  get_target_property(_logical_target_name "${target_name}" THEROCK_LOGICAL_TARGET_NAME)
  get_target_property(_hardening_deferred_builds "${target_name}" THEROCK_HARDENING_DEFERRED)
  get_target_property(_optional_install_components "${target_name}" THEROCK_OPTIONAL_INSTALL_COMPONENTS)
  get_target_property(_install_distribution "${target_name}" THEROCK_INSTALL_DISTRIBUTION)
  if(NOT _install_distribution OR _install_distribution STREQUAL "THEROCK_INSTALL_DISTRIBUTION-NOTFOUND")
    set(_install_distribution "")
  endif()
  # Allow -Damd-llvm_INSTALL_DISTRIBUTION="compiler;runtimes" style overrides.
  if(DEFINED ${target_name}_INSTALL_DISTRIBUTION)
    set(_install_distribution "${${target_name}_INSTALL_DISTRIBUTION}")
  endif()
  set(_install_distributions ${_install_distribution})
  list(REMOVE_ITEM _install_distributions "")

  # RPATH properties: just mirror these to same named variables because we just
  # mirror them syntactically into the subprojet..
  get_target_property(THEROCK_NO_INSTALL_RPATH "${target_name}" THEROCK_NO_INSTALL_RPATH)
  get_target_property(THEROCK_INTERFACE_INSTALL_RPATH_DIRS "${target_name}" THEROCK_INTERFACE_INSTALL_RPATH_DIRS)
  get_target_property(THEROCK_PRIVATE_INSTALL_RPATH_DIRS "${target_name}" THEROCK_PRIVATE_INSTALL_RPATH_DIRS)
  get_target_property(THEROCK_INSTALL_RPATH_EXECUTABLE_DIR "${target_name}" THEROCK_INSTALL_RPATH_EXECUTABLE_DIR)
  get_target_property(THEROCK_INSTALL_RPATH_LIBRARY_DIR "${target_name}" THEROCK_INSTALL_RPATH_LIBRARY_DIR)

  # Fingerprint properties.
  get_target_property(_fprint_source_dir "${target_name}" THEROCK_FPRINT_SOURCE_DIR)
  get_target_property(_fprint_file_globs "${target_name}" THEROCK_FPRINT_FILE_GLOBS)
  get_target_property(_fprint_source_hash "${target_name}" THEROCK_FPRINT_SOURCE_HASH)
  get_target_property(_additional_source_inputs "${target_name}" THEROCK_ADDITIONAL_SOURCE_INPUTS)
  if(NOT _fprint_source_dir)
    set(_fprint_source_dir "${_external_source_dir}")
  endif()

  # Stamp file paths.
  set(_configure_stamp_file "${_stamp_dir}/configure.stamp")
  set(_build_stamp_file "${_stamp_dir}/build.stamp")
  set(_stage_stamp_file "${_stamp_dir}/stage.stamp")

  # Handle optional properties.
  if(NOT _sources)
    set(_sources)
  endif()

  # Defaults.
  set(_configure_comment_suffix)
  set(_build_comment_suffix)

  # Fingerprint management.
  # List of files and content that participates in fingerprinting.
  set(_fprint_is_valid TRUE)
  set(_fprint_files)
  set(_fprint_content)
  if(NOT _fprint_source_hash)
    _therock_subproject_fprint_source_dir(_fprint_src "${_fprint_source_dir}")
    if(_fprint_src)
      list(APPEND _fprint_content "SOURCE=${_fprint_src}")
    else()
      set(_fprint_is_valid FALSE)
    endif()
  else()
    file(GLOB_RECURSE _fprint_source_globs "${_fprint_source_dir}/*")
    list(APPEND _fprint_files ${_fprint_source_globs})
  endif()
  # Include sources outside the primary source directory, also for prebuilts.
  foreach(_additional_source_input IN LISTS _additional_source_inputs)
    set(_additional_source_input_fprint)
    if(IS_DIRECTORY "${_additional_source_input}")
      _therock_subproject_fprint_source_dir(_additional_source_input_fprint "${_additional_source_input}")
    endif()
    if(_additional_source_input_fprint)
      cmake_path(RELATIVE_PATH _additional_source_input BASE_DIRECTORY "${THEROCK_SOURCE_DIR}"
        OUTPUT_VARIABLE _additional_source_input_relative)
      # RELATIVE_PATH is empty when the input is on another Windows drive than
      # the source directory; hash the absolute path then, so different inputs
      # keep different hashes.
      if(_additional_source_input_relative STREQUAL "")
        set(_additional_source_input_relative "${_additional_source_input}")
      endif()
      # Hash the path and identity separately to preserve their boundaries,
      # including when a marker contains newlines or CMake list separators.
      string(SHA256 _additional_source_input_path_hash "${_additional_source_input_relative}")
      string(SHA256 _additional_source_input_identity_hash "${_additional_source_input_fprint}")
      list(APPEND _fprint_content
        "SOURCE_DEP_V1=${_additional_source_input_path_hash}:${_additional_source_input_identity_hash}")
    else()
      set(_fprint_is_valid FALSE)
      if(THEROCK_VERBOSE)
        message(STATUS "  FPRINT invalid: cannot resolve additional source input '${_additional_source_input}'")
      endif()
    endif()
  endforeach()
  if(_fprint_file_globs)
    file(GLOB_RECURSE _fprint_file_globs_resolved ${_fprint_file_globs})
    list(APPEND _fprint_files ${_fprint_file_globs_resolved})
  endif()

  # Detect pre/post hooks.
  set(_pre_hook_path "${CMAKE_CURRENT_SOURCE_DIR}/pre_hook_${_logical_target_name}.cmake")
  if(EXISTS "${_pre_hook_path}")
    list(APPEND _fprint_files "${_pre_hook_path}")
  else()
    set(_pre_hook_path)
  endif()
  set(_post_hook_path "${CMAKE_CURRENT_SOURCE_DIR}/post_hook_${_logical_target_name}.cmake")
  if(EXISTS "${_post_hook_path}")
    list(APPEND _fprint_files "${_post_hook_path}")
  else()
    set(_post_hook_path)
  endif()

  set(_hardening_module
    "${THEROCK_SOURCE_DIR}/cmake/therock_compiler_hardening.cmake"
  )
  therock_is_hardening_excluded_subproject(
    _hardening_excluded "${target_name}"
  )
  list(APPEND _fprint_files "${_hardening_module}")

  # Report transitive runtime deps.
  if(_runtime_deps AND THEROCK_VERBOSE)
    list(JOIN _runtime_deps " " _runtime_deps_pretty)
    message(STATUS "  RUNTIME_DEPS: ${_runtime_deps_pretty}")
  endif()

  get_property(_mirror_cmake_vars GLOBAL PROPERTY THEROCK_DEFAULT_CMAKE_VARS)

  # Pairs of arguments for a `cmake -E env` command to run before each
  # subproject build or configure command.
  # https://cmake.org/cmake/help/latest/manual/cmake.1.html#cmdoption-cmake-E-arg-env
  # TODO: split into 'build' and 'configure'? Keeping them in sync seems useful.
  _therock_cmake_subproject_build_env_pairs(_build_env_pairs)

  # Handle compiler toolchain.
  set(_compiler_toolchain_addl_depends)
  set(_compiler_toolchain_init_contents)
  _therock_cmake_subproject_setup_toolchain("${target_name}"
    "${_compiler_toolchain}" "${_cmake_project_toolchain_file}")
  list(APPEND _fprint_content "_toolchain.cmake=${_compiler_toolchain_fprint}")

  # Customize any other super-project CMake variables that are captured by
  # _init.cmake.
  if(_private_program_dirs)
    set(CMAKE_PROGRAM_PATH ${_private_program_dirs} ${CMAKE_PROGRAM_PATH})
    if(THEROCK_VERBOSE)
      foreach(_message_contents ${_private_program_dirs})
        message(STATUS "  PROGRAM_DIR: ${_message_contents}")
      endforeach()
    endif()
  endif()

  # Generate the project_init.cmake
  # Only these explicitly typed path values receive build-relative identities
  # in the fingerprint rendering. Flags and other strings remain verbatim.
  set(_init_fprint_path_vars
    _build_stamp_file
    _stage_stamp_file
    ROCM_BUILD_FLAGS_STATE_FILE
    THEROCK_BINARY_DIR
    CMAKE_PROGRAM_PATH
    _prefix_dir
    _private_pkg_config_dirs
  )
  set(_dep_provider_file)
  if(_build_deps OR _runtime_deps)
    set(_dep_provider_file "${THEROCK_SOURCE_DIR}/cmake/therock_subproject_dep_provider.cmake")
    list(APPEND _fprint_files "${_dep_provider_file}")

    # Get sub-project dep content.
    foreach(_dep_target ${_build_deps} ${_runtime_deps})
      get_target_property(_dep_fprint "${_dep_target}" THEROCK_FPRINT)
      if(_dep_fprint)
        list(APPEND _fprint_content "DEP ${_dep_target}=${_dep_fprint}")
      else()
        set(_fprint_is_valid FALSE)
        if(THEROCK_VERBOSE)
          message(STATUS "  DEP FPRINT INVALID: ${_dep_target}")
        endif()
      endif()
    endforeach()
  endif()

  set(_init_contents)
  string(APPEND _init_contents "set(THEROCK_PRIVATE_BUILD_RPATH_DIRS)\n")
  string(APPEND _init_contents "set(THEROCK_BUILD_STAMP_FILE \"@_build_stamp_file@\")\n")
  string(APPEND _init_contents "set(THEROCK_STAGE_STAMP_FILE \"@_stage_stamp_file@\")\n")
  string(APPEND _init_contents "set(THEROCK_SUBPROJECT_TARGET \"@target_name@\")\n")
  string(APPEND _init_contents
    "set(THEROCK_HARDENING_EXCLUDED @_hardening_excluded@)\n"
    "include(\"@_hardening_module@\")\n"
  )
  string(APPEND _init_contents
    "set(ROCM_BUILD_FLAGS_STATE_FILE \"@ROCM_BUILD_FLAGS_STATE_FILE@\")\n")

  # Support generator expressions in install CODE
  # We rely on this for debug symbol separation and some of our very old projects
  # have a CMake minver < 3.14, defaulting them to OLD. Unfortunately, this policy
  # must be set globally vs in a block scope to have effect.
  string(APPEND _init_contents "cmake_policy(SET CMP0087 NEW)\n")
  foreach(_var_name ${_mirror_cmake_vars})
    string(APPEND _init_contents "set(${_var_name} \"@${_var_name}@\" CACHE STRING \"\" FORCE)\n")
  endforeach()
  # Process dependencies. We process runtime deps first so that they take precedence
  # over build deps (first wins). Both come from the dist directory because if
  # build tools are needed from them, only the dist dir is guaranteed to have
  # all runtime deps met.
  string(APPEND _init_contents "set(THEROCK_PROVIDED_PACKAGES)\n")
  set(_deps_contents)
  set(_deps_provided)
  _therock_cmake_subproject_setup_deps(_deps_contents _deps_provided THEROCK_DIST_DIR ${_runtime_deps})
  _therock_cmake_subproject_setup_deps(_deps_contents _deps_provided THEROCK_DIST_DIR ${_build_deps})

  string(APPEND _init_contents "${_deps_contents}")
  string(APPEND _init_contents "set(THEROCK_IGNORE_PACKAGES \"@_ignore_packages@\")\n")
  string(APPEND _init_contents "list(PREPEND CMAKE_MODULE_PATH \"${THEROCK_SOURCE_DIR}/cmake/finders\")\n")
  string(APPEND _init_contents "list(PREPEND CMAKE_PREFIX_PATH \"@_prefix_dir@\")\n")
  get_property(_all_provided_packages GLOBAL PROPERTY THEROCK_ALL_PROVIDED_PACKAGES)
  string(APPEND _init_contents "set(THEROCK_STRICT_PROVIDED_PACKAGES \"@_all_provided_packages@\")\n")

  # Disable the CMake package registry within sub-projects. Correct super-project
  # resolution goes through the dependency provider and trampoline configs on
  # CMAKE_PREFIX_PATH, never the registry. Leaving the registry enabled lets an
  # undeclared find_package() latch onto a stray build tree recorded by a sibling
  # sub-project's export(PACKAGE) (see the system-fallback path in
  # therock_subproject_dep_provider.cmake). Gated on the same switch as the safe
  # dependency provider so that disabling it restores full stock find_package()
  # behavior.
  string(APPEND _init_contents "if(THEROCK_USE_SAFE_DEPENDENCY_PROVIDER)\n")
  string(APPEND _init_contents "  set(CMAKE_FIND_USE_PACKAGE_REGISTRY OFF)\n")
  string(APPEND _init_contents "  set(CMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY OFF)\n")
  string(APPEND _init_contents "  set(CMAKE_EXPORT_NO_PACKAGE_REGISTRY ON)\n")
  string(APPEND _init_contents "endif()\n")

  # Include dirs.
  foreach(_private_include_dir ${_private_include_dirs})
    if(THEROCK_VERBOSE)
      message(STATUS "  INCLUDE_DIR: ${_private_include_dir}")
    endif()
    _therock_subproject_template_path(_include_ref _init_fprint_path_vars "${_private_include_dir}")
    string(APPEND _init_contents "include_directories(BEFORE \"${_include_ref}\")\n")
    string(APPEND _init_contents "list(PREPEND CMAKE_REQUIRED_INCLUDES \"${_include_ref}\")\n")
    string(APPEND _init_contents "list(APPEND THEROCK_SUPERPROJECT_INCLUDE_DIRS \"${_include_ref}\")\n")
  endforeach()

  # Link dirs.
  foreach(_private_link_dir ${_private_link_dirs})
    if(THEROCK_VERBOSE)
      message(STATUS "  LINK_DIR: ${_private_link_dir}")
    endif()
    _therock_subproject_template_path(_link_ref _init_fprint_path_vars "${_private_link_dir}")
    # Make the link dir visible to CMake find_library.
    string(APPEND _init_contents "list(APPEND CMAKE_LIBRARY_PATH \"${_link_ref}\")\n")
    if(NOT MSVC)
      # The normal way.
      string(APPEND _init_contents "string(APPEND CMAKE_EXE_LINKER_FLAGS \" -L${_link_ref} -Wl,-rpath-link,${_link_ref}\")\n")
      string(APPEND _init_contents "string(APPEND CMAKE_SHARED_LINKER_FLAGS \" -L${_link_ref} -Wl,-rpath-link,${_link_ref}\")\n")
    elseif(_compiler_toolchain STREQUAL "amd-llvm" OR _compiler_toolchain STREQUAL "amd-hip"
           OR _compiler_toolchain STREQUAL "host-gnu")
      # Windows with a toolchain that takes gcc-style flags: the clang
      # toolchains and an external GNU one.  -rpath-link
      # is omitted because it is an ELF concept: lld-link warns that it is an
      # unknown argument, and a PE-targeting GNU ld has no use for it either.
      string(APPEND _init_contents "string(APPEND CMAKE_EXE_LINKER_FLAGS \" -L${_link_ref} \")\n")
      string(APPEND _init_contents "string(APPEND CMAKE_SHARED_LINKER_FLAGS \" -L${_link_ref} \")\n")
    else()
      # The MSVC way.
      string(APPEND _init_contents "string(APPEND CMAKE_EXE_LINKER_FLAGS \" /LIBPATH:${_link_ref}\")\n")
      string(APPEND _init_contents "string(APPEND CMAKE_SHARED_LINKER_FLAGS \" /LIBPATH:${_link_ref}\")\n")
    endif()
  endforeach()

  if(THEROCK_VERBOSE AND _private_pkg_config_dirs)
    message(STATUS "  PKG_CONFIG_DIRS: ${_private_pkg_config_dirs}")
  endif()
  string(APPEND _init_contents "set(THEROCK_PKG_CONFIG_DIRS \"@_private_pkg_config_dirs@\")\n")

  string(APPEND _init_contents "${_compiler_toolchain_init_contents}")

  # Enable reproducible builds on Windows. /Brepro makes the linker (both
  # MSVC link.exe and lld-link) zero out timestamps in PE headers, producing
  # deterministic output.
  if(WIN32)
    string(APPEND _init_contents "add_link_options(\"LINKER:/Brepro\")\n")
  endif()

  if(_dep_provider_file)
    string(APPEND _init_contents "include(${_dep_provider_file})\n")
  endif()
  if(_pre_hook_path)
    string(APPEND _init_contents "include(@_pre_hook_path@)\n")
  endif()
  string(APPEND _init_contents "set(THEROCK_USER_POST_HOOK)\n")
  if(_post_hook_path)
    string(APPEND _init_contents "set(THEROCK_USER_POST_HOOK \"@_post_hook_path@\")\n")
  endif()
  set(_global_post_include "${THEROCK_SOURCE_DIR}/cmake/therock_global_post_subproject.cmake")
  list(APPEND _fprint_files "${_global_post_include}")
  string(APPEND _init_contents "cmake_language(DEFER CALL include \"@_global_post_include@\")\n")
  foreach(_addl_cmake_include ${_cmake_includes})
    if(NOT IS_ABSOLUTE)
      find_path(_addl_cmake_include_path "${addl_cmake_include}" NO_CACHE NO_DEFAULT_PATH PATHS ${CMAKE_MODULE_PATH} REQUIRED)
      cmake_path(ABSOLUTE_PATH _addl_cmake_include BASE_DIRECTORY "${_addl_cmake_include_path}")
    endif()
    string(APPEND _init_contents "include(\"${_addl_cmake_include}\")\n")
  endforeach()

  # Flag system: inject flag-controlled variables and defines.
  _therock_get_flag_init_contents(_flag_init_contents "${target_name}")
  string(APPEND _init_contents "${_flag_init_contents}")

  _therock_subproject_configure_fprint(
    _init_fprint "${_cmake_project_init_file}" "${_init_contents}" "${_init_fprint_path_vars}")
  list(APPEND _fprint_content "_init.cmake=${_init_fprint}")
  list(APPEND _fprint_files "${ROCM_BUILD_FLAGS_STATE_FILE}")

  # Target flags.
  set(_all_option)
  if(NOT _exclude_from_all)
    set(_all_option "ALL")
  endif()

  # Detect whether the stage dir has been pre-built.
  set(_prebuilt_file "${_stage_dir}.prebuilt")

  list(APPEND _cmake_args "${${target_name}_CMAKE_ARGS}")

  # Pass -D<PROJECT>_ENABLE_COVERAGE through to the subproject unchanged, with
  # <PROJECT> the upper-cased logical target name (hipDNN -> HIPDNN). The
  # subproject implements the option itself. This must come before the
  # fingerprint below, so a coverage build and a regular build of the same
  # subproject get different fingerprints.
  string(TOUPPER "${_logical_target_name}" _coverage_project_name)
  set(_coverage_var_name "${_coverage_project_name}_ENABLE_COVERAGE")
  if(DEFINED ${_coverage_var_name})
    list(APPEND _cmake_args "-D${_coverage_var_name}=${${_coverage_var_name}}")
  endif()

  # Fingerprint the combined arguments in configure-command order, including
  # per-project overrides. Match the command's unquoted list expansion. Hash
  # each argument separately to retain argument boundaries and duplicates.
  # Keep this outside the prebuilt branch so requested options still contribute
  # when a stage is imported. Absolute paths remain significant, as elsewhere
  # in this fingerprint implementation.
  #
  # Generator expressions are evaluated after fingerprints are computed, so
  # hashing their text could miss a change in their value. They are not
  # supported yet: an argument containing one makes the fingerprint invalid.
  set(_cmake_args_fprint "")
  foreach(_cmake_arg ${_cmake_args})
    string(GENEX_STRIP "${_cmake_arg}" _cmake_arg_without_genex)
    if(NOT _cmake_arg_without_genex STREQUAL _cmake_arg)
      set(_fprint_is_valid FALSE)
      if(THEROCK_VERBOSE)
        message(STATUS "  FPRINT invalid: CMake argument '${_cmake_arg}' contains a generator expression")
      endif()
    endif()
    # Replace build-directory-local absolute paths with a stable identity so the
    # same arguments configured under a different build directory fingerprint
    # identically. Paths outside the build tree stay verbatim and remain
    # significant, consistent with the generated-file normalization above.
    _therock_subproject_fprint_normalize_build_paths(
      _cmake_arg_normalized "${_cmake_arg}")
    string(SHA256 _cmake_arg_fprint "${_cmake_arg_normalized}")
    string(APPEND _cmake_args_fprint "${_cmake_arg_fprint}")
  endforeach()
  list(APPEND _fprint_content "CMAKE_ARGS_V1=${_cmake_args_fprint}")

  # Derive the CMAKE_BUILD_TYPE from either {project}_BUILD_TYPE or the global
  # CMAKE_BUILD_TYPE.
  set(_cmake_build_type "${${target_name}_BUILD_TYPE}")
  if(NOT _cmake_build_type)
    set(_cmake_build_type "${CMAKE_BUILD_TYPE}")
  else()
    message(STATUS "  PROJECT SPECIFIC CMAKE_BUILD_TYPE=${_cmake_build_type}")
  endif()

  set(_fileset_tool "${THEROCK_SOURCE_DIR}/build_tools/fileset_tool.py")
  list(APPEND _fprint_files "${_fileset_tool}")
  _therock_cmake_subproject_get_stage_dirs(
    _dist_source_dirs "${target_name}" ${_runtime_deps})

  # Map THEROCK_VERBOSE to fileset_tool.py
  set(_fileset_verbose_arg "")
  if(THEROCK_VERBOSE)
    set(_fileset_verbose_arg --verbose)
  endif()

  # Report gaps in the parent: successful child logs may be suppressed, and
  # prebuilts or unchanged subprojects do not run their configure step.
  if(THEROCK_HARDENING_POLICY STREQUAL "BASELINE")
    if(_hardening_excluded)
      message(STATUS
        "Hardening coverage for subproject ${target_name}: "
        "deferred compiler-group coverage"
      )
    endif()
    if(EXISTS "${_prebuilt_file}")
      message(STATUS
        "Hardening coverage for prebuilt subproject ${target_name}: "
        "unverified (artifact was not built by this configuration)"
      )
    elseif(NOT _hardening_excluded AND _hardening_deferred_builds)
      foreach(_build IN LISTS _hardening_deferred_builds)
        message(STATUS
          "Hardening coverage for subproject ${target_name} (${_build}): "
          "deferred (no TheRock policy injection)"
        )
      endforeach()
    endif()
  endif()

  set(_stage_destination_dir "${_stage_dir}")
  if(_install_destination)
    cmake_path(APPEND _stage_destination_dir "${_install_destination}")
  endif()

  # Finger-print vital configure content. Keep this outside the prebuilt branch:
  # importing a stage must not change the fingerprint of the subproject or of
  # the subprojects that depend on it.
  cmake_path(RELATIVE_PATH _stage_dir BASE_DIRECTORY "${THEROCK_BINARY_DIR}" OUTPUT_VARIABLE _rel_stage_dir)
  cmake_path(RELATIVE_PATH _stage_destination_dir BASE_DIRECTORY "${THEROCK_BINARY_DIR}" OUTPUT_VARIABLE _rel_stage_destination_dir)
  _therock_subproject_fprint_source_path(_rel_cmake_source_dir "${_cmake_source_dir}")
  list(APPEND _fprint_content
    "CONFIGURE"
    "CMAKE_BUILD_TYPE=${_cmake_build_type}"
    "CMAKE_SOURCE_DIR=${_rel_cmake_source_dir}"
    "STAGE_DIR=${_rel_stage_dir}"
    "STAGE_DESTINATION_DIR=${_rel_stage_destination_dir}"
  )

  if(EXISTS "${_prebuilt_file}")
    # If pre-built, just touch the stamp files, conditioned on the prebuilt
    # marker file (which may just be a stamp file or may contain a unique hash
    # for this part of the build).
    message(STATUS "  DISABLING BUILD: Marked as pre-built")
    # For prebuilt artifacts, we need runtime deps staged before copying from them.
    set(_runtime_dep_stamps)
    _therock_cmake_subproject_deps_to_stamp(_runtime_dep_stamps stage.stamp ${_runtime_deps})

    add_custom_command(
      OUTPUT "${_configure_stamp_file}"
      COMMAND "${CMAKE_COMMAND}" -E touch "${_configure_stamp_file}"
      DEPENDS "${_prebuilt_file}"
    )
    add_custom_command(
      OUTPUT "${_build_stamp_file}"
      COMMAND "${CMAKE_COMMAND}" -E touch "${_build_stamp_file}"
      DEPENDS "${_prebuilt_file}"
    )
    add_custom_command(
      OUTPUT "${_stage_stamp_file}"
      # Populate local dist directory with this+all transitive stage installs.
      COMMAND "${Python3_EXECUTABLE}" "${_fileset_tool}" copy ${_fileset_verbose_arg} "${_dist_dir}" ${_dist_source_dirs}
      COMMAND "${CMAKE_COMMAND}" -E touch "${_stage_stamp_file}"
      DEPENDS
        "${_prebuilt_file}"
        "${_fileset_tool}"
        ${_runtime_dep_stamps}
    )
  else()
    # Not pre-built: normal configure/build/stage install.
    # Transform build and run deps from target form (i.e. 'ROCR-Runtime') to a dependency
    # on the stage.stamp file. These are a dependency for configure.
    set(_configure_dep_stamps)
    _therock_cmake_subproject_deps_to_stamp(_configure_dep_stamps stage.stamp ${_build_deps} ${_runtime_deps})

    # configure target
    if(THEROCK_VERBOSE)
      message(STATUS "  CONFIGURE_DEPENDS: ${_transitive_configure_depend_files} ")
    endif()
    set(_configure_comment_suffix " (in background)")
    set(_terminal_option)
    set(_build_terminal_option "USES_TERMINAL")
    if("$ENV{THEROCK_INTERACTIVE}")
      set(_terminal_option "USES_TERMINAL")
      set(_configure_comment_suffix)
    elseif(_build_pool)
      if(THEROCK_VERBOSE)
        message(STATUS "  JOB_POOL: ${_build_pool}")
      endif()
      set(_build_terminal_option JOB_POOL "${_build_pool}")
      set(_build_comment_suffix " (in background)")
    endif()
    set(_compile_commands_file "${PROJECT_BINARY_DIR}/compile_commands_fragment_${target_name}.json")
    therock_subproject_log_command(_configure_log_prefix
      LOG_FILE "${target_name}_configure.log"
      LABEL "${target_name} configure"
      OUTPUT_ON_FAILURE "${_output_on_failure}"
    )

    # Configure command.
    add_custom_command(
      OUTPUT "${_configure_stamp_file}"
      COMMAND
        ${_configure_log_prefix}
        "${CMAKE_COMMAND}" -E env ${_build_env_pairs} --
        "${CMAKE_COMMAND}"
        "-G${CMAKE_GENERATOR}"
        "-B${_binary_dir}"
        "-S${_cmake_source_dir}"
        "-DCMAKE_BUILD_TYPE=${_cmake_build_type}"
        "-DCMAKE_INSTALL_PREFIX=${_stage_destination_dir}"
        "-DTHEROCK_STAGE_INSTALL_ROOT=${_stage_dir}"
        "-DCMAKE_TOOLCHAIN_FILE=${_cmake_project_toolchain_file}"
        "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=${_cmake_project_init_file}"
        ${_cmake_args}
      # CMake doesn't always generate a compile_commands.json so touch one to keep
      # the build graph sane.
      COMMAND "${CMAKE_COMMAND}" -E touch "${_binary_dir}/compile_commands.json"
      COMMAND "${CMAKE_COMMAND}" -E touch "${_configure_stamp_file}"
      COMMAND "${CMAKE_COMMAND}" -E copy "${_binary_dir}/compile_commands.json" "${_compile_commands_file}"
      WORKING_DIRECTORY "${_binary_dir}"
      COMMENT "Configure sub-project ${target_name}${_configure_comment_suffix}"
      ${_terminal_option}
      BYPRODUCTS
        "${_binary_dir}/CMakeCache.txt"
        "${_binary_dir}/cmake_install.cmake"
        "${_compile_commands_file}"
      DEPENDS
        "${_cmake_source_dir}/CMakeLists.txt"
        "${_cmake_project_toolchain_file}"
        "${_cmake_project_init_file}"
        "${_global_post_include}"
        "${_hardening_module}"
        "${ROCM_BUILD_FLAGS_STATE_FILE}"
        ${_extra_depends}
        ${_dep_provider_file}
        ${_configure_dep_stamps}
        ${_pre_hook_path}
        ${_post_hook_path}
        ${_compiler_toolchain_addl_depends}
        ${_transitive_configure_depend_files}

        # TODO: Have a mechanism for adding more depends for better rebuild ergonomics
    )
    add_custom_target(
      "${target_name}+configure"
      ${_all_option}
      DEPENDS "${_configure_stamp_file}"
    )
    add_dependencies("${target_name}" "${target_name}+configure")
    if(NOT _no_merge_compile_commands)
      set_property(GLOBAL APPEND PROPERTY THEROCK_SUBPROJECT_COMPILE_COMMANDS_FILES
        "${_compile_commands_file}"
      )
    endif()

    # build target.
    therock_subproject_log_command(_build_log_prefix
      LOG_FILE "${target_name}_build.log"
      LABEL "${target_name}"
      OUTPUT_ON_FAILURE "${_output_on_failure}"
    )

    set(_build_cmd "${CMAKE_COMMAND}" "--build" "${_binary_dir}")
    if(_install_distributions)
      foreach(_dist IN LISTS _install_distributions)
        list(APPEND _build_cmd "--target" "${_dist}-distribution")
      endforeach()
      list(JOIN _install_distributions "," _install_distributions_pretty)
      message(STATUS "  ${target_name}: INSTALL_DISTRIBUTION=${_install_distributions_pretty}")
    endif()

    add_custom_command(
      OUTPUT "${_build_stamp_file}"
      COMMAND
        ${_build_log_prefix}
        "${CMAKE_COMMAND}" -E env ${_build_env_pairs} --
        ${_build_cmd}
      COMMAND "${CMAKE_COMMAND}" -E touch "${_build_stamp_file}"
      WORKING_DIRECTORY "${_binary_dir}"
      COMMENT "Building sub-project ${target_name}${_build_comment_suffix}"
      ${_build_terminal_option}
      DEPENDS
        "${_configure_stamp_file}"
        ${_sources}
    )
    add_custom_target(
      "${target_name}+build"
      ${_all_option}
      DEPENDS
        "${_build_stamp_file}"
    )
    add_dependencies("${target_name}" "${target_name}+build")

    # stage install target.
    set(_install_strip_option)
    if(THEROCK_SPLIT_DEBUG_INFO)
      set(_install_strip_option "--strip")
    endif()
    # Set up install command(s) for optional components. If INSTALL_COMPONENTS is specified, run cmake
    # --install once for each component, for some reason CMake doesn't support
    # multiple --component flags in one call.
    #   example commands with 2 INSTALL_COMPONENTS:
    #     COMMAND;python;teatime.py;--log-timestamps;--label;
    #     ${target_name} ${_comp1} install;--interactive;path/logs/${target_name}_${comp1}_install.log;--;
    #     cmake;--install;build;--component;${_comp1};--strip;
    #     COMMAND;python;teatime.py;--log-timestamps;--label;
    #     ${target_name} ${comp2} install;--interactive;path/logs/${target_name}_${comp2}_install.log;--;
    #     cmake;--install;build;--component;${comp2};--strip
    set(_optional_component_install_commands)
    if(_optional_install_components)
      foreach(_comp IN LISTS _optional_install_components)
        therock_subproject_log_command(_install_log_prefix
          LOG_FILE "${target_name}_${_comp}_install.log"
          LABEL "${target_name} ${_comp} install"
          # While useful for debugging, stage install logs are almost pure noise
          # for interactive use.
          OUTPUT_ON_FAILURE "${THEROCK_QUIET_INSTALL}"
        )
        # install component to stage directory.
        list(APPEND _optional_component_install_commands
          COMMAND ${_install_log_prefix} "${CMAKE_COMMAND}" --install "${_binary_dir}" --component "${_comp}" ${_install_strip_option}
        )
      endforeach()
    endif()
    # Setup prefix for default component.
    therock_subproject_log_command(_install_log_prefix
      LOG_FILE "${target_name}_install.log"
      LABEL "${target_name} install"
      # While useful for debugging, stage install logs are almost pure noise
      # for interactive use.
      OUTPUT_ON_FAILURE "${THEROCK_QUIET_INSTALL}"
    )
    # LLVM distributions install via build targets, not cmake --install.
    # CMAKE_INSTALL_PREFIX was already set at configure time to the stage dir.
    # Multiple distributions are independent; each install-* target is invoked.
    set(_stage_install_commands)
    if(_install_distributions)
      set(_dist_install_cmd
        "${CMAKE_COMMAND}" "--build" "${_binary_dir}"
      )
      foreach(_dist IN LISTS _install_distributions)
        set(_dist_install_target "install-${_dist}-distribution")
        if(THEROCK_SPLIT_DEBUG_INFO)
          set(_dist_install_target "install-${_dist}-distribution-stripped")
        endif()
        list(APPEND _dist_install_cmd "--target" "${_dist_install_target}")
      endforeach()
      list(APPEND _stage_install_commands
        COMMAND ${_install_log_prefix}
                "${CMAKE_COMMAND}" -E env ${_build_env_pairs} --
                ${_dist_install_cmd}
      )
      # install(CODE) in post_hook_amd-llvm is skipped by distribution installs.
      if("${target_name}" STREQUAL "amd-llvm" AND THEROCK_LLVM_HOST_TRIPLE)
        list(APPEND _stage_install_commands
          COMMAND "${CMAKE_COMMAND}"
                  "-DPREFIX=${_stage_destination_dir}"
                  "-DHOST_TRIPLE=${THEROCK_LLVM_HOST_TRIPLE}"
                  -P "${THEROCK_SOURCE_DIR}/cmake/therock_amd_llvm_per_target_compat_symlinks.cmake"
        )
      endif()
    else()
      list(APPEND _stage_install_commands
        COMMAND ${_install_log_prefix}
                "${CMAKE_COMMAND}" "--install" "${_binary_dir}" ${_install_strip_option}
      )
    endif()
    add_custom_command(
      OUTPUT "${_stage_stamp_file}"
      ${_stage_install_commands}
      # Expand optional components _install command(s).
      ${_optional_component_install_commands}
      # Populate local dist directory with this+all transitive stage installs.
      COMMAND "${Python3_EXECUTABLE}" "${_fileset_tool}" copy ${_fileset_verbose_arg} "${_dist_dir}" ${_dist_source_dirs}
      COMMAND "${CMAKE_COMMAND}" -E touch "${_stage_stamp_file}"
      WORKING_DIRECTORY "${_binary_dir}"
      COMMENT "Stage installing sub-project ${target_name}"
      ${_terminal_option}
      DEPENDS
        "${_build_stamp_file}"
        "${_fileset_tool}"
    )
  endif()  # Split between pre-built and build mode
  add_custom_target(
    "${target_name}+stage"
    ${_all_option}
    DEPENDS
      "${_stage_stamp_file}"
  )
  add_dependencies("${target_name}" "${target_name}+stage")

  # Create a +dist target that can have dependencies added to it which will also
  # populate combined artifacts and distributions. By default this does nothing,
  # but when artifacts and distributions depend on the target, they will be
  # added as dependencies here.
  add_custom_target("${target_name}+dist")

  # expunge target
  # The prebuilt marker sits next to the stage dir, not inside it, so it has to
  # be deleted here too or the project stays disabled.
  add_custom_target(
    "${target_name}+expunge"
    COMMAND
      ${CMAKE_COMMAND} -E rm -rf "${_binary_dir}" "${_stage_dir}" "${_stamp_dir}" "${_dist_dir}" "${_prebuilt_file}"
  )
  add_dependencies(therock-expunge "${target_name}+expunge")

  # Process fingerprints.
  _therock_subproject_fprint_files(_fprint_content "${_fprint_files}")
  set(_fprint)
  if(_fprint_is_valid)
    string(SHA256 _fprint "${_fprint_content}")
  endif()
  set_target_properties("${target_name}" PROPERTIES
    THEROCK_FPRINT "${_fprint}"
  )
  if(THEROCK_VERBOSE)
    message(STATUS "  FPRINT = ${_fprint}")
    message(STATUS "  FPRINT CONTENT = ${_fprint_content}")
  endif()
endfunction()

# therock_cmake_subproject_build_test
# Defines build-tree tests for a CMake subproject. Tests are run from the
# subproject build directory after its build stamp is up to date. They are not
# part of ALL and are reached through build-test-${target_name} and the
# build-tests aggregate target when testing is enabled.
function(therock_cmake_subproject_build_test target_name)
  if(NOT THEROCK_BUILD_TESTING)
    return()
  endif()

  _therock_assert_is_cmake_subproject("${target_name}")

  get_target_property(_binary_dir "${target_name}" THEROCK_BINARY_DIR)
  get_target_property(_output_on_failure "${target_name}" THEROCK_OUTPUT_ON_FAILURE)
  get_target_property(_prefix_dir "${target_name}" THEROCK_PREFIX_DIR)
  get_target_property(_stamp_dir "${target_name}" THEROCK_STAMP_DIR)
  get_target_property(_stage_dir "${target_name}" THEROCK_STAGE_DIR)

  # Match the subproject prebuilt behavior: when the stage is imported from
  # artifacts, there is no local build tree to test.
  set(_prebuilt_file "${_stage_dir}.prebuilt")
  if(EXISTS "${_prebuilt_file}")
    return()
  endif()

  if(TARGET "build-test-${target_name}")
    message(FATAL_ERROR "Build tests already declared for subproject '${target_name}'")
  endif()
  if(NOT ARGN)
    message(FATAL_ERROR "Build tests for '${target_name}' require at least one COMMAND")
  endif()

  set(_command_count 0)
  set(_current_command)
  set(_expect_command TRUE)
  foreach(_arg IN LISTS ARGN)
    if(_arg STREQUAL "COMMAND")
      if(_current_command)
        math(EXPR _command_count "${_command_count} + 1")
        set("_test_command_${_command_count}" "${_current_command}")
        set(_current_command)
      elseif(NOT _expect_command)
        message(FATAL_ERROR "Empty COMMAND in build tests for '${target_name}'")
      endif()
      set(_expect_command FALSE)
    else()
      if(_expect_command)
        message(FATAL_ERROR
          "Expected COMMAND in therock_cmake_subproject_build_test(${target_name} ...)")
      endif()
      list(APPEND _current_command "${_arg}")
    endif()
  endforeach()
  if(_current_command)
    math(EXPR _command_count "${_command_count} + 1")
    set("_test_command_${_command_count}" "${_current_command}")
  elseif(NOT _command_count)
    message(FATAL_ERROR "Build tests for '${target_name}' require at least one non-empty COMMAND")
  elseif(NOT _expect_command)
    message(FATAL_ERROR "Empty COMMAND in build tests for '${target_name}'")
  endif()

  # Generate a runner script that executes all test commands independently,
  # so a failure in one does not prevent the others from running.
  _therock_cmake_subproject_build_env_pairs(_build_env_pairs)
  set(_runner_script "${_prefix_dir}/build-test-runner.cmake")
  set(_runner_content "set(_any_failed FALSE)\n\n")

  foreach(_command_index RANGE 1 ${_command_count})
    # Use numbered labels/files only when there are multiple commands;
    # a single command gets the plain name without a suffix.
    set(_log_file "${target_name}_build_test.log")
    set(_log_label "${target_name} build-test")
    if(_command_count GREATER 1)
      set(_log_file "${target_name}_build_test_${_command_index}.log")
      set(_log_label "${target_name} build-test ${_command_index}")
    endif()
    therock_subproject_log_command(_test_log_prefix
      LOG_FILE "${_log_file}"
      LABEL "${_log_label}"
      OUTPUT_ON_FAILURE "${_output_on_failure}"
    )

    set(_test_command_var "_test_command_${_command_index}")
    set(_full_cmd
      ${_test_log_prefix}
      "${CMAKE_COMMAND}" -E env ${_build_env_pairs} --
      ${${_test_command_var}}
    )

    # Serialize the command list into a quoted string for the script.
    set(_cmd_str "")
    foreach(_arg IN LISTS _full_cmd)
      string(APPEND _cmd_str " \"${_arg}\"")
    endforeach()

    if(_command_index GREATER 1)
      string(APPEND _runner_content "message(STATUS \"\")\n")
    endif()
    string(APPEND _runner_content "message(STATUS \"----------------------------------------\")\n")
    string(APPEND _runner_content "message(STATUS \"Running: ${_log_label}\")\n")
    string(APPEND _runner_content "message(STATUS \"----------------------------------------\")\n")
    string(APPEND _runner_content "execute_process(\n")
    string(APPEND _runner_content "  COMMAND${_cmd_str}\n")
    string(APPEND _runner_content "  WORKING_DIRECTORY \"${_binary_dir}\"\n")
    string(APPEND _runner_content "  RESULT_VARIABLE _rc${_command_index}\n")
    string(APPEND _runner_content ")\n")
    string(APPEND _runner_content "if(_rc${_command_index})\n")
    string(APPEND _runner_content "  set(_any_failed TRUE)\n")
    string(APPEND _runner_content "endif()\n\n")
  endforeach()

  string(APPEND _runner_content "message(STATUS \"\")\n")
  string(APPEND _runner_content "message(STATUS \"========================================\")\n")
  string(APPEND _runner_content "message(STATUS \"BUILD TEST SUMMARY for ${target_name}\")\n")
  string(APPEND _runner_content "message(STATUS \"========================================\")\n")
  foreach(_command_index RANGE 1 ${_command_count})
    set(_log_label "${target_name} build-test")
    if(_command_count GREATER 1)
      set(_log_label "${target_name} build-test ${_command_index}")
    endif()
    string(APPEND _runner_content "if(_rc${_command_index})\n")
    string(APPEND _runner_content "  message(STATUS \"  ${_log_label}: FAILED (exit code \${_rc${_command_index}})\")\n")
    string(APPEND _runner_content "else()\n")
    string(APPEND _runner_content "  message(STATUS \"  ${_log_label}: PASSED\")\n")
    string(APPEND _runner_content "endif()\n")
  endforeach()
  string(APPEND _runner_content "message(STATUS \"========================================\")\n")
  string(APPEND _runner_content "if(_any_failed)\n")
  string(APPEND _runner_content "  message(FATAL_ERROR \"One or more build test commands failed for ${target_name}\")\n")
  string(APPEND _runner_content "else()\n")
  string(APPEND _runner_content "  message(STATUS \"All build tests passed for ${target_name}\")\n")
  string(APPEND _runner_content "endif()\n")

  file(GENERATE OUTPUT "${_runner_script}" CONTENT "${_runner_content}")

  set(_build_stamp_file "${_stamp_dir}/build.stamp")
  set(_build_test_stamp_file "${_stamp_dir}/build-test.stamp")

  add_custom_command(
    OUTPUT "${_build_test_stamp_file}"
    COMMAND "${CMAKE_COMMAND}" -P "${_runner_script}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${_build_test_stamp_file}"
    WORKING_DIRECTORY "${_binary_dir}"
    COMMENT "Running build tests for sub-project ${target_name}"
    USES_TERMINAL
    DEPENDS
      "${_build_stamp_file}"
    VERBATIM
  )
  add_custom_target("build-test-${target_name}"
    DEPENDS "${_build_test_stamp_file}"
  )
  if(TARGET therock-build-tests)
    add_dependencies(therock-build-tests "build-test-${target_name}")
  endif()
endfunction()

# therock_cmake_subproject_glob_c_sources
# Adds C/C++ sources from given project subdirectories to the list of sources for
# a sub-project. This allows the super-project build system to know when to
# re-trigger the build step of the sub-project. There are many issues with globs
# in CMake, but as an ergonomic win, this is deemed an acceptable compromise
# to a large degree of explicitness.
function(therock_cmake_subproject_glob_c_sources target_name)
  cmake_parse_arguments(
    PARSE_ARGV 1 ARG
    ""
    ""
    "SUBDIRS"
  )
  get_target_property(_project_source_dir "${target_name}" THEROCK_EXTERNAL_SOURCE_DIR)
  set(_globs)
  foreach(_subdir ${ARG_SUBDIRS})
    set(_s "${_project_source_dir}/${_subdir}")
    list(APPEND _globs
      "${_s}/*.h"
      "${_s}/*.hh"
      "${_s}/*.hpp"
      "${_s}/*.inc"
      "${_s}/*.cc"
      "${_s}/*.cpp"
      "${_s}/*.c"
    )
  endforeach()
  file(GLOB_RECURSE _files LIST_DIRECTORIES FALSE
    CONFIGURE_DEPENDS
    ${_globs}
  )
  target_sources("${target_name}" PRIVATE ${_files})
endfunction()

# Gets the dist/ directory for a sub-project.
function(therock_cmake_subproject_dist_dir out_var target_name)
  _therock_assert_is_cmake_subproject("${target_name}")
  get_target_property(_dir "${target_name}" THEROCK_DIST_DIR)
  set("${out_var}" "${_dir}" PARENT_SCOPE)
endfunction()

# Merges all compile_commands.json files and exports them.
function(therock_subproject_merge_compile_commands)
  if(NOT CMAKE_EXPORT_COMPILE_COMMANDS)
    return()
  endif()

  message(STATUS "Setting up compile_commands.json export")
  get_property(_fragment_files GLOBAL PROPERTY THEROCK_SUBPROJECT_COMPILE_COMMANDS_FILES)
  if(EXISTS "${CMAKE_BINARY_DIR}/compile_commands.json")
    list(APPEND _fragment_files "${CMAKE_BINARY_DIR}/compile_commands.json")
  endif()

  set(_merged_file "${PROJECT_BINARY_DIR}/compile_commands_merged.json")
  set(_merged_file_in_source_dir "${PROJECT_SOURCE_DIR}/compile_commands.json")

  set(_merge_script "${THEROCK_SOURCE_DIR}/build_tools/merge_compile_commands.py")
  add_custom_command(
    OUTPUT "${_merged_file}"
    COMMENT "Merging compile_commands.json"
    COMMAND "${Python3_EXECUTABLE}"
      "${_merge_script}" "${_merged_file}" ${_fragment_files}
    COMMAND "${CMAKE_COMMAND}" -E copy "${_merged_file}" "${_merged_file_in_source_dir}"
    BYPRODUCTS
       "${_merged_file_in_source_dir}"
    DEPENDS
      "${_merge_script}"
      ${_fragment_files}
  )
  add_custom_target(therock_merged_compile_commands ALL
    DEPENDS
      "${_merged_file}"
      "${_merge_script}"
      ${_fragment_files}
  )
endfunction()

function(_therock_assert_is_cmake_subproject target_name)
  # Make sure it is a sub-project.
  get_target_property(_is_subproject "${target_name}" THEROCK_SUBPROJECT)
  if(NOT _is_subproject STREQUAL "cmake")
    message(FATAL_ERROR "Target ${target_name} is not a sub-project")
  endif()
endfunction()

function(_therock_cmake_subproject_build_env_pairs out_var)
  set(_build_env_pairs)

  # All project dependencies are managed within the super-project so we don't
  # want subprojects reaching outside of the sandbox and building against
  # uncontrolled (and likely incompatible) sources.
  #
  # These environment variables have been used by some subprojects to discover
  # preexisting ROCm/HIP SDK installs. If detected, these subprojects then do
  # things like:
  #   * Append `${HIP_PATH}/cmake` to `CMAKE_MODULE_PATH`
  #   * Use `${HIP_PATH}` as a hint for `find_package()` calls
  # We unset both the CMake and environment variables with these names.
  # See also https://github.com/ROCm/TheRock/issues/670.
  list(APPEND _build_env_pairs "--unset=ROCM_PATH")
  list(APPEND _build_env_pairs "--unset=ROCM_DIR")
  list(APPEND _build_env_pairs "--unset=HIP_PATH")
  list(APPEND _build_env_pairs "--unset=HIP_DIR")

  set("${out_var}" "${_build_env_pairs}" PARENT_SCOPE)
endfunction()

# Builds a CMake language fragment to set up a dependency provider such that
# it handles super-project provided dependencies locally.
function(_therock_cmake_subproject_setup_deps out_contents out_provided dep_dir_property)
  string(APPEND CMAKE_MESSAGE_INDENT "  ")
  set(_contents "${${out_contents}}")
  set(_already_provided ${${out_provided}})
  set(_dep_fprint_path_vars)
  foreach(dep_target ${ARGN})
    _therock_assert_is_cmake_subproject("${dep_target}")

    get_target_property(_provides "${dep_target}" THEROCK_PROVIDE_PACKAGES)
    if(_provides)
      foreach(_package_name ${_provides})
        if(_package_name IN_LIST _already_provided)
          continue()
        endif()
        list(APPEND _already_provided "${_package_name}")
        get_target_property(_dep_dir "${dep_target}" "${dep_dir_property}")
        set(_relpath_name THEROCK_PACKAGE_RELPATH_${_package_name})
        get_target_property(_relpath "${dep_target}" ${_relpath_name})
        if(NOT _dep_dir OR NOT _relpath)
          message(FATAL_ERROR "Missing package info props for ${_package_name} on ${dep_target}: '${_dep_dir}' ${_relpath_name}='${_relpath}'")
        endif()
        set(_find_package_path "${_dep_dir}")
        cmake_path(APPEND _find_package_path "${_relpath}")
        if(THEROCK_VERBOSE)
          message(STATUS "INJECT ${_package_name} = ${_find_package_path} (from ${dep_target})")
        endif()
        _therock_subproject_template_path(_package_ref _dep_fprint_path_vars "${_find_package_path}")
        string(APPEND _contents "set(THEROCK_PACKAGE_DIR_${_package_name} \"${_package_ref}\")\n")
        string(APPEND _contents "list(APPEND THEROCK_PROVIDED_PACKAGES ${_package_name})\n")

        # Now write a trampoline package config file into the prefix so that normal
        # prefix based find_package() will resolve properly.
        string(TOLOWER "${_package_name}" _package_name_lower)
        set(_config_file "${_prefix_dir}/${_package_name}Config.cmake")
        configure_file(
          "${THEROCK_SOURCE_DIR}/cmake/templates/find_config.tmpl.cmake"
          "${_config_file}" @ONLY
        )
        set(_version_file "${_prefix_dir}/${_package_name}ConfigVersion.cmake")
        configure_file(
          "${THEROCK_SOURCE_DIR}/cmake/templates/find_config_version.tmpl.cmake"
          "${_version_file}" @ONLY
        )
      endforeach()
    endif()
  endforeach()
  set("${out_contents}" "${_contents}" PARENT_SCOPE)
  set("${out_provided}" "${_already_provided}" PARENT_SCOPE)
  # The returned fragment is rendered by the caller. Forward its path bindings
  # as well, leaving the real paths used by the trampoline files unchanged.
  foreach(_path_var IN LISTS _dep_fprint_path_vars)
    set("${_path_var}" "${${_path_var}}" PARENT_SCOPE)
  endforeach()
  list(APPEND _init_fprint_path_vars ${_dep_fprint_path_vars})
  set(_init_fprint_path_vars "${_init_fprint_path_vars}" PARENT_SCOPE)
endfunction()

# Gets the staging install directories for a list of subproject deps.
function(_therock_cmake_subproject_get_stage_dirs out_dirs)
  set(_dirs)
  foreach(target_name ${ARGN})
    get_target_property(_stage_dir "${target_name}" THEROCK_STAGE_DIR)
    if(NOT _stage_dir)
      message(FATAL_ERROR "Sub-project target ${target_name} does not have a stage install dir")
    endif()
    list(APPEND _dirs "${_stage_dir}")
  endforeach()
  set(${out_dirs} "${_dirs}" PARENT_SCOPE)
endfunction()

# Transforms a list of sub-project targets to corresponding stamp files of
# `stamp_name`. These are the actual build system deps that are encoded in the
# commands (whereas the target names are just for humans).
function(_therock_cmake_subproject_deps_to_stamp out_stamp_files stamp_name)
  set(_stamp_files ${${out_stamp_files}})
  foreach(target_name ${ARGN})
    _therock_assert_is_cmake_subproject("${target_name}")
    get_target_property(_stamp_dir "${target_name}" THEROCK_STAMP_DIR)
    if(NOT _stamp_dir)
      message(FATAL_ERROR "Sub-project is missing a stamp dir: ${target_name}")
    endif()

    list(APPEND _stamp_files "${_stamp_dir}/${stamp_name}")
  endforeach()
  set(${out_stamp_files} "${_stamp_files}" PARENT_SCOPE)
endfunction()

# For a list of targets, resolves several transitive properties relavent to build
# and runtime deps.
function(_therock_cmake_subproject_collect_build_deps
    out_include_dirs
    out_link_dirs
    out_program_dirs
    out_pkg_config_dirs
    out_transitive_configure_depend_files)
  set(_include_dirs)
  set(_link_dirs)
  set(_program_dirs)
  set(_pkg_config_dirs)
  set(_transitive_configure_depend_files)
  foreach(target_name ${ARGN})
    _therock_assert_is_cmake_subproject("${target_name}")
    get_target_property(_declared_configure_depend_files "${target_name}" THEROCK_INTERFACE_CONFIGURE_DEPEND_FILES)
    list(APPEND _transitive_configure_depend_files ${_declared_configure_depend_files})
    get_target_property(_stamp_dir "${target_name}" THEROCK_STAMP_DIR)

    # Include dirs.
    get_target_property(_include_dir "${target_name}" THEROCK_INTERFACE_INCLUDE_DIRS)
    list(APPEND _include_dirs ${_include_dir})

    # Link dirs.
    get_target_property(_link_dir "${target_name}" THEROCK_INTERFACE_LINK_DIRS)
    list(APPEND _link_dirs ${_link_dir})

    # Depend on stage installation.
    get_target_property(_program_dir "${target_name}" THEROCK_INTERFACE_PROGRAM_DIRS)
    if(_program_dir)
      list(APPEND _program_dirs ${_program_dir})
      list(APPEND _transitive_configure_depend_files "${_stamp_dir}/stage.stamp")
    endif()

    # PkgConfig dirs.
    get_target_property(_pkg_config_dir "${target_name}" THEROCK_INTERFACE_PKG_CONFIG_DIRS)
    if(_pkg_config_dir)
      list(APPEND _pkg_config_dirs ${_pkg_config_dir})
    endif()
  endforeach()
  set("${out_include_dirs}" "${_include_dirs}" PARENT_SCOPE)
  set("${out_link_dirs}" "${_link_dirs}" PARENT_SCOPE)
  set("${out_program_dirs}" "${_program_dirs}" PARENT_SCOPE)
  set("${out_pkg_config_dirs}" "${_pkg_config_dirs}" PARENT_SCOPE)
  set("${out_transitive_configure_depend_files}" "${_transitive_configure_depend_files}" PARENT_SCOPE)
endfunction()

# For a list of targets, resolves transitive properties relavent only to runtime
# deps.
function(_therock_cmake_subproject_collect_runtime_deps
    out_install_rpath_dirs
    out_transitive_deps)
  set(_install_rpath_dirs)
  set(_transitive_deps)
  foreach(target_name ${ARGN})
    _therock_assert_is_cmake_subproject("${target_name}")

    # Transitive runtime target deps.
    get_target_property(_deps "${target_name}" THEROCK_RUNTIME_DEPS)
    list(APPEND _transitive_deps ${_deps} ${target_name})

    # RPATH dirs.
    get_target_property(_install_rpath_dir "${target_name}" THEROCK_INTERFACE_INSTALL_RPATH_DIRS)
    if(_install_rpath_dir)
      list(APPEND _install_rpath_dirs ${_install_rpath_dir})
    endif()
  endforeach()
  set("${out_install_rpath_dirs}" "${_install_rpath_dirs}" PARENT_SCOPE)
  set("${out_transitive_deps}" "${_transitive_deps}" PARENT_SCOPE)
endfunction()

# Transforms a list to be absolute paths if not already.
function(_therock_cmake_subproject_absolutize list_var relative_to)
  set(_dirs "${${list_var}}")
  set(_abs_dirs)
  foreach(_dir ${_dirs})
    cmake_path(ABSOLUTE_PATH _dir BASE_DIRECTORY "${relative_to}" NORMALIZE)
    list(APPEND _abs_dirs "${_dir}")
  endforeach()
  set("${list_var}" "${_abs_dirs}" PARENT_SCOPE)
endfunction()

# Filters a list of AMDGPU targets against the project's EXCLUDE_TARGET_PROJECTS
# entries from therock_add_amdgpu_target. Silent — callable before the subproject
# target exists (e.g. to decide whether to declare it at all). For the warning
# variant used during subproject activation, see _therock_filter_project_gpu_targets.
function(therock_filter_amdgpu_targets out_var project_name)
  set(_filtered ${ARGN})
  get_property(_excludes GLOBAL PROPERTY "THEROCK_AMDGPU_PROJECT_TARGET_EXCLUDES_${project_name}")
  list(REMOVE_ITEM _filtered ${_excludes})
  set("${out_var}" "${_filtered}" PARENT_SCOPE)
endfunction()

# Resolve whether <subproject_name> still has supported gfx targets after the
# per-arch EXCLUDE_TARGET_PROJECTS filter. Writes ON/OFF into <out_var> in the
# caller's scope and logs a STATUS line when it flips to OFF.
function(therock_check_subproject_targets out_var subproject_name)
  cmake_parse_arguments(ARG "" "TARGETS_VAR;DEFAULT" "" ${ARGN})
  if(NOT ARG_TARGETS_VAR)
    set(ARG_TARGETS_VAR "THEROCK_AMDGPU_TARGETS")
  endif()
  if(NOT DEFINED ARG_DEFAULT)
    set(ARG_DEFAULT ON)
  endif()

  set(_enabled "${ARG_DEFAULT}")
  set(_targets "${${ARG_TARGETS_VAR}}")
  if(_targets AND NOT "${_targets}" MATCHES "-NOTFOUND$")
    therock_filter_amdgpu_targets(_filtered "${subproject_name}" ${_targets})
    if(NOT _filtered)
      message(STATUS
        "${subproject_name}: no supported gfx targets remain after filtering "
        "(${ARG_TARGETS_VAR}='${_targets}'); skipping subproject.")
      set(_enabled OFF)
    endif()
  endif()
  set(${out_var} "${_enabled}" PARENT_SCOPE)
endfunction()

# Filters the target's THEROCK_AMDGPU_TARGETS property based on global settings for the project.
function(_therock_filter_project_gpu_targets out_var target_name)
  get_property(_excludes GLOBAL PROPERTY "THEROCK_AMDGPU_PROJECT_TARGET_EXCLUDES_${target_name}")
  get_target_property(_gpu_targets "${target_name}" THEROCK_AMDGPU_TARGETS)
  set(_filtered ${_gpu_targets})
  if(_excludes)
    foreach(exclude IN LISTS _excludes)
      if("${exclude}" IN_LIST _filtered)
        message(WARNING
          "Excluding support for ${exclude} in ${target_name} because it was "
          "manually marked for exclusion in therock_amdgpu_targets.cmake. This "
          "warning should never be issued for production/supported gfx targets.")
        list(REMOVE_ITEM _filtered "${exclude}")
      endif()
    endforeach()
  endif()

  if(NOT _filtered)
    get_target_property(_default_gpu_targets "${target_name}" THEROCK_DEFAULT_GPU_TARGETS)
    if(_default_gpu_targets)
      set(_filtered ${_default_gpu_targets})
      message(WARNING
        "Project ${target_name} cannot build with no gpu targets but was "
        "instructed to do so. Overriding to the project-specific default ${_filtered}. "
        "This message should never appear for production/supported gfx targets."
      )
    endif()
  endif()

  set("${out_var}" "${_filtered}" PARENT_SCOPE)
endfunction()

# Writes a toolchain file and sets variables in the parent scope of the
# therock_cmake_subproject_activate prior to initializing sub-project arguments
# to configure the toolchain based on the user-provided COMPILER_TOOLCHAIN.
#
# Toolchain menemonics:
#   * amd-llvm: Locally build compiler/amd-llvm toolchain as a standalone
#     tool. While this can compiler HIP code, it does not natively have access
#     to a ROCM installation for headers, etc.
#   * amd-hip: Extends the amd-llvm toolchain to also depend on HIP, making
#     it ready to use to compile HIP code.
function(_therock_cmake_subproject_setup_toolchain
    target_name compiler_toolchain toolchain_file)
  string(APPEND CMAKE_MESSAGE_INDENT "  ")
  set(_build_env_pairs "${_build_env_pairs}")
  set(_toolchain_contents)
  set(_toolchain_fprint_path_vars)

  get_target_property(_disable_amdgpu_targets "${target_name}" THEROCK_DISABLE_AMDGPU_TARGETS)
  set(_filtered_gpu_targets)
  if(NOT _disable_amdgpu_targets)
    _therock_filter_project_gpu_targets(_filtered_gpu_targets "${target_name}")

    # Check for sentinel values indicating no targets were configured.
    # This is a lazy error - we only fail when actually building a subproject
    # that needs targets, not at top-level configuration time.
    if("${_filtered_gpu_targets}" MATCHES "-NOTFOUND$")
      if("${_filtered_gpu_targets}" STREQUAL "THEROCK_AMDGPU_TARGETS-NOTFOUND")
        message(FATAL_ERROR
          "Subproject ${target_name} requires AMDGPU targets but none were selected. "
          "Set THEROCK_AMDGPU_FAMILIES or THEROCK_AMDGPU_TARGETS.")
      elseif("${_filtered_gpu_targets}" STREQUAL "THEROCK_DIST_AMDGPU_TARGETS-NOTFOUND")
        message(FATAL_ERROR
          "Subproject ${target_name} requires dist AMDGPU targets but none were set. "
          "Set THEROCK_DIST_AMDGPU_FAMILIES.")
      elseif("${_filtered_gpu_targets}" STREQUAL "THEROCK_TEST_AMDGPU_TARGETS-NOTFOUND")
        message(FATAL_ERROR
          "Subproject ${target_name} requires test AMDGPU targets but none are available. "
          "This is unexpected since test targets default to all registered targets.")
      else()
        message(FATAL_ERROR
          "Internal error: Subproject ${target_name} received unexpected NOTFOUND sentinel "
          "'${_filtered_gpu_targets}'. This is a bug in TheRock's AMDGPU target handling.")
      endif()
    endif()

    # TODO: AMDGPU_TARGETS is being deprecated. For now we set both.
    string(APPEND _toolchain_contents "set(AMDGPU_TARGETS @_filtered_gpu_targets@ CACHE STRING \"From super-project\" FORCE)\n")
    string(APPEND _toolchain_contents "set(GPU_TARGETS @_filtered_gpu_targets@ CACHE STRING \"From super-project\" FORCE)\n")
    string(APPEND _toolchain_contents "set(CMAKE_HIP_ARCHITECTURES @_filtered_gpu_targets@ CACHE STRING \"From super-project\" FORCE)\n")
  endif()

  # General settings applicable to all toolchains.
  string(APPEND _toolchain_contents "set(CMAKE_EXPORT_COMPILE_COMMANDS ON)\n")
  string(APPEND _toolchain_contents "set(CMAKE_INSTALL_LIBDIR @CMAKE_INSTALL_LIBDIR@)\n")
  string(APPEND _toolchain_contents "set(CMAKE_PLATFORM_NO_VERSIONED_SONAME @CMAKE_PLATFORM_NO_VERSIONED_SONAME@)\n")

  # Propagate super-project flags to the sub-project by default.
  string(APPEND _toolchain_contents "set(CMAKE_C_COMPILER \"@CMAKE_C_COMPILER@\")\n")
  string(APPEND _toolchain_contents "set(CMAKE_CXX_COMPILER \"@CMAKE_CXX_COMPILER@\")\n")
  string(APPEND _toolchain_contents "set(CMAKE_LINKER \"@CMAKE_LINKER@\")\n")
  if(WIN32)
    string(APPEND _toolchain_contents "set(CMAKE_RC_COMPILER \"@CMAKE_RC_COMPILER@\")\n")
    string(APPEND _toolchain_contents "set(CMAKE_MT \"@CMAKE_MT@\")\n")
  endif()
  string(APPEND _toolchain_contents "set(CMAKE_C_COMPILER_LAUNCHER \"@CMAKE_C_COMPILER_LAUNCHER@\")\n")
  string(APPEND _toolchain_contents "set(CMAKE_CXX_COMPILER_LAUNCHER \"@CMAKE_CXX_COMPILER_LAUNCHER@\")\n")
  string(APPEND _toolchain_contents "set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT \"@CMAKE_MSVC_DEBUG_INFORMATION_FORMAT@\")\n")
  if(MSVC AND compiler_toolchain STREQUAL "host-gnu")
    # An external GNU compiler shares neither the system MSVC flags nor the
    # clang-targeting-MSVC flags below, so it starts from nothing and the
    # subproject supplies whatever it needs.
    string(APPEND _toolchain_contents "set(CMAKE_C_FLAGS_INIT )\n")
    string(APPEND _toolchain_contents "set(CMAKE_CXX_FLAGS_INIT )\n")
    string(APPEND _toolchain_contents "set(CMAKE_EXE_LINKER_FLAGS_INIT )\n")
    string(APPEND _toolchain_contents "set(CMAKE_SHARED_LINKER_FLAGS_INIT )\n")
  elseif(MSVC AND compiler_toolchain)
    # The system compiler and the toolchain compiler are incompatible, so we
    # define flags from scratch for the toolchain compiler.
    #
    # Each ROCm project typically has its own `toolchain-windows.cmake` file
    # that we are bypassing here. Some projects additionally set platform or
    # configuration-specific options in `rmake.py`. If any flags are load
    # bearing we can either add them to all projects or source those flags from
    # the projects themselves more locally.
    string(APPEND _toolchain_contents "set(CMAKE_C_FLAGS_INIT )\n")
    string(APPEND _toolchain_contents "set(CMAKE_CXX_FLAGS_INIT \"-DWIN32 -DWIN32_LEAN_AND_MEAN -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX -fms-extensions -fms-compatibility -D_ENABLE_EXTENDED_ALIGNED_STORAGE \")\n")
    string(APPEND _toolchain_contents "set(CMAKE_EXE_LINKER_FLAGS_INIT )\n")
    string(APPEND _toolchain_contents "set(CMAKE_SHARED_LINKER_FLAGS_INIT )\n")
  else()
    # The system compiler and the toolchain compiler are compatible, so we can
    # simply forward flags from the system compiler to the toolchain compiler.
    string(APPEND _toolchain_contents "set(CMAKE_C_FLAGS_INIT \"@CMAKE_C_FLAGS@\")\n")
    string(APPEND _toolchain_contents "set(CMAKE_CXX_FLAGS_INIT \"@CMAKE_CXX_FLAGS@\")\n")
    string(APPEND _toolchain_contents "set(CMAKE_EXE_LINKER_FLAGS_INIT \"@CMAKE_EXE_LINKER_FLAGS@\")\n")
    string(APPEND _toolchain_contents "set(CMAKE_SHARED_LINKER_FLAGS_INIT \"@CMAKE_SHARED_LINKER_FLAGS@\")\n")

    # THEROCK_DEBUG_INFO_FLAGS carries super-project-wide debug-info flags
    # (e.g. -g1 -gdwarf-4 for the asan-debug/host-asan-debug/tsan presets).
    # It is kept separate from CMAKE_C_FLAGS/CMAKE_CXX_FLAGS above so that a
    # subproject opting out of debug info can't also lose unrelated flags a
    # preset might carry in CMAKE_C_FLAGS/CMAKE_CXX_FLAGS.
    #
    # A subproject opts out via {target_name}_GENERATE_DEBUG_INFO=OFF,
    # falling back to THEROCK_GENERATE_DEBUG_INFO (default ON), mirroring
    # {target_name}_SANITIZER/THEROCK_SANITIZER - e.g. amd-llvm, which is
    # never sanitizer-instrumented in these variants (amd-llvm_SANITIZER=OFF)
    # and gains nothing from being compiled with debug info itself.
    set(_generate_debug_info ON)
    if(DEFINED THEROCK_GENERATE_DEBUG_INFO)
      set(_generate_debug_info "${THEROCK_GENERATE_DEBUG_INFO}")
    endif()
    if(DEFINED "${target_name}_GENERATE_DEBUG_INFO")
      set(_generate_debug_info "${${target_name}_GENERATE_DEBUG_INFO}")
    endif()
    if(_generate_debug_info AND THEROCK_DEBUG_INFO_FLAGS)
      string(APPEND _toolchain_contents "string(APPEND CMAKE_C_FLAGS_INIT \" @THEROCK_DEBUG_INFO_FLAGS@\")\n")
      string(APPEND _toolchain_contents "string(APPEND CMAKE_CXX_FLAGS_INIT \" @THEROCK_DEBUG_INFO_FLAGS@\")\n")
      # Native CMake HIP-language targets (enable_language(HIP) + add_executable())
      # get their own CMAKE_HIP_FLAGS_INIT, separate from CMAKE_CXX_FLAGS_INIT, so
      # without this they silently fall back to the compiler's default DWARF
      # version instead of the super-project's pinned one.
      string(APPEND _toolchain_contents "string(APPEND CMAKE_HIP_FLAGS_INIT \" @THEROCK_DEBUG_INFO_FLAGS@\")\n")
    endif()
  endif()

  # Customize debug info generation.
  if(THEROCK_MINIMAL_DEBUG_INFO)
    # System toolchain can be either MSVC or another system compiler.
    if(MSVC AND NOT compiler_toolchain)
      # Set MSVC style debug options.
      # TODO: For now, just set the default.
    elseif((NOT compiler_toolchain AND (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "GNU"))
           OR compiler_toolchain)
      # Either a GCC/clang system compiler, or an explicit toolchain.  The
      # LLVM-based toolchains and host-gnu all accept these spellings.
      string(APPEND _toolchain_contents "string(APPEND CMAKE_CXX_FLAGS_DEBUG \" -g1 -gz\")\n")
      string(APPEND _toolchain_contents "string(APPEND CMAKE_CXX_FLAGS_RELWITHDEBINFO \" -g1 -gz\")\n")
      string(APPEND _toolchain_contents "string(APPEND CMAKE_C_FLAGS_DEBUG \" -g1 -gz\")\n")
      string(APPEND _toolchain_contents "string(APPEND CMAKE_C_FLAGS_RELWITHDEBINFO \" -g1 -gz\")\n")
    else()
      message(WARNING "Cannot setup THEROCK_MINIMAL_DEBUG_INFO mode for unknown compiler")
    endif()
  endif()

  # Configure sanitizer.
  set(_sanitizer_stanza)
  set(_sanitizer_enabled)

  if(NOT compiler_toolchain)
    # Make any additional customizations if no toolchain specified.
    therock_sanitizer_configure(
      _sanitizer_stanza
      _sanitizer_enabled
      "${CMAKE_CXX_COMPILER}"
      "${compiler_toolchain}"
      "${target_name}")
  elseif(compiler_toolchain STREQUAL "amd-llvm" OR compiler_toolchain STREQUAL "amd-hip")
    # The "amd-llvm" and "amd-hip" toolchains are configured very similarly so
    # we commingle them, but they are different:
    #   "amd-llvm": Just the base LLVM compiler and device libraries. This
    #     doesn't know anything about hip (i.e. it doesn't have hipconfig, etc).
    #   "amd-hip": Superset of "amd-llvm" which also includes HIP headers and
    #     HIP version info.
    # The main difference is that for "amd-llvm", we derive the configuration from
    # the amd-llvm project's dist/ tree. And for "amd-hip", from the hip-clr
    # project (which has runtime dependencies on the underlying toolchain).
    therock_compiler_toolchain_subproject(_toolchain_subproject "${compiler_toolchain}")
    _therock_assert_is_cmake_subproject("${_toolchain_subproject}")
    get_target_property(_amd_llvm_dist_dir "${_toolchain_subproject}" THEROCK_DIST_DIR)
    get_target_property(_amd_llvm_stamp_dir "${_toolchain_subproject}" THEROCK_STAMP_DIR)
    # Add a dependency on the toolchain's dist
    set(AMD_LLVM_C_COMPILER "${_amd_llvm_dist_dir}/lib/llvm/bin/clang${CMAKE_EXECUTABLE_SUFFIX}")
    set(AMD_LLVM_CXX_COMPILER "${_amd_llvm_dist_dir}/lib/llvm/bin/clang++${CMAKE_EXECUTABLE_SUFFIX}")
    set(AMD_LLVM_LINKER "${_amd_llvm_dist_dir}/lib/llvm/bin/lld${CMAKE_EXECUTABLE_SUFFIX}")
    list(APPEND _toolchain_fprint_path_vars
      _amd_llvm_dist_dir AMD_LLVM_C_COMPILER AMD_LLVM_CXX_COMPILER AMD_LLVM_LINKER)
    set(_amd_llvm_cxx_flags_spaces )
    string(JOIN " " _amd_llvm_cxx_flags_spaces ${THEROCK_AMD_LLVM_DEFAULT_CXX_FLAGS})

    list(APPEND _compiler_toolchain_addl_depends "${_amd_llvm_stamp_dir}/stage.stamp")
    # We inject a toolchain root into the subproject so that magic overrides can
    # use it (i.e. for old projects that require path munging, etc).
    string(APPEND _toolchain_contents "set(THEROCK_TOOLCHAIN_ROOT \"@_amd_llvm_dist_dir@\")\n")
    string(APPEND _toolchain_contents "set(CMAKE_C_COMPILER \"@AMD_LLVM_C_COMPILER@\")\n")
    string(APPEND _toolchain_contents "set(CMAKE_CXX_COMPILER \"@AMD_LLVM_CXX_COMPILER@\")\n")
    string(APPEND _toolchain_contents "set(CMAKE_LINKER \"@AMD_LLVM_LINKER@\")\n")
    # Explicitly set clang's resource directory using the toolchain path rather
    # than letting clang auto-detect it. On Windows CI, B:\ is a volume mount
    # to C:\{GUID}\ and clang resolves its binary path through the mount when
    # computing the resource dir. This embeds the GUID in include paths, which
    # defeats ccache. Passing -resource-dir with the unresolved path avoids this.
    string(APPEND _toolchain_contents "file(GLOB _therock_clang_resource_dirs \"@_amd_llvm_dist_dir@/lib/llvm/lib/clang/*\")\n")
    string(APPEND _toolchain_contents "list(GET _therock_clang_resource_dirs 0 _therock_clang_resource_dir)\n")
    string(APPEND _toolchain_contents "string(APPEND CMAKE_C_FLAGS_INIT \" -resource-dir \${_therock_clang_resource_dir}\")\n")
    string(APPEND _toolchain_contents "string(APPEND CMAKE_CXX_FLAGS_INIT \" -resource-dir \${_therock_clang_resource_dir}\")\n")
    string(APPEND _toolchain_contents "string(APPEND CMAKE_CXX_FLAGS_INIT \" ${_amd_llvm_cxx_flags_spaces}\")\n")

    therock_sanitizer_configure(
      _sanitizer_stanza
      _sanitizer_enabled
      "${AMD_LLVM_CXX_COMPILER}"
      "${compiler_toolchain}"
      "${target_name}")

    if(THEROCK_VERBOSE)
      string(JOIN " " _filtered_gpu_targets_spaces ${_filtered_gpu_targets})
      message(STATUS "Compiler toolchain ${compiler_toolchain}:")
      string(APPEND CMAKE_MESSAGE_INDENT "  ")
      message(STATUS "CMAKE_C_COMPILER = ${AMD_LLVM_C_COMPILER}")
      message(STATUS "CMAKE_CXX_COMPILER = ${AMD_LLVM_CXX_COMPILER}")
      message(STATUS "CMAKE_LINKER = ${AMD_LLVM_LINKER}")
      message(STATUS "GPU_TARGETS = ${_filtered_gpu_targets_spaces}")
      if(_sanitizer_enabled)
        message(STATUS "SANITIZER = ${_sanitizer_enabled}")
      endif()
    endif()
  elseif(compiler_toolchain STREQUAL "host-gnu")
    # A GNU compiler already installed on the host, named by the subproject
    # instead of built by TheRock.  Unlike amd-llvm there is no dist tree and
    # no subproject backing it, so nothing is added to
    # _compiler_toolchain_addl_depends and the subproject gains no build-order
    # dependency on a compiler build.
    get_target_property(_external_c_compiler "${target_name}" THEROCK_EXTERNAL_C_COMPILER)
    get_target_property(_external_cxx_compiler "${target_name}" THEROCK_EXTERNAL_CXX_COMPILER)
    if(NOT _external_c_compiler OR NOT _external_cxx_compiler)
      message(FATAL_ERROR
        "Subproject ${target_name} uses COMPILER_TOOLCHAIN host-gnu but does not set "
        "EXTERNAL_C_COMPILER and EXTERNAL_CXX_COMPILER")
    endif()
    set(HOST_GNU_C_COMPILER "${_external_c_compiler}")
    set(HOST_GNU_CXX_COMPILER "${_external_cxx_compiler}")
    string(APPEND _toolchain_contents "set(CMAKE_C_COMPILER \"@HOST_GNU_C_COMPILER@\")\n")
    string(APPEND _toolchain_contents "set(CMAKE_CXX_COMPILER \"@HOST_GNU_CXX_COMPILER@\")\n")

    # A GNU driver finds its own binutils (as, ld, collect2) on PATH.  The
    # super-project's environment is whatever configured it, which on Windows is
    # a Visual Studio prompt carrying no MSYS2 directories, so the driver could
    # not assemble even CMake's compiler probe.  Put the compiler's own
    # directory first so that the declared compiler is actually usable.
    #
    # This covers configure time only, which is where the probe runs.  A
    # toolchain file cannot set the environment ninja uses later, so a
    # subproject that compiles through CMake would still need its build
    # environment arranged separately.  The autotools subprojects this is
    # written for do their compiling inside an MSYS2 login shell, which sets its
    # own PATH.
    cmake_path(GET _external_c_compiler PARENT_PATH HOST_GNU_BIN_DIR)
    if(WIN32)
      string(APPEND _toolchain_contents "set(ENV{PATH} \"@HOST_GNU_BIN_DIR@;\$ENV{PATH}\")\n")
    else()
      string(APPEND _toolchain_contents "set(ENV{PATH} \"@HOST_GNU_BIN_DIR@:\$ENV{PATH}\")\n")
    endif()

    if(THEROCK_VERBOSE)
      message(STATUS "Compiler toolchain ${compiler_toolchain}:")
      string(APPEND CMAKE_MESSAGE_INDENT "  ")
      message(STATUS "CMAKE_C_COMPILER = ${HOST_GNU_C_COMPILER}")
      message(STATUS "CMAKE_CXX_COMPILER = ${HOST_GNU_CXX_COMPILER}")
    endif()
  else()
    message(FATAL_ERROR "Unsupported COMPILER_TOOLCHAIN = ${compiler_toolchain} (supported: 'amd-llvm', 'amd-hip', 'host-gnu' or none)")
  endif()

  # Configure additional HIP dependencies.
  if (compiler_toolchain STREQUAL "amd-hip")
    _therock_assert_is_cmake_subproject("hip-clr")
    get_target_property(_hip_dist_dir hip-clr THEROCK_DIST_DIR)
    get_target_property(_hip_stamp_dir hip-clr THEROCK_STAMP_DIR)
    # Add a dependency on HIP's stamp.
    set(_amd_llvm_device_lib_path "${_amd_llvm_dist_dir}/lib/llvm/amdgcn/bitcode")
    list(APPEND _toolchain_fprint_path_vars _hip_dist_dir _amd_llvm_device_lib_path)
    list(APPEND _compiler_toolchain_addl_depends "${_hip_stamp_dir}/stage.stamp")
    string(APPEND _toolchain_contents "string(APPEND CMAKE_CXX_FLAGS_INIT \" --hip-path=@_hip_dist_dir@\")\n")
    string(APPEND _toolchain_contents "string(APPEND CMAKE_CXX_FLAGS_INIT \" --hip-device-lib-path=@_amd_llvm_device_lib_path@\")\n")
    string(APPEND _toolchain_contents "set(CMAKE_HIP_COMPILER \"@AMD_LLVM_CXX_COMPILER@\")\n")
    if(CMAKE_HIP_COMPILER_LAUNCHER)
      string(APPEND _toolchain_contents "set(CMAKE_HIP_COMPILER_LAUNCHER \"@CMAKE_HIP_COMPILER_LAUNCHER@\")\n")
    endif()
    if(THEROCK_VERBOSE)
      message(STATUS "HIP_DIR = ${_hip_dist_dir}")
    endif()
  endif()

  string(APPEND _toolchain_contents "${_sanitizer_stanza}")
  set(_compiler_toolchain_addl_depends "${_compiler_toolchain_addl_depends}" PARENT_SCOPE)
  set(_compiler_toolchain_init_contents "${_compiler_toolchain_init_contents}" PARENT_SCOPE)
  set(_build_env_pairs "${_build_env_pairs}" PARENT_SCOPE)
  _therock_subproject_configure_fprint(
    _toolchain_fprint "${toolchain_file}" "${_toolchain_contents}" "${_toolchain_fprint_path_vars}")
  set(_compiler_toolchain_fprint "${_toolchain_fprint}" PARENT_SCOPE)
endfunction()


# Fingerprints a source directory. If the source directory is considered dirty
# then the output fingerprint will be the empty string (invalid).
function(_therock_subproject_fprint_source_dir out_fprint dir)
  set(fprint)
  cmake_path(GET dir PARENT_PATH _source_parent)
  cmake_path(GET dir FILENAME _source_basename)
  set(_smrev_file "${_source_parent}/.${_source_basename}.smrev")

  if(EXISTS "${_smrev_file}")
    # The source control system has hard-coded a stable fingerprint that should
    # be taken verbatim.
    file(READ "${_smrev_file}" fprint)
  endif()

  # Determine if Git tracks this source directory. Merely finding an enclosing
  # repository with rev-parse also matches downloaded sources in an ignored
  # build directory, incorrectly applying the parent repository's dirty state.
  # Checking tracked files also supports subdirectories of monorepos, submodules,
  # and worktrees, which need not have a .git directory of their own.
  execute_process(
      COMMAND git ls-files --error-unmatch -- .
      WORKING_DIRECTORY "${dir}"
      RESULT_VARIABLE GIT_CHECK_RESULT
      OUTPUT_QUIET
      ERROR_QUIET
  )
  if(GIT_CHECK_RESULT EQUAL 0)
      set(IN_GIT_REPO TRUE)
  else()
      set(IN_GIT_REPO FALSE)
  endif()

  # Handle git repo.
  if(IN_GIT_REPO)
    if(NOT fprint)
      # Process as git directory.
      # Use the committed tree of this directory, so commits outside the
      # selected source directory do not change its identity.
      execute_process(
        COMMAND git rev-parse HEAD:./
        WORKING_DIRECTORY "${dir}"
        OUTPUT_VARIABLE GIT_TREE_HASH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE GIT_HASH_RESULT
        ERROR_QUIET
      )
      if(GIT_HASH_RESULT EQUAL 0)
        set(fprint "${GIT_TREE_HASH}")
      else()
        if(THEROCK_VERBOSE)
          message(STATUS "  FPRINT: Could not read git tree")
        endif()
        set(fprint)
      endif()
    endif()

    # Check tracked changes within the same directory used for the identity.
    # Untracked files and submodule working trees are not checked here.
    execute_process(
      COMMAND git diff --quiet --ignore-submodules HEAD -- .
      WORKING_DIRECTORY "${dir}"
      RESULT_VARIABLE GIT_DIFF_RESULT
    )

    if(NOT GIT_DIFF_RESULT EQUAL 0)
        if(THEROCK_VERBOSE)
          message(STATUS "  FPRINT: Git directory is dirty: ${dir}")
        endif()
      set(fprint)
    endif()
  endif()

  if(THEROCK_VERBOSE)
    message(STATUS "  FPRINT: '${fprint}'")
  endif()
  set("${out_fprint}" "${fprint}" PARENT_SCOPE)
endfunction()

# Identify explicitly typed path values. Opaque flags and command strings must
# not use this helper. Preserve outside paths and parent traversal verbatim.
# Replace occurrences of the build directory in a string with a stable "BUILD:"
# identity, mirroring _therock_subproject_fprint_paths for whole paths. Used to
# make opaque strings (e.g. CMake arguments) that embed a build-local path
# fingerprint identically across build directories, while any path outside the
# build tree is left verbatim and stays significant. The longer (trailing-slash)
# form is replaced first so the build root itself maps to "BUILD:".
function(_therock_subproject_fprint_normalize_build_paths out_text text)
  set(_text "${text}")
  if(THEROCK_BINARY_DIR)
    string(REPLACE "${THEROCK_BINARY_DIR}/" "BUILD:" _text "${_text}")
    string(REPLACE "${THEROCK_BINARY_DIR}" "BUILD:" _text "${_text}")
  endif()
  set("${out_text}" "${_text}" PARENT_SCOPE)
endfunction()

function(_therock_subproject_fprint_paths out_content build_root paths)
  cmake_path(IS_ABSOLUTE build_root _absolute_root)
  cmake_path(GET build_root ROOT_PATH _anchor)
  if(NOT _absolute_root OR build_root STREQUAL _anchor)
    message(FATAL_ERROR "Fingerprint build root must be an absolute non-root directory")
  endif()
  set(_identities)
  foreach(_path IN LISTS paths)
    cmake_path(IS_ABSOLUTE _path _absolute)
    if(_absolute)
      cmake_path(IS_PREFIX build_root "${_path}" _in_build)
      string(REPLACE "/" ";" _parts "${_path}")
      if(_in_build AND NOT ".." IN_LIST _parts)
        cmake_path(RELATIVE_PATH _path BASE_DIRECTORY "${build_root}" OUTPUT_VARIABLE _relative)
        set(_identity "BUILD:${_relative}")
      else()
        set(_identity "ABSOLUTE:${_path}")
      endif()
    else()
      set(_identity "RELATIVE:${_path}")
    endif()
    list(APPEND _identities "${_identity}")
  endforeach()
  set("${out_content}" "${_identities}" PARENT_SCOPE)
endfunction()

# Bind a path inserted inside a loop to a unique template variable. Both real
# and fingerprint renderings then use the same template and original value.
# The returned reference is inserted into template text before configuration.
# The digest only names the variable; that name is substituted before hashing.
function(_therock_subproject_template_path out_ref out_path_vars path)
  string(SHA256 _path_id "${path}")
  set(_binding "_therock_fprint_path_${_path_id}")
  set("${_binding}" "${path}" PARENT_SCOPE)
  set(_path_vars "${${out_path_vars}}")
  list(APPEND _path_vars "${_binding}")
  set("${out_path_vars}" "${_path_vars}" PARENT_SCOPE)
  set("${out_ref}" "@${_binding}@" PARENT_SCOPE)
endfunction()

# Render the real file first, then hash the SAME template with only explicitly
# declared path variables replaced by their logical identities. The overrides
# are local to this function. Opaque flags and literal strings are never scanned
# for paths or replacement markers, and generated files keep their real paths.
function(_therock_subproject_configure_fprint out_fprint output_file template path_vars)
  file(CONFIGURE OUTPUT "${output_file}" CONTENT "${template}" @ONLY ESCAPE_QUOTES)
  set(_build_root "${THEROCK_BINARY_DIR}")
  list(REMOVE_DUPLICATES path_vars)
  foreach(_path_var IN LISTS path_vars)
    _therock_subproject_fprint_paths("${_path_var}" "${_build_root}" "${${_path_var}}")
  endforeach()
  string(CONFIGURE "${template}" _fingerprint_content @ONLY ESCAPE_QUOTES)
  string(SHA256 _fprint "${_fingerprint_content}")
  set("${out_fprint}" "${_fprint}" PARENT_SCOPE)
endfunction()

# Downloaded sources may live under a build directory nested in the checkout.
# Test that tree first; keep unrelated source locations distinct.
function(_therock_subproject_fprint_source_path out_content path)
  set(_path "${path}")
  cmake_path(ABSOLUTE_PATH _path BASE_DIRECTORY "${THEROCK_SOURCE_DIR}" NORMALIZE)
  cmake_path(IS_PREFIX THEROCK_BINARY_DIR "${_path}" NORMALIZE _in_build)
  cmake_path(IS_PREFIX THEROCK_SOURCE_DIR "${_path}" NORMALIZE _in_source)
  if(_in_build)
    cmake_path(RELATIVE_PATH _path BASE_DIRECTORY "${THEROCK_BINARY_DIR}" OUTPUT_VARIABLE _relative)
    set(_identity "BUILD:${_relative}")
  elseif(_in_source)
    cmake_path(RELATIVE_PATH _path BASE_DIRECTORY "${THEROCK_SOURCE_DIR}" OUTPUT_VARIABLE _relative)
    set(_identity "SOURCE:${_relative}")
  else()
    set(_identity "EXTERNAL:${_path}")
  endif()
  set("${out_content}" "${_identity}" PARENT_SCOPE)
endfunction()

function(_therock_subproject_fprint_files out_content files)
  set(content "${${out_content}}")
  foreach(file ${files})
    file(SHA256 "${file}" fprint)
    cmake_path(GET file FILENAME basename)
    list(APPEND content "${basename}=${fprint}")
  endforeach()
  set("${out_content}" "${content}" PARENT_SCOPE)
endfunction()
