# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(THEROCK_ENABLE_COMPILER)
  option(MLIR_ENABLE_BINDINGS_PYTHON
    "Build MLIR Python bindings in the SDK"
    ${THEROCK_CONDITION_IS_NON_WINDOWS}
  )

  if(NOT DEFINED THEROCK_BUILD_COMGR_TESTS)
    # Driver builds only need the comgr DLL and PDB
    if(WIN32 AND THEROCK_FLAG_WINDOWS_DRIVER_BUILD)
      set(THEROCK_BUILD_COMGR_TESTS OFF)
    else()
      set(THEROCK_BUILD_COMGR_TESTS ${THEROCK_BUILD_TESTING})
    endif()
  endif()

  if(THEROCK_CONDITION_IS_NON_WINDOWS)
    # We need to determine LLVM_HOST_TRIPLE to include this triple
    # in the RPATH when LLVM_ENABLE_PER_TARGET_RUNTIME_DIR=ON. This path
    # needs to be registered with the subproject so it will be included
    # on dependent subprojects.
    if(EXISTS "${THEROCK_SOURCE_DIR}/compiler/amd-llvm/llvm/cmake/modules/GetHostTriple.cmake")
      set(LLVM_MAIN_SRC_DIR "${THEROCK_SOURCE_DIR}/compiler/amd-llvm/llvm")
      include("${THEROCK_SOURCE_DIR}/compiler/amd-llvm/llvm/cmake/modules/GetHostTriple.cmake")
      get_host_triple(LLVM_HOST_TRIPLE)

    # The math-libs build does not sync the amd-llvm source directory as it just
    # downloads and installs the amd-llvm binary tarball. Instead, we will query clang
    # for the triple.
    elseif(EXISTS "${CMAKE_BINARY_DIR}/compiler/amd-llvm/stage/lib/llvm/bin/clang")
      execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env
        "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/third-party/sysdeps/linux/zstd/build/stage/lib/rocm_sysdeps/lib:${CMAKE_BINARY_DIR}/third-party/sysdeps/linux/zlib/build/stage/lib/rocm_sysdeps/lib:${CMAKE_BINARY_DIR}/third-party/sysdeps/linux/liblzma/build/stage/lib/rocm_sysdeps/lib:$ENV{LD_LIBRARY_PATH}"
        "${CMAKE_BINARY_DIR}/compiler/amd-llvm/stage/lib/llvm/bin/clang"
        --print-target-triple
        OUTPUT_VARIABLE LLVM_HOST_TRIPLE
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
      )
    endif()

    if(LLVM_HOST_TRIPLE)
      set(THEROCK_LLVM_HOST_TRIPLE "${LLVM_HOST_TRIPLE}")
      set(THEROCK_LLVM_RPATH_WITH_TRIPLE "lib/llvm/lib/${THEROCK_LLVM_HOST_TRIPLE}")
    else()
      message(FATAL_ERROR "Could not determine LLVM_HOST_TRIPLE, which is needed for LLVM_ENABLE_PER_TARGET_RUNTIME_DIR")
    endif()
  endif()

  ##############################################################################
  # amd-llvm
  # Everything built as part of LLVM installs to lib/llvm
  # This includes the device-libs, since they must be findable by the compiler
  # frontend.
  ##############################################################################

  # Driver builds link the MSVC runtime statically, independent of the app's msvcp140.dll.
  set(_driver_msvc_runtime_cmake_args)
  if(WIN32 AND THEROCK_FLAG_WINDOWS_DRIVER_BUILD)
    list(APPEND _driver_msvc_runtime_cmake_args
      -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
      -DCMAKE_POLICY_DEFAULT_CMP0091=NEW
    )
  endif()

  set(_extra_llvm_cmake_args ${_driver_msvc_runtime_cmake_args})
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND _extra_llvm_cmake_args "-DLLVM_ENABLE_PEDANTIC=OFF")
  endif()
  # Disable pre-compiled headers under clang as they cause conflicts related to
  # differing optimization levels. This is a workaround.
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    list(APPEND _extra_llvm_cmake_args "-DCMAKE_DISABLE_PRECOMPILE_HEADERS=ON")
  endif()

  # Link zstd statically on Windows.  LLVM picks the shared zstd whenever a
  # zstd::libzstd_shared target merely exists (llvm/lib/Support/CMakeLists.txt
  # and lld/ELF/CMakeLists.txt both test for it), and the Windows zstd sysdep
  # exports one alongside the static library.  Without this, clang.exe and
  # lld.exe import rocm_sysdeps_zstd.dll, which does not sit beside them in the
  # build tree -- so they build fine and then fail to start, with no diagnostic,
  # as soon as the build runs its own compiler.
  #
  # Only on Windows, and only for the bundled zstd: Linux builds zstd
  # shared-only, so there is no static target there, and neither need a system
  # zstd have one.  Asking for a static target that does not exist makes
  # config-ix.cmake quietly turn LLVM_ENABLE_ZSTD off instead of failing.
  if(WIN32 AND THEROCK_BUNDLED_ZSTD)
    list(APPEND _extra_llvm_cmake_args "-DLLVM_USE_STATIC_ZSTD=ON")
  endif()

  # Building Flang is very memory-intensive on systems with many cores. Allow
  # users to specify the level of concurrency for these tasks so they can
  # reduce the risk of running out of memory.
  if(FLANG_PARALLEL_COMPILE_JOBS)
    message(STATUS "Flang build concurrency level set to ${FLANG_PARALLEL_COMPILE_JOBS}")
    list(APPEND _extra_llvm_cmake_args "-DFLANG_PARALLEL_COMPILE_JOBS=${FLANG_PARALLEL_COMPILE_JOBS}")
  else()
    message(STATUS "Flang compile concurrency is unlimited. Set -DFLANG_PARALLEL_COMPILE_JOBS to reduce memory use.")
  endif()

  # Building LLVM is very memory-intensive on systems with many cores. Allow
  # users to specify the level of concurrency for these tasks so they can
  # reduce the risk of running out of memory
  if(LLVM_PARALLEL_COMPILE_JOBS)
    message(STATUS "LLVM build concurrency level set to ${LLVM_PARALLEL_COMPILE_JOBS}")
    list(APPEND _extra_llvm_cmake_args "-DLLVM_PARALLEL_COMPILE_JOBS=${LLVM_PARALLEL_COMPILE_JOBS}")
  else()
    message(STATUS "LLVM compile concurrency is unlimited. Set -DLLVM_PARALLEL_COMPILE_JOBS to reduce memory use.")
  endif()
  # LLVM linking is also very memory intensive. Allow users to adjust the number
  # of parallel link jobs.
  if(LLVM_PARALLEL_LINK_JOBS)
    message(STATUS "LLVM parallel link jobs set to ${LLVM_PARALLEL_LINK_JOBS}")
    list(APPEND _extra_llvm_cmake_args "-DLLVM_PARALLEL_LINK_JOBS=${LLVM_PARALLEL_LINK_JOBS}")
  else()
    message(STATUS "LLVM link concurrency is unlimited. Set -DLLVM_PARALLEL_LINK_JOBS to reduce memory use.")
  endif()

  # If the compiler is not pristine (i.e. has patches), then there will be a
  # ".amd-llvm.smrev" file present which must be used instead of the auto
  # computed git revision. If present, this will have a stable hash of
  # revision plus applied patches suitable for run to run compiler
  # fingerprinting.
  set(LLVM_SMREV_FILE "${CMAKE_CURRENT_SOURCE_DIR}/.amd-llvm.smrev")
  if(EXISTS "${LLVM_SMREV_FILE}")
    file(STRINGS "${LLVM_SMREV_FILE}" LLVM_SMREV_LINES)
    list(GET LLVM_SMREV_LINES 0 LLVM_SMREV_REPO)
    list(GET LLVM_SMREV_LINES 1 LLVM_SMREV_REVISION)
    message(STATUS "Using stable amd-llvm revision info: Repo='${LLVM_SMREV_REPO}', Revision='${LLVM_SMREV_REVISION}'")
  endif()

  # Sources read by LLVM that are outside the amd-llvm checkout.
  set(_llvm_source_inputs "${CMAKE_CURRENT_SOURCE_DIR}/spirv-llvm-translator")
  if(THEROCK_CONDITION_IS_NON_WINDOWS)
    # SANITIZER_AMDGPU uses these headers without building ROCR-Runtime first.
    list(APPEND _llvm_source_inputs
      "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-runtime/runtime/hsa-runtime/inc")
  endif()

  # Map TheRock test/tool toggles to what ROCm.cmake reads before/at -C.
  # LLVM_INCLUDE_TESTS=ON also disables the cache's tool allow-list.
  set(_llvm_include_tests OFF)
  if(THEROCK_BUILD_LLVM_TESTS OR THEROCK_BUILD_LLVM_TOOLS)
    set(_llvm_include_tests ON)
  endif()

  # Same switch as the utils distribution. ROCm.cmake only declares that
  # distribution when LLVM_INSTALL_UTILS is ON, so the two must agree.
  set(_llvm_install_utils OFF)
  if(THEROCK_ENABLE_COMPILER_UTILS_DISTRIBUTION)
    set(_llvm_install_utils ON)
  endif()

  # Comgr's lit tests run FileCheck from the staged amd-llvm install, which only
  # contains it when the utils are installed.
  if(THEROCK_BUILD_COMGR_TESTS AND NOT _llvm_install_utils)
    message(FATAL_ERROR
      "THEROCK_BUILD_COMGR_TESTS requires the LLVM utils distribution (FileCheck). "
      "Set -DTHEROCK_ENABLE_COMPILER_UTILS_DISTRIBUTION=ON or disable comgr tests"
      "-DTHEROCK_BUILD_COMGR_TESTS=OFF.")
  endif()

  set(_therock_llvm_cache
    "${CMAKE_CURRENT_SOURCE_DIR}/amd-llvm/clang/cmake/caches/TheRock.cmake")
  # Only required when configuring amd-llvm from source. Math-libs (and other
  # stages) may import a prebuilt amd-llvm stage without syncing the tree.
  set(_amd_llvm_cmake_args)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/amd-llvm/llvm/CMakeLists.txt")
    if(NOT EXISTS "${_therock_llvm_cache}")
      message(FATAL_ERROR
        "Missing ${_therock_llvm_cache}. Sync amd-llvm to a revision that includes "
        "clang/cmake/caches/TheRock.cmake (ROCm/llvm-project#4769).")
    endif()
    list(APPEND _amd_llvm_cmake_args
      # Values read by TheRock.cmake while -C runs must appear before -C.
      "-DLLVM_EXTERNAL_SPIRV_LLVM_TRANSLATOR_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/spirv-llvm-translator"
      "-DSANITIZER_HSA_INCLUDE_PATH=${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-runtime/runtime/hsa-runtime/inc"
      -DLLVM_INCLUDE_TESTS=${_llvm_include_tests}
      -DLLVM_INSTALL_UTILS=${_llvm_install_utils}
      -DTHEROCK_SANITIZER=${THEROCK_SANITIZER}
      -DTHEROCK_COMPILER_RT_DEBUG=${THEROCK_COMPILER_RT_DEBUG}
      -C${_therock_llvm_cache}
    )
    #TODO: This will eventually be rolled into ROCm.cmake with future updates to llvm submodule.
    if(WIN32)
      # MLIR is not an enabled project on Windows. ClangIR would pull it in
      # as a dependency-only project whose targets are not exported with Clang.
      # -D replaces a cached ON on every configure.
      list(APPEND _amd_llvm_cmake_args -DCLANG_ENABLE_CIR=OFF)
    endif()
  endif()

  set(_amd_llvm_nanobind_dep)
  set(_amd_llvm_nanobind_args)
  if(MLIR_ENABLE_BINDINGS_PYTHON)
    set(_amd_llvm_nanobind_dep therock-nanobind)
    get_target_property(_nanobind_dist_dir therock-nanobind THEROCK_DIST_DIR)
    list(APPEND _amd_llvm_nanobind_args
      "-Dnanobind_DIR=${_nanobind_dist_dir}/nanobind/cmake")
  endif()

  therock_cmake_subproject_declare(amd-llvm
    USE_DIST_AMDGPU_TARGETS
    # RPATH is set by ROCm.cmake / TheRock.cmake; keep TheRock's post-hook from
    # rewriting it.
    NO_INSTALL_RPATH
    EXTERNAL_SOURCE_DIR "amd-llvm"
    # Note that LLVM top level CMakeLists.txt is in the llvm subdir of the
    # monorepo.
    CMAKE_LISTS_RELPATH "llvm"
    ADDITIONAL_SOURCE_INPUTS ${_llvm_source_inputs}
    INTERFACE_PROGRAM_DIRS
      lib/llvm/bin
    CMAKE_ARGS
      ${_amd_llvm_cmake_args}
      -DMLIR_ENABLE_BINDINGS_PYTHON=${MLIR_ENABLE_BINDINGS_PYTHON}
      ${_amd_llvm_nanobind_args}

      # TheRock-only / not owned by the cache.
      # Note that if LLVM_SMREV_REPO and LLVM_FORCE_VC_REVISION are empty,
      # LLVM will compute the tip of tree revision, which is appropriate for
      # pristine checkouts.
      "-DLLVM_FORCE_VC_REPOSITORY=${LLVM_SMREV_REPO}"
      "-DLLVM_FORCE_VC_REVISION=${LLVM_SMREV_REVISION}"
      -DUSE_NEW_HOSTCALL_IMPL=${THEROCK_USE_NEW_HOSTCALL_IMPL}
      # FLANG_RUNTIME_F128_MATH_LIB is host-architecture dependent and is
      # selected in pre_hook_amd-llvm.cmake. Do not pass it as a CMAKE_ARGS -D
      # here: a -D value is written to the cache before the pre-hook runs and
      # would shadow the per-host selection made there.
      # Keep examples in sync with the test toggle (cache defaults them OFF).
      -DLLVM_BUILD_EXAMPLES=${THEROCK_BUILD_LLVM_TESTS}
      -DLLVM_INCLUDE_EXAMPLES=${THEROCK_BUILD_LLVM_TESTS}

      ${_extra_llvm_cmake_args}
    BUILD_DEPS
      rocm-cmake
      ${_amd_llvm_nanobind_dep}
    RUNTIME_DEPS
      ${THEROCK_BUNDLED_ZLIB}
      ${THEROCK_BUNDLED_ZSTD}
      ${THEROCK_BUNDLED_LIBLZMA}
      ${THEROCK_BUNDLED_NUMACTL}
      ${THEROCK_BUNDLED_ELFUTILS}
      ${THEROCK_BUNDLED_LIBDRM}
    # The entire LLVM install tree is placed inside of the overall ROCM lib/llvm
    # directory.
    INSTALL_DESTINATION "lib/llvm"
    # e.g. distrubutions: compiler;runtimes;dev;tools;utils;multilibs — see ROCm.cmake.
    # Controlled by THEROCK_ENABLE_*_DISTRIBUTION variables. Empty = full install.
    INSTALL_DISTRIBUTION ${THEROCK_AMD_LLVM_DISTRIBUTION}
    INTERFACE_LINK_DIRS
      "lib/llvm/lib"
      ${THEROCK_LLVM_RPATH_WITH_TRIPLE}
    INTERFACE_INSTALL_RPATH_DIRS
      "lib/llvm/lib"
      ${THEROCK_LLVM_RPATH_WITH_TRIPLE}
  )
  # LLVM is too large to glob by default; opt in with THEROCK_DEV_PROJECTS.
  if(THEROCK_DEV_PROJECTS AND "amd-llvm" IN_LIST THEROCK_DEV_PROJECTS)
    therock_cmake_subproject_glob_c_sources(amd-llvm SUBDIRS .)
  endif()

  therock_cmake_subproject_provide_package(amd-llvm AMDDeviceLibs lib/llvm/lib/cmake/AMDDeviceLibs)
  therock_cmake_subproject_provide_package(amd-llvm Clang lib/llvm/lib/cmake/clang)
  therock_cmake_subproject_provide_package(amd-llvm LLD lib/llvm/lib/cmake/lld)
  therock_cmake_subproject_provide_package(amd-llvm LLVM lib/llvm/lib/cmake/llvm)
  if(THEROCK_CONDITION_IS_NON_WINDOWS)
    therock_cmake_subproject_provide_package(amd-llvm OpenMP lib/llvm/lib/cmake/openmp)
  endif()
  therock_cmake_subproject_activate(amd-llvm)


  # Comgr's gtest suite needs a googletest provider. therock-googletest is
  # declared before compiler/ (see the root CMakeLists.txt) so amd-comgr can
  # depend on the single shared instance rather than a compiler-local copy.
  set(_comgr_gtest_deps)
  if(THEROCK_BUILD_COMGR_TESTS)
    set(_comgr_gtest_deps therock-googletest)
  endif()


  ##############################################################################
  # amd-comgr
  # A client of libLLVM which provides an in-process compiler API to the HIP
  # runtime. LLVM/Clang/LLD are statically linked and hidden behind comgr's
  # version script, avoiding symbol interposition issues.
  ##############################################################################

  # Optionally override the comgr DLL/shared-library output name (Windows). Kept
  # in sync with the CLR load side via the same THEROCK_COMGR_DLL_NAME option.
  set(_comgr_dll_name_cmake_args)
  if(THEROCK_COMGR_DLL_NAME)
    list(APPEND _comgr_dll_name_cmake_args "-DCOMGR_DLL_NAME=${THEROCK_COMGR_DLL_NAME}")
  endif()

  # Lets comgr honor CMAKE_MSVC_DEBUG_INFORMATION_FORMAT from its pre-hook.
  set(_comgr_debug_info_cmake_args)
  if(WIN32 AND THEROCK_FLAG_WINDOWS_DRIVER_BUILD)
    list(APPEND _comgr_debug_info_cmake_args -DCMAKE_POLICY_DEFAULT_CMP0141=NEW)
  endif()

  therock_cmake_subproject_declare(amd-comgr
    USE_DIST_AMDGPU_TARGETS
    NO_INSTALL_RPATH  # See manual handling in the pre_hook.
    EXTERNAL_SOURCE_DIR "amd-llvm/amd/comgr"
    BINARY_DIR "amd-comgr"
    BACKGROUND_BUILD
    CMAKE_ARGS
      # Statically link LLVM/Clang into comgr. Combined with comgr's
      # -fvisibility=hidden and version script (local: *;), this hides all LLVM
      # symbols inside libamd_comgr.so, preventing symbol interposition without
      # requiring namespace isolation via dlmopen.
      -DCOMGR_STATIC_LLVM=ON
      -DTHEROCK_BUILD_COMGR_TESTS=${THEROCK_BUILD_COMGR_TESTS}
      "-DLLVM_VERSION_SUFFIX=-rocm${ROCM_MAJOR_VERSION}"
      -DLLVM_ENABLE_SYMBOL_VERSIONING=ON
      ${_comgr_dll_name_cmake_args}
      ${_comgr_debug_info_cmake_args}
      ${_driver_msvc_runtime_cmake_args}
    BUILD_DEPS
      rocm-cmake
      ${_comgr_gtest_deps}
    RUNTIME_DEPS
      amd-llvm
      ${THEROCK_BUNDLED_ZSTD}
    INTERFACE_LINK_DIRS
      "lib"
    INTERFACE_INSTALL_RPATH_DIRS
      "lib"
  )
  therock_cmake_subproject_provide_package(amd-comgr amd_comgr lib/cmake/amd_comgr)
  therock_cmake_subproject_activate(amd-comgr)

  if(THEROCK_BUILD_COMGR_TESTS)
    if(WIN32)
      set(_llvm_lit_script "${CMAKE_BINARY_DIR}/compiler/amd-llvm/build/bin/llvm-lit.py")
    else()
      set(_llvm_lit_script "${CMAKE_BINARY_DIR}/compiler/amd-llvm/build/bin/llvm-lit")
    endif()
    therock_cmake_subproject_build_test(amd-comgr
      COMMAND
        "${Python3_EXECUTABLE}" "${_llvm_lit_script}"
        "${CMAKE_BINARY_DIR}/compiler/amd-comgr/build/test-lit" -v
      COMMAND
        "${CMAKE_CTEST_COMMAND}"
        --test-dir "${CMAKE_BINARY_DIR}/compiler/amd-comgr/build"
        --output-on-failure
      COMMAND
        "${CMAKE_COMMAND}"
        --build "${CMAKE_BINARY_DIR}/compiler/amd-comgr/build"
        --target test-unit
    )
  endif()

  therock_test_validate_shared_lib(
    PATH amd-comgr/dist/lib
    LIB_NAMES
      libamd_comgr.so
  )

  ##############################################################################
  # hipcc
  # Provides hipcc and hipconfig
  ##############################################################################

  therock_cmake_subproject_declare(hipcc
    USE_DIST_AMDGPU_TARGETS
    EXTERNAL_SOURCE_DIR "amd-llvm/amd/hipcc"
    BINARY_DIR "hipcc"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIPCC_BACKWARD_COMPATIBILITY=OFF
    BUILD_DEPS
      rocm-cmake
    RUNTIME_DEPS
      amd-llvm
  )
  therock_cmake_subproject_activate(hipcc)

  therock_provide_artifact(amd-llvm
    TARGET_NEUTRAL
    DESCRIPTOR artifact-amd-llvm.toml
    COMPONENTS
      dbg
      dev
      doc
      lib
      run
    SUBPROJECT_DEPS
      amd-llvm
      hipcc
      amd-comgr
  )
endif(THEROCK_ENABLE_COMPILER)

if(THEROCK_ENABLE_HIPIFY)
  ##############################################################################
  # HIPIFY
  ##############################################################################

  therock_cmake_subproject_declare(hipify
    USE_DIST_AMDGPU_TARGETS
    # HIPIFY lives inside the llvm-project monorepo checkout. BINARY_DIR must be
    # set explicitly: it otherwise defaults to EXTERNAL_SOURCE_DIR, which would
    # nest hipify's build/stage/dist trees inside amd-llvm's binary dir and
    # invalidate the "compiler/hipify/stage" paths in artifact-hipify.toml.
    EXTERNAL_SOURCE_DIR "amd-llvm/amd/hipify"
    BINARY_DIR "hipify"
    BACKGROUND_BUILD
    INTERFACE_PROGRAM_DIRS
      bin
    CMAKE_ARGS
      -DHIPIFY_INSTALL_CLANG_HEADERS=OFF
    BUILD_DEPS
      rocm-cmake
    RUNTIME_DEPS
      amd-llvm
  )
  therock_cmake_subproject_glob_c_sources(hipify
    SUBDIRS
      src
  )
  therock_cmake_subproject_activate(hipify)

  therock_provide_artifact(hipify
    TARGET_NEUTRAL
    DESCRIPTOR artifact-hipify.toml
    COMPONENTS
      run
      dbg
    SUBPROJECT_DEPS
      hipify
  )
endif(THEROCK_ENABLE_HIPIFY)
