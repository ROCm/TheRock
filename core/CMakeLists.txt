# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# On Linux, we compile core libraries with our own LLVM. This gets us the
# best optimizations and, most importantly, gives us uniform access to
# sanitizers. Currently, some of these projects, though, are hard-coded
# for MSVC on Windows, so on that platform, just build them with the system
# compiler.
# TODO: Switch windows to use our own clang.
set(_system_toolchain "amd-llvm")
if(WIN32)
  set(_system_toolchain "")
endif()

# Optionally override the comgr DLL name that CLR dynamically loads (Windows).
# Kept in sync with the comgr build side via the same THEROCK_COMGR_DLL_NAME
# option, so the name CLR loads matches the name comgr is built as. Applies to
# both CLR builds: hip-clr and ocl-clr each compile their own rocclr.
set(_clr_comgr_dll_name_cmake_args)
if(THEROCK_COMGR_DLL_NAME)
  list(APPEND _clr_comgr_dll_name_cmake_args "-DCOMGR_DLL_NAME=${THEROCK_COMGR_DLL_NAME}")
endif()

################################################################################
# rocm-kpack
################################################################################

if(THEROCK_ENABLE_KPACK)

therock_cmake_subproject_declare(rocm-kpack
  EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/shared/kpack"
  BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocm-kpack"
  USE_DIST_AMDGPU_TARGETS
  BACKGROUND_BUILD
  CMAKE_ARGS
    -DBUILD_TESTING=OFF  # TODO: Enable after rocm-kpack runtime tests link under TheRock.
    -DBUILD_SHARED_LIBS=ON
  BUILD_DEPS
    therock-msgpack-cxx
  RUNTIME_DEPS
    ${THEROCK_BUNDLED_ZSTD}
  INTERFACE_LINK_DIRS
    lib
  INTERFACE_INSTALL_RPATH_DIRS
    lib
)
therock_cmake_subproject_provide_package(rocm-kpack
  rocm-kpack lib/cmake/rocm-kpack)
# TODO(#4789): Enable after rocm-kpack runtime tests link under TheRock.
# therock_cmake_subproject_build_test(rocm-kpack
#   COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure --no-tests=error
# )
therock_cmake_subproject_activate(rocm-kpack)

therock_provide_artifact(core-kpack
  TARGET_NEUTRAL
  DESCRIPTOR artifact-core-kpack.toml
  COMPONENTS
    dbg
    dev
    lib
  SUBPROJECT_DEPS
    rocm-kpack
)

endif()

if(THEROCK_ENABLE_CORE_AMDSMI)

  ################################################################################
  # amdsmi
  ################################################################################

  if(NOT WIN32)  # TODO(#36): Enable on Windows and/or make subproject inclusion generally optional

    therock_cmake_subproject_declare(amdsmi
      EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/amdsmi"
      ADDITIONAL_SOURCE_INPUTS
        # Built from the monorepo when no installed libamdcuid is found.
        "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/shared/cuid"
        # libamdcuid builds the shared sha256 sources.
        "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/shared/sha256"
        # The WSL backend (enabled below) includes the libhsakmt headers.
        "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-runtime/libhsakmt/include"
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/amdsmi"
      USE_DIST_AMDGPU_TARGETS
      BACKGROUND_BUILD
      COMPILER_TOOLCHAIN
        "${_system_toolchain}"
      CMAKE_ARGS
        "-DCMAKE_VERBOSE_MAKEFILE=OFF"
        "-DBUILD_TESTS=${THEROCK_BUILD_TESTING}"
        "-DENABLE_WSL_BACKEND=ON"
      BUILD_DEPS
        therock-googletest
      RUNTIME_DEPS
        rocm-core
        ${THEROCK_BUNDLED_LIBDRM}
        ${THEROCK_BUNDLED_LIBMNL}
        ${THEROCK_BUNDLED_LIBNL}
      INSTALL_RPATH_DIRS
        lib
      INTERFACE_INSTALL_RPATH_DIRS
        lib
    )
    therock_cmake_subproject_provide_package(amdsmi amd_smi lib/cmake)
    therock_cmake_subproject_activate(amdsmi)

    therock_provide_artifact(core-amdsmi
      TARGET_NEUTRAL
      DESCRIPTOR artifact-core-amdsmi.toml
      COMPONENTS
        dbg
        dev
        doc
        lib
        run
      SUBPROJECT_DEPS
        amdsmi
    )

  endif() # NOT WIN32
endif(THEROCK_ENABLE_CORE_AMDSMI)


if(THEROCK_ENABLE_ROCDDI_RUNTIMES)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "rocm-systems/runtimes currently requires Linux")
  endif()
  if(NOT EXISTS "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/runtimes/CMakeLists.txt")
    message(FATAL_ERROR "THEROCK_ENABLE_ROCDDI_RUNTIMES requires a rocm-systems source revision containing runtimes/")
  endif()
  include("${CMAKE_CURRENT_SOURCE_DIR}/rocm-runtimes/RuntimeInputs.cmake")
  therock_prepare_runtime_inputs(
    _runtimes_cmake_args _runtimes_state _runtimes_input_depends _runtimes_sources)
  therock_cmake_subproject_declare(rocm-runtimes
    HARDENING_DEFERRED "runtime Cargo build including native AddrLib"
    DISABLE_AMDGPU_TARGETS
    EXCLUDE_FROM_ALL
    NO_MERGE_COMPILE_COMMANDS
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/runtimes"
    ADDITIONAL_SOURCE_INPUTS
      "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-runtime/runtime/hsa-runtime/inc"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocm-runtimes"
    FPRINT_FILE_GLOBS
      "${CMAKE_CURRENT_SOURCE_DIR}/rocm-runtimes/RuntimeInputs.cmake"
      "${_runtimes_state}"
    EXTRA_DEPENDS ${_runtimes_input_depends}
    COMPILER_TOOLCHAIN "${_system_toolchain}"
    CMAKE_ARGS
      "-DBUILD_TESTING=${THEROCK_BUILD_TESTING}"
      ${_runtimes_cmake_args}
    BUILD_DEPS amd-llvm
  )
  target_sources(rocm-runtimes PRIVATE ${_runtimes_sources})
  therock_cmake_subproject_activate(rocm-runtimes)
  therock_cmake_subproject_build_test(rocm-runtimes
    COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure --no-tests=error -L host
      --output-junit rocm-runtimes-host-tests.xml
    COMMAND "${CMAKE_COMMAND}" --build . --target rocm_runtime_rust_format
    COMMAND "${CMAKE_COMMAND}" --build . --target rocm_runtime_rust_clippy
  )
endif()

set(_therock_enable_hsa_runtime "${THEROCK_ENABLE_CORE_RUNTIME}")
if(WIN32)
  set(_therock_enable_hsa_runtime OFF)
  if(THEROCK_ENABLE_CORE_RUNTIME AND THEROCK_FLAG_HSA_WINDOWS_SHARED_RUNTIME)
    set(_therock_enable_hsa_runtime ON)
  endif()
endif()

if(_therock_enable_hsa_runtime)
  if(THEROCK_FLAG_USE_ROCDDI_FOR_HSA_RUNTIME)
    # The profiler's SDK headers and kfdtest independently consume the thunk.
    # It is built as a standalone archive, with no ROCr HSA runtime target.
    if(THEROCK_ENABLE_CORE_KFDTESTS OR THEROCK_ENABLE_PROFILER)
      therock_cmake_subproject_declare(hsakmt
        EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-runtime/libhsakmt"
        BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hsakmt"
        DISABLE_AMDGPU_TARGETS
        COMPILER_TOOLCHAIN "${_system_toolchain}"
        CMAKE_ARGS -DBUILD_SHARED_LIBS=ON
        BUILD_DEPS amd-llvm
        RUNTIME_DEPS
          ${THEROCK_BUNDLED_LIBDRM}
          ${THEROCK_BUNDLED_NUMACTL}
      )
      therock_cmake_subproject_provide_package(hsakmt hsakmt lib/cmake/hsakmt)
      therock_cmake_subproject_activate(hsakmt)
    endif()
    get_target_property(_runtimes_binary_dir rocm-runtimes THEROCK_BINARY_DIR)
    therock_cmake_subproject_declare(rocddi-hsa
      DISABLE_AMDGPU_TARGETS
      NO_MERGE_COMPILE_COMMANDS
      EXTERNAL_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/rocddi-hsa"
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocddi-hsa"
      FPRINT_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/runtimes"
      FPRINT_FILE_GLOBS "${CMAKE_CURRENT_SOURCE_DIR}/rocddi-hsa/*"
      CMAKE_ARGS
        "-DROCM_RUNTIMES_BINARY_DIR=${_runtimes_binary_dir}"
        "-DROCM_RUNTIMES_SOURCE_DIR=${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/runtimes"
      BUILD_DEPS rocm-runtimes
      INTERFACE_LINK_DIRS lib
      INTERFACE_INSTALL_RPATH_DIRS lib
    )
    therock_cmake_subproject_provide_package(rocddi-hsa hsa-runtime64 lib/cmake/hsa-runtime64)
    therock_cmake_subproject_activate(rocddi-hsa)
    therock_test_validate_shared_lib(
      PATH rocddi-hsa/dist/lib
      LIB_NAMES libhsa-runtime64.so
    )
  else()
    ##############################################################################
    # ROCR-Runtime
    ##############################################################################
    set(_rocr_optional_deps)
    if(NOT WIN32)
      list(APPEND _rocr_optional_deps rocprofiler-register)
    endif()

    set(_rocr_additional_source_inputs)
    if(WIN32)
      # libhsakmt uses the prebuilt WKMI library and headers from this tree.
      list(APPEND _rocr_additional_source_inputs
        "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/shared/amdgpu-windows-interop")
    endif()

    therock_cmake_subproject_declare(ROCR-Runtime
      USE_DIST_AMDGPU_TARGETS
      EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-runtime"
      ADDITIONAL_SOURCE_INPUTS ${_rocr_additional_source_inputs}
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/ROCR-Runtime"
      BACKGROUND_BUILD
      COMPILER_TOOLCHAIN
        "${_system_toolchain}"
      CMAKE_ARGS
        "-DBUILD_SHARED_LIBS=ON"
      BUILD_DEPS
        amd-llvm
        therock-simde
      RUNTIME_DEPS
        ${_rocr_optional_deps}
        ${THEROCK_BUNDLED_ELFUTILS}
        ${THEROCK_BUNDLED_LIBDRM}
        ${THEROCK_BUNDLED_NUMACTL}
        ${THEROCK_BUNDLED_ZLIB}
        ${THEROCK_BUNDLED_ZSTD}
      INTERFACE_LINK_DIRS
        "lib"
      INTERFACE_INSTALL_RPATH_DIRS
        "lib"
    )
    therock_cmake_subproject_glob_c_sources(ROCR-Runtime
      SUBDIRS
        libhsakmt
        runtime
    )
    therock_cmake_subproject_provide_package(ROCR-Runtime hsakmt lib/cmake/hsakmt)
    therock_cmake_subproject_provide_package(ROCR-Runtime hsa-runtime64 lib/cmake/hsa-runtime64)
    therock_cmake_subproject_activate(ROCR-Runtime)

    therock_test_validate_shared_lib(
      PATH ROCR-Runtime/dist/lib
      LIB_NAMES libhsa-runtime64.so
    )
  endif()

  ##############################################################################
  # rocminfo
  ##############################################################################

  therock_cmake_subproject_declare(rocminfo
    USE_DIST_AMDGPU_TARGETS
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocminfo"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocminfo"
    BACKGROUND_BUILD
    COMPILER_TOOLCHAIN
      "${_system_toolchain}"
    RUNTIME_DEPS
      ${THEROCK_HSA_RUNTIME_TARGET}
    INSTALL_RPATH_DIRS
      lib
  )
  therock_cmake_subproject_glob_c_sources(rocminfo SUBDIRS .)
  therock_cmake_subproject_activate(rocminfo)

  set(_core_runtime_subproject_deps
    ${THEROCK_HSA_RUNTIME_TARGET}
    rocminfo
  )
  set(_core_runtime_artifact_components
    dbg
    dev
    doc
    lib
    run
  )

  if(THEROCK_FLAG_INCLUDE_HRX)
    ############################################################################
    # HRX
    ############################################################################

    therock_cmake_subproject_declare(hrx
      USE_DIST_AMDGPU_TARGETS
      EXTERNAL_SOURCE_DIR "${THEROCK_SOURCE_DIR}/optional-sources/hrx"
      ADDITIONAL_SOURCE_INPUTS
        # The aqlprofile core headers.
        "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/aqlprofile/src/core/include"
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hrx"
      BACKGROUND_BUILD
      COMPILER_TOOLCHAIN
        "${_system_toolchain}"
      CMAKE_ARGS
        "-DBUILD_SHARED_LIBS=ON"
        "-DHRX_BUILD_CTS=ON"
        "-DIREE_BUILD_TESTS=OFF"
      BUILD_DEPS
        amd-llvm
        therock-catch2
      RUNTIME_DEPS
        ${THEROCK_HSA_RUNTIME_TARGET}
      INSTALL_DESTINATION
        "lib/hrx"
      INTERFACE_PROGRAM_DIRS
        "lib/hrx/bin"
      INTERFACE_LINK_DIRS
        "lib/hrx/lib"
      INTERFACE_INSTALL_RPATH_DIRS
        "lib/hrx/lib"
      INSTALL_RPATH_EXECUTABLE_DIR
        "lib/hrx/bin"
      INSTALL_RPATH_LIBRARY_DIR
        "lib/hrx/lib"
    )
    therock_cmake_subproject_provide_package(hrx hrx lib/hrx/lib/cmake/hrx)
    therock_cmake_subproject_activate(hrx)
    list(APPEND _core_runtime_subproject_deps hrx)
    list(APPEND _core_runtime_artifact_components test)
  endif()

  set(_core_runtime_descriptor "${CMAKE_CURRENT_SOURCE_DIR}/artifact-core-runtime.toml")
  if(THEROCK_FLAG_USE_ROCDDI_FOR_HSA_RUNTIME)
    set(_core_runtime_descriptor "${CMAKE_CURRENT_BINARY_DIR}/artifact-core-runtime-rocddi.toml")
    therock_configure_hsa_artifact(
      "${CMAKE_CURRENT_SOURCE_DIR}/artifact-core-runtime.toml" "${_core_runtime_descriptor}")
    if(TARGET hsakmt)
      list(APPEND _core_runtime_subproject_deps hsakmt)
    endif()
  endif()

  therock_provide_artifact(core-runtime
    TARGET_NEUTRAL
    DESCRIPTOR "${_core_runtime_descriptor}"
    COMPONENTS
      ${_core_runtime_artifact_components}
    SUBPROJECT_DEPS
      ${_core_runtime_subproject_deps}
  )

endif()

set(_hip_clr_enabled OFF)
if(THEROCK_ENABLE_HIP_RUNTIME)
  therock_check_subproject_targets(_hip_clr_enabled hip-clr)
endif()

if(THEROCK_ENABLE_HIP_RUNTIME AND _hip_clr_enabled)
  ##############################################################################
  # clr
  # The primary HIP compiler and runtime target. This is also the project used
  # to root the "amd-hip" compiler toolchain and is a superset of amd-llvm.
  # As a particularly sharp edge, the `hipconfig` tool is really only fully
  # functional from this project (which contributes version and metadata).
  ##############################################################################
  set(HIP_CLR_CMAKE_ARGS)
  set(HIP_CLR_RUNTIME_DEPS)
  set(HIP_CLR_ADDITIONAL_SOURCE_INPUTS
    # HIP's VERSION, cmake, include and bin (passed as HIP_COMMON_DIR).
    "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/hip"
    # The hrr headers (hipamd/src/hrr).
    "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/hrr/include"
    # The shared api-headers.
    "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/runtimes/api-headers/include"
  )
  if(WIN32)
    # Windows CLR options
    set(_compute_pal_dir "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/shared/amdgpu-windows-interop")
    cmake_path(NORMAL_PATH _compute_pal_dir)
    list(APPEND HIP_CLR_ADDITIONAL_SOURCE_INPUTS "${_compute_pal_dir}")
    # With AMD_COMPUTE_WIN, ROCclr builds hsa-runtime64 from projects/rocr-runtime
    # as a subdirectory, so those sources are inputs even without ROCR-Runtime.
    list(APPEND HIP_CLR_ADDITIONAL_SOURCE_INPUTS
      "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-runtime")
    list(APPEND HIP_CLR_CMAKE_ARGS
      "-DUSE_PROF_API=OFF"
      "-D__HIP_ENABLE_PCH=OFF"
      "-DROCCLR_ENABLE_PAL=1"
      "-DROCCLR_ENABLE_HSA=1"
      "-D__HIP_ENABLE_RTC=1"
      "-DROCR_DLL_LOAD=0"
      "-DAMD_COMPUTE_WIN=${_compute_pal_dir}"
    )
  else()
    # Non-Windows CLR options.
    list(APPEND HIP_CLR_RUNTIME_DEPS
      rocprofiler-register
    )
  endif()
  if(_therock_enable_hsa_runtime)
    list(APPEND HIP_CLR_RUNTIME_DEPS
      rocminfo  # Various things expect to be able to find the rocminfo tools
      ${THEROCK_HSA_RUNTIME_TARGET}
    )
  endif()

  therock_cmake_subproject_declare(hip-clr
    USE_DIST_AMDGPU_TARGETS
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/clr"
    ADDITIONAL_SOURCE_INPUTS ${HIP_CLR_ADDITIONAL_SOURCE_INPUTS}
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/clr"
    INTERFACE_PROGRAM_DIRS
      bin
    BACKGROUND_BUILD
    COMPILER_TOOLCHAIN
      "${_system_toolchain}"
    CMAKE_ARGS
      "-DHIP_PLATFORM=amd"
      "-DHIP_COMMON_DIR=${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/hip"
      "-DCLR_BUILD_HIP=ON"
      "-DROCM_KPACK_ENABLED=ON"
      "-DUSE_NEW_HOSTCALL_IMPL=${THEROCK_USE_NEW_HOSTCALL_IMPL}"
      ${_clr_comgr_dll_name_cmake_args}
      # Legacy: Disable various auto-detection logic that breaks out of jail
      # and can use local machine tools.
      "-DHIPCC_BIN_DIR="
      ${HIP_CLR_CMAKE_ARGS}
    BUILD_DEPS
      rocm-cmake
      therock-simde
    RUNTIME_DEPS
      amd-llvm
      amd-comgr
      hipcc     # For hipconfig
      rocm-core
      rocm-kpack
      ${HIP_CLR_RUNTIME_DEPS}
    INTERFACE_LINK_DIRS
      "lib"
    INTERFACE_INSTALL_RPATH_DIRS
      "lib"
  )
  therock_cmake_subproject_glob_c_sources(hip-clr SUBDIRS .)
  therock_cmake_subproject_provide_package(hip-clr hip lib/cmake/hip)
  # TODO: Some projects resolve "hip" vs "HIP" so we advertise both, but this isn't
  # great.
  therock_cmake_subproject_provide_package(hip-clr HIP lib/cmake/hip)
  therock_cmake_subproject_provide_package(hip-clr hip-lang lib/cmake/hip-lang)
  therock_cmake_subproject_provide_package(hip-clr hiprtc lib/cmake/hiprtc)
  therock_cmake_subproject_activate(hip-clr)

  therock_provide_artifact(core-hip
    TARGET_NEUTRAL
    DESCRIPTOR artifact-core-hip.toml
    COMPONENTS
      dbg
      dev
      doc
      lib
      run
    SUBPROJECT_DEPS
      hip-clr
  )

  therock_test_validate_shared_lib(
    PATH clr/dist/lib
    LIB_NAMES
      libamdhip64.so
      libhiprtc-builtins.so
      libhiprtc.so
  )

  if(THEROCK_ENABLE_CORE_HRR)
    ##############################################################################
    # hrr
    ##############################################################################

    # hrr-playback replays archives that the HRR capture code in amdhip64
    # writes. The HRR test suites are not built here: they are not installable
    # yet, and the integration suite needs an amdhip64 with capture compiled in.
    therock_cmake_subproject_declare(hrr
      USE_DIST_AMDGPU_TARGETS
      EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/hrr"
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hrr"
      INTERFACE_PROGRAM_DIRS
        bin
      BACKGROUND_BUILD
      COMPILER_TOOLCHAIN
        amd-hip
      CMAKE_ARGS
        "-DHRR_BUILD_PLAYBACK=ON"
        "-DHRR_BUILD_TESTS=OFF"
        "-DHIP_PLATFORM=amd"
      RUNTIME_DEPS
        hip-clr
    )
    therock_cmake_subproject_glob_c_sources(hrr SUBDIRS .)
    therock_cmake_subproject_activate(hrr)

    therock_provide_artifact(core-hrr
      TARGET_NEUTRAL
      DESCRIPTOR artifact-core-hrr.toml
      COMPONENTS
        dbg
        dev
        doc
        run
      SUBPROJECT_DEPS
        hrr
    )
  endif()

  if(WIN32)
    ##############################################################################
    # hipInfo (from hip-tests)
    ##############################################################################
    therock_cmake_subproject_declare(hipInfo
      USE_DIST_AMDGPU_TARGETS
      EXTERNAL_SOURCE_DIR "hipInfo"
      ADDITIONAL_SOURCE_INPUTS
        # hipInfo.cpp and the common headers from hip-tests/samples.
        "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/hip-tests/samples"
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipInfo"
      BACKGROUND_BUILD
      COMPILER_TOOLCHAIN
        "${_system_toolchain}"
      CMAKE_ARGS
        "-DHIP_PLATFORM=amd"
        "-DHIP_TESTS_DIR=${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/hip-tests"
      RUNTIME_DEPS
        hip-clr
    )
    therock_cmake_subproject_glob_c_sources(hipInfo SUBDIRS .)
    therock_cmake_subproject_activate(hipInfo)

    # Provide it as an artifact:
    therock_provide_artifact(core-hipinfo
      TARGET_NEUTRAL
      DESCRIPTOR artifact-core-hipinfo.toml
      COMPONENTS
        run
      SUBPROJECT_DEPS
        hipInfo
    )
  endif()

endif(THEROCK_ENABLE_HIP_RUNTIME AND _hip_clr_enabled)

if(THEROCK_ENABLE_WSL_ROCDXG)
  if(NOT THEROCK_WSL_WIN_SDK)
    message(FATAL_ERROR "THEROCK_WSL_WIN_SDK must be set when THEROCK_ENABLE_WSL_ROCDXG=ON")
  endif()

  # FPRINT_SOURCE_DIR tracks upstream libhsakmt; the small file glob tracks this
  # wrapper, whose source dir is otherwise outside that upstream fingerprint.
  # The upstream WSL rocdxg path expects the mounted Windows SDK shared include
  # directory to be provided explicitly, so forward THEROCK_WSL_WIN_SDK into
  # the nested subproject configure.
  therock_cmake_subproject_declare(therock-wsl-rocdxg
    EXTERNAL_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/wsl-rocdxg"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/wsl-rocdxg"
    USE_DIST_AMDGPU_TARGETS
    BACKGROUND_BUILD
    COMPILER_TOOLCHAIN
      amd-hip
    CMAKE_ARGS
      "-DTHEROCK_WSL_WIN_SDK=${THEROCK_WSL_WIN_SDK}"
    FPRINT_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-runtime/libhsakmt"
    FPRINT_FILE_GLOBS
      "${CMAKE_CURRENT_SOURCE_DIR}/wsl-rocdxg/*"
    INTERFACE_INCLUDE_DIRS
      include
    INTERFACE_LINK_DIRS
      lib
    INTERFACE_PKG_CONFIG_DIRS
      lib/pkgconfig
    INTERFACE_INSTALL_RPATH_DIRS
      lib
  )
  therock_cmake_subproject_provide_package(therock-wsl-rocdxg rocdxg lib/cmake/rocdxg)
  therock_cmake_subproject_activate(therock-wsl-rocdxg)

  therock_provide_artifact(wsl-rocdxg
    TARGET_NEUTRAL
    DESCRIPTOR artifact-wsl-rocdxg.toml
    COMPONENTS
      dev
      doc
      lib
    SUBPROJECT_DEPS
      therock-wsl-rocdxg
  )
endif()

################################################################################
# ocl-icd
################################################################################

if(THEROCK_ENABLE_OCL_ICD)

  therock_cmake_subproject_declare(ocl-icd
  USE_DIST_AMDGPU_TARGETS
  EXTERNAL_SOURCE_DIR
    "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/clr/opencl/khronos/icd"
    "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/OpenCL-Headers"
  ADDITIONAL_SOURCE_INPUTS
    "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/clr/opencl/khronos/headers"
  BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/ocl-icd"
  BACKGROUND_BUILD
  CMAKE_ARGS
    "-DOPENCL_ICD_LOADER_REQUIRE_WDK=OFF"
    "-DOPENCL_ICD_LOADER_HEADERS_DIR=${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/clr/opencl/khronos/headers/opencl2.2"
    "-DBUILD_TESTING=${THEROCK_BUILD_TESTING}"

  INTERFACE_LINK_DIRS
    "lib"
  INTERFACE_INSTALL_RPATH_DIRS
    "lib"
  )

  therock_cmake_subproject_activate(ocl-icd)

  therock_provide_artifact(core-ocl-icd
    TARGET_NEUTRAL
    DESCRIPTOR artifact-core-ocl-icd.toml
    COMPONENTS
      lib
    SUBPROJECT_DEPS
      ocl-icd
  )
endif(THEROCK_ENABLE_OCL_ICD)

set(_ocl_clr_enabled OFF)
if(THEROCK_ENABLE_OCL_RUNTIME)
  therock_check_subproject_targets(_ocl_clr_enabled ocl-clr)
endif()

if(THEROCK_ENABLE_OCL_RUNTIME AND _ocl_clr_enabled)
  set(OCL_CLR_CMAKE_ARGS)
  set(OCL_CLR_RUNTIME_DEPS)
  # ROCclr reads the ABCE headers from the shared api-headers for OpenCL too.
  set(OCL_CLR_ADDITIONAL_SOURCE_INPUTS
    "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/runtimes/api-headers/include")
  if(WIN32)
    # Windows CLR options
    set(_compute_pal_dir "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/shared/amdgpu-windows-interop")
    cmake_path(NORMAL_PATH _compute_pal_dir)
    list(APPEND OCL_CLR_ADDITIONAL_SOURCE_INPUTS "${_compute_pal_dir}")
    # With AMD_COMPUTE_WIN, ROCclr builds hsa-runtime64 from projects/rocr-runtime
    # as a subdirectory, so those sources are inputs even without ROCR-Runtime.
    list(APPEND OCL_CLR_ADDITIONAL_SOURCE_INPUTS
      "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-runtime")
    list(APPEND OCL_CLR_CMAKE_ARGS
      "-DUSE_PROF_API=OFF"
      "-D__HIP_ENABLE_PCH=OFF"
      "-DROCCLR_ENABLE_PAL=ON"
      "-DROCCLR_ENABLE_HSA=ON"
      "-DROCCLR_ENABLE_HSAIL=ON"
      "-DROCCLR_ENABLE_LC=ON"
      "-DROCR_DLL_LOAD=OFF"
      "-DAMD_COMPUTE_WIN=${_compute_pal_dir}"
    )
  else()
    # Non-Windows CLR options.
    list(APPEND OCL_CLR_RUNTIME_DEPS
      rocprofiler-register
    )
  endif()
  list(APPEND OCL_CLR_CMAKE_ARGS
    "-DBUILD_TESTS=${THEROCK_BUILD_TESTING}"
  )
  if(_therock_enable_hsa_runtime)
    list(APPEND OCL_CLR_RUNTIME_DEPS
      rocminfo  # Various things expect to be able to find the rocminfo tools
      ${THEROCK_HSA_RUNTIME_TARGET}
    )
  endif()

  therock_cmake_subproject_declare(ocl-clr
    USE_DIST_AMDGPU_TARGETS
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/clr"
    ADDITIONAL_SOURCE_INPUTS ${OCL_CLR_ADDITIONAL_SOURCE_INPUTS}
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/ocl-clr"
    INTERFACE_PROGRAM_DIRS
      bin
    BACKGROUND_BUILD
    COMPILER_TOOLCHAIN
      "${_system_toolchain}"
    CMAKE_ARGS
      "-DCLR_BUILD_OCL=ON"
      ${_clr_comgr_dll_name_cmake_args}
      ${OCL_CLR_CMAKE_ARGS}
    BUILD_DEPS
      rocm-cmake
      therock-simde
    RUNTIME_DEPS
      amd-llvm
      amd-comgr
      rocm-core
      ocl-icd
      ${OCL_CLR_RUNTIME_DEPS}
    INSTALL_RPATH_LIBRARY_DIR
      "lib/opencl"
    INTERFACE_LINK_DIRS
      "lib"
      "lib/opencl"
    INTERFACE_INSTALL_RPATH_DIRS
      "lib"
      "lib/opencl"
  )
  therock_cmake_subproject_glob_c_sources(ocl-clr SUBDIRS .)
  therock_cmake_subproject_provide_package(ocl-clr ocl-icd lib/cmake/ocl-icd)
  therock_cmake_subproject_activate(ocl-clr)

  therock_provide_artifact(core-ocl
    TARGET_NEUTRAL
    DESCRIPTOR artifact-core-ocl.toml
    COMPONENTS
      dbg
      dev
      doc
      lib
      run
      sys
      test
    SUBPROJECT_DEPS
      ocl-clr
  )

  therock_test_validate_shared_lib(
    PATH ocl-clr/dist/lib/opencl
    LIB_NAMES
      libamdocl64.so
  )

  # Ensure runtime dependencies of libamdocl64.so (for example,
  # libamd_comgr_loader.so) are discoverable by the dynamic loader when
  # running the validation test. Some configurations (e.g. Windows) do not
  # register this test, so guard the property update accordingly.
  if(TEST therock-validate-shared-lib-libamdocl64.so)
    set_tests_properties(therock-validate-shared-lib-libamdocl64.so
      PROPERTIES
        ENVIRONMENT
          "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/core/ocl-clr/dist/lib:$ENV{LD_LIBRARY_PATH}"
    )
  endif()

endif(THEROCK_ENABLE_OCL_RUNTIME AND _ocl_clr_enabled)

##############################################################################
# Runtime tests
# These are in their own build stage (runtime-tests) so they don't block
# downstream stages like math-libs, dctools-core, etc.
##############################################################################

set(_hip_tests_enabled OFF)
if(THEROCK_BUILD_TESTING AND THEROCK_ENABLE_CORE_HIPTESTS)
  therock_check_subproject_targets(_hip_tests_enabled hip-tests TARGETS_VAR THEROCK_TEST_AMDGPU_TARGETS)
endif()

if(THEROCK_BUILD_TESTING AND THEROCK_ENABLE_CORE_HIPTESTS AND _hip_tests_enabled)
  set(HIP_TESTS_CMAKE_ARGS)
  set(_hip_tests_subproject_names)
  therock_cmake_subproject_declare(hip-tests
    USE_TEST_AMDGPU_TARGETS
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/hip-tests/catch"
    ADDITIONAL_SOURCE_INPUTS
      # catch/ is the CMake root; the build also reads files elsewhere in
      # hip-tests.
      "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/hip-tests"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hip-tests"
    BACKGROUND_BUILD
    COMPILER_TOOLCHAIN
      amd-hip
    CMAKE_ARGS
      -DHIP_PLATFORM="amd"
      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
    BUILD_DEPS
      rocm-cmake
      therock-catch2
    RUNTIME_DEPS
      hip-clr
      ${THEROCK_BUNDLED_NUMACTL}
    INTERFACE_LINK_DIRS
      lib
      lib/rocm_sysdeps/lib
    INTERFACE_INSTALL_RPATH_DIRS
      lib
      lib/rocm_sysdeps/lib
  )
  therock_cmake_subproject_glob_c_sources(hip-tests SUBDIRS .)
  therock_cmake_subproject_activate(hip-tests)
  therock_provide_artifact(core-hiptests
    TARGET_NEUTRAL
    DESCRIPTOR artifact-core-hiptests.toml
    COMPONENTS
      test
    SUBPROJECT_DEPS
      hip-tests
  )
  list(APPEND _hip_tests_subproject_names hip-tests)
endif(THEROCK_BUILD_TESTING AND THEROCK_ENABLE_CORE_HIPTESTS AND _hip_tests_enabled)

set(_rocrtst_enabled OFF)
if(THEROCK_BUILD_TESTING AND THEROCK_ENABLE_CORE_RUNTIME_TESTS AND _therock_enable_hsa_runtime)
  therock_check_subproject_targets(_rocrtst_enabled rocrtst TARGETS_VAR THEROCK_TEST_AMDGPU_TARGETS)
endif()

if(THEROCK_BUILD_TESTING AND THEROCK_ENABLE_CORE_RUNTIME_TESTS AND _therock_enable_hsa_runtime AND _rocrtst_enabled)
  # rocrtst may optionally build against amdsmi when available (Linux).
  set(_rocrtst_build_deps
    amd-llvm
    ocl-clr
    therock-yaml-cpp
  )
  if(TARGET amdsmi)
    list(APPEND _rocrtst_build_deps amdsmi)
  endif()

  therock_cmake_subproject_declare(rocrtst
    USE_TEST_AMDGPU_TARGETS
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-runtime/rocrtst/suites/test_common"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/shared/ctest"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocrtst"
    BACKGROUND_BUILD
    CMAKE_ARGS
      "-DCMAKE_PREFIX_PATH="
      "-DLLVM_DIR="
      "-DROCM_DIR="
    COMPILER_TOOLCHAIN
      "${_system_toolchain}"
    BUILD_DEPS
      ${_rocrtst_build_deps}
    RUNTIME_DEPS
      ${THEROCK_HSA_RUNTIME_TARGET}
      rocprofiler-register
      ${THEROCK_BUNDLED_ELFUTILS}
      ${THEROCK_BUNDLED_HWLOC}
      ${THEROCK_BUNDLED_LIBDRM}
      ${THEROCK_BUNDLED_NUMACTL}
    INTERFACE_LINK_DIRS
      "lib/rocm_sysdeps/lib"
    INTERFACE_INSTALL_RPATH_DIRS
      "lib/rocm_sysdeps/lib"
  )
  therock_cmake_subproject_glob_c_sources(rocrtst SUBDIRS .)
  therock_cmake_subproject_activate(rocrtst)

  therock_provide_artifact(rocrtst
    TARGET_NEUTRAL
    DESCRIPTOR artifact-core-rocrtst.toml
    COMPONENTS
      dbg
      dev
      doc
      lib
      run
      test
    SUBPROJECT_DEPS
      rocrtst
  )
endif(THEROCK_BUILD_TESTING AND THEROCK_ENABLE_CORE_RUNTIME_TESTS AND _therock_enable_hsa_runtime AND _rocrtst_enabled)

if(THEROCK_BUILD_TESTING AND THEROCK_ENABLE_CORE_KFDTESTS)

    set(_hsakmt_build_subdir libhsakmt)
    if(THEROCK_FLAG_USE_ROCDDI_FOR_HSA_RUNTIME)
      set(_hsakmt_build_subdir "")
    endif()

    # kfdtest statically links libhsakmt and dynamically links LLVM libraries.
    # amd-llvm is needed at build time for headers and at runtime for shared libraries.
    set(_kfdtest_build_deps
      amd-llvm
      ${THEROCK_HSAKMT_TARGET}
      therock-yaml-cpp
    )

    # Locate the selected thunk implementation for static kernel-test linkage.
    get_target_property(_rocr_binary_dir ${THEROCK_HSAKMT_TARGET} THEROCK_BINARY_DIR)

    therock_cmake_subproject_declare(kfdtest
      USE_TEST_AMDGPU_TARGETS
      EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-runtime/libhsakmt/tests/kfdtest"
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/kfdtest"
      BACKGROUND_BUILD
      CMAKE_ARGS
        "-DCMAKE_PREFIX_PATH="
        "-DLLVM_DIR="
        "-DROCM_DIR="
        "-DLIBHSAKMT_PATH=${_rocr_binary_dir}/${_hsakmt_build_subdir}"
        "-DCMAKE_EXE_LINKER_FLAGS=-ldl"
        "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"
      COMPILER_TOOLCHAIN
        "${_system_toolchain}"
      BUILD_DEPS
        ${_kfdtest_build_deps}
      RUNTIME_DEPS
        amd-llvm
        ${THEROCK_BUNDLED_LIBDRM}
        ${THEROCK_BUNDLED_NUMACTL}
        ${THEROCK_BUNDLED_ZLIB}
        ${THEROCK_BUNDLED_ZSTD}
      INTERFACE_LINK_DIRS
        "lib"
        "lib/rocm_sysdeps/lib"
      INTERFACE_INSTALL_RPATH_DIRS
        "lib"
        "lib/rocm_sysdeps/lib"
    )
    therock_cmake_subproject_glob_c_sources(kfdtest SUBDIRS .)
    therock_cmake_subproject_activate(kfdtest)

    # Copy LICENSE to stage directory as part of the stage.stamp creation
    # This ensures LICENSE is copied before artifacts are created
    get_target_property(_kfdtest_stage_dir kfdtest THEROCK_STAGE_DIR)
    get_target_property(_kfdtest_stamp_dir kfdtest THEROCK_STAMP_DIR)
    set(_kfdtest_stage_stamp "${_kfdtest_stamp_dir}/stage.stamp")

    add_custom_command(
      OUTPUT "${_kfdtest_stage_stamp}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${_kfdtest_stage_dir}/share/doc/kfdtest"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/projects/rocr-runtime/libhsakmt/tests/kfdtest/LICENSE.kfdtest"
        "${_kfdtest_stage_dir}/share/doc/kfdtest/LICENSE.kfdtest"
      COMMENT "Installing LICENSE.kfdtest to stage directory"
      APPEND
    )

    therock_provide_artifact(kfdtest
      TARGET_NEUTRAL
      DESCRIPTOR artifact-core-kfdtest.toml
      COMPONENTS
        test
      SUBPROJECT_DEPS
        kfdtest
    )
endif(THEROCK_BUILD_TESTING AND THEROCK_ENABLE_CORE_KFDTESTS)
