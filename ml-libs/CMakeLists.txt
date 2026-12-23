# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# The dnn-provider subprojects include shared CMake modules (toolchain, version
# utilities, test helpers) from dnn-providers/cmake, outside their own directory.
set(_dnn_providers_source_inputs
  "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/dnn-providers/cmake")

set(_hipdnn_skip_tests ON)
if(THEROCK_BUILD_TESTING)
  set(_hipdnn_skip_tests OFF)
endif()

# Most libraries need to depend on the profiler, but is conditionally only used
# on Posix.
set(optional_profiler_deps)
if(THEROCK_FLAG_INCLUDE_PROFILER)
  list(APPEND optional_profiler_deps roctracer rocprofiler-sdk)
endif()

if(THEROCK_ENABLE_HIPDNN)
  ##############################################################################
  # hipDNN
  ##############################################################################

  therock_cmake_subproject_declare(hipDNN
    USE_DIST_AMDGPU_TARGETS
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/hipdnn"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipDNN"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      "-DHIPDNN_SKIP_TESTS=${_hipdnn_skip_tests}"
      -DHIP_DNN_BUILD_PLUGINS=OFF
      -DHIP_DNN_GENERATE_SDK_HEADERS=OFF
      -DENABLE_CLANG_TIDY=OFF
      -DENABLE_CLANG_FORMAT=OFF
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      therock-googletest
      therock-fmt
      therock-spdlog
      therock-flatbuffers
      therock-nlohmann-json
    RUNTIME_DEPS
      hip-clr
  )
  therock_cmake_subproject_glob_c_sources(hipDNN
  SUBDIRS
    .
  )

  therock_cmake_subproject_provide_package(hipDNN hipdnn_data_sdk lib/cmake/hipdnn_data_sdk)
  therock_cmake_subproject_provide_package(hipDNN hipdnn_flatbuffers_sdk lib/cmake/hipdnn_flatbuffers_sdk)
  therock_cmake_subproject_provide_package(hipDNN hipdnn_plugin_sdk lib/cmake/hipdnn_plugin_sdk)
  therock_cmake_subproject_provide_package(hipDNN hipdnn_test_sdk lib/cmake/hipdnn_test_sdk)
  therock_cmake_subproject_provide_package(hipDNN hipdnn_frontend lib/cmake/hipdnn_frontend)
  therock_cmake_subproject_provide_package(hipDNN hipdnn_backend lib/cmake/hipdnn_backend)
  therock_cmake_subproject_activate(hipDNN)

  therock_provide_artifact(hipdnn
    TARGET_NEUTRAL
    DESCRIPTOR artifact-hipdnn.toml
    COMPONENTS
      dbg
      dev
      doc
      lib
      run
      test
    SUBPROJECT_DEPS
      hipDNN
  )
endif(THEROCK_ENABLE_HIPDNN)

set(_miopen_enabled OFF)
if(THEROCK_ENABLE_MIOPEN)
  therock_check_subproject_targets(_miopen_enabled MIOpen)
endif()
set(_miopen_enabled ${_miopen_enabled} PARENT_SCOPE)

if(THEROCK_ENABLE_MIOPEN AND _miopen_enabled)
  # MIOpen's CK use is gated on both the per-arch CK availability
  # (math-libs/CMakeLists.txt) and the user-facing
  # THEROCK_MIOPEN_USE_COMPOSABLE_KERNEL opt-out, which lets
  # someone build CK for other consumers while keeping it out of MIOpen.
  set(_miopen_use_ck OFF)
  if(_ck_enabled AND THEROCK_MIOPEN_USE_COMPOSABLE_KERNEL)
    set(_miopen_use_ck ON)
  endif()

  set(optional_miopen_build_deps)
  if(_miopen_use_ck)
    list(APPEND optional_miopen_build_deps composable_kernel)
  endif()

  # MIOpen's configure needs hipdnn_frontend when the wrapper is on. hipDNN must
  # be declared before MIOpen, so its block is above this one.
  if(THEROCK_FLAG_MIOPEN_ENABLE_HIPDNN_WRAPPER)
    list(APPEND optional_miopen_build_deps hipDNN)
  endif()

  # The packaged miopen-dbsync test uses these tools at test runtime.
  # See test_tools/test_policies.toml for emulator-only test selection.
  set(optional_miopen_runtime_deps)
  if(THEROCK_ENABLE_ROCJITSU)
    list(APPEND optional_miopen_runtime_deps rocjitsu)
  endif()
  if(THEROCK_ENABLE_MIRAGE)
    list(APPEND optional_miopen_runtime_deps mirage)
  endif()

  # Translate the generic <comp_name>_SANITIZER preset convention (e.g.
  # amd-llvm_SANITIZER) into hipconv's own HIPCONV_DISABLE_ASAN option (see
  # projects/miopen/src/hipconv/CMakeLists.txt): hipconv is a subdirectory of
  # the MIOpen subproject, not a subproject of its own, so it can't use
  # therock_sanitizer_configure()'s per-subproject override directly.
  set(_HIPCONV_DISABLE_ASAN OFF)
  if("${miopen-hipconv_SANITIZER}" STREQUAL "OFF")
    set(_HIPCONV_DISABLE_ASAN ON)
  endif()

  therock_cmake_subproject_declare(MIOpen
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/miopen"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/MIOpen"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      "-DBUILD_TESTING=${THEROCK_BUILD_TESTING}"
      "-DMIOPEN_USE_COMPOSABLEKERNEL=${_miopen_use_ck}"
      -DMIOPEN_USE_MLIR=OFF # TODO: enable
      -DMIOPEN_TEST_DISCRETE=OFF
      "-DMIOPEN_INSTALL_GPU_DATABASES=\"${THEROCK_AMDGPU_TARGETS}\""
      "-DHIPCONV_DISABLE_ASAN=${_HIPCONV_DISABLE_ASAN}"
      "-DTHEROCK_MIOPEN_PACK_RELATIVE_RELOCS=${THEROCK_MIOPEN_PACK_RELATIVE_RELOCS}"
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    EXTRA_DEPENDS
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/miopen/src/CMakeLists.txt"
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      rocm-cmake
      therock-eigen
      therock-frugally-deep
      therock-googletest
      therock-nlohmann-json
      therock-FunctionalPlus
      ${optional_miopen_build_deps}
    RUNTIME_DEPS
      ${optional_miopen_runtime_deps}
      hipBLAS-common
      hip-clr
      hipBLAS
      hipBLASLt
      rocm-half
      rocBLAS
      rocRAND
      ${THEROCK_BUNDLED_BZIP2}
      ${THEROCK_BUNDLED_SQLITE3}
      ${optional_profiler_deps}
  )
  therock_cmake_subproject_provide_package(MIOpen miopen lib/cmake/miopen)
  therock_cmake_subproject_activate(MIOpen)

  therock_provide_artifact(miopen
    DESCRIPTOR artifact-miopen.toml
    COMPONENTS
      dbg
      dev
      doc
      lib
      run
      test
    SUBPROJECT_DEPS
      MIOpen
  )
endif(THEROCK_ENABLE_MIOPEN AND _miopen_enabled)

if(THEROCK_ENABLE_HIPDNN_INTEGRATION_TESTS AND THEROCK_BUILD_TESTING)
  ##############################################################################
  # hipDNN integration tests
  ##############################################################################

  therock_cmake_subproject_declare(hipdnn_integration_tests
    USE_DIST_AMDGPU_TARGETS
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/dnn-providers/integration-tests"
    ADDITIONAL_SOURCE_INPUTS
      ${_dnn_providers_source_inputs}
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipdnn_integration_tests"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      -DENABLE_CLANG_TIDY=OFF
      -DENABLE_CLANG_FORMAT=OFF
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      therock-googletest
      therock-flatbuffers
      therock-nlohmann-json
    RUNTIME_DEPS
      hip-clr
      hipDNN
      rocRAND
  )
  therock_cmake_subproject_glob_c_sources(hipdnn_integration_tests
  SUBDIRS
    .
  )

  therock_cmake_subproject_provide_package(hipdnn_integration_tests hipdnn_integration_tests lib/cmake/hipdnn_integration_tests)

  therock_cmake_subproject_activate(hipdnn_integration_tests)

  therock_provide_artifact(hipdnn-integration-tests
    TARGET_NEUTRAL
    DESCRIPTOR artifact-hipdnn-integration-tests.toml
    COMPONENTS
      dbg
      run
      test
    SUBPROJECT_DEPS
      hipdnn_integration_tests
  )

endif(THEROCK_ENABLE_HIPDNN_INTEGRATION_TESTS AND THEROCK_BUILD_TESTING)

if(THEROCK_ENABLE_MIOPENPROVIDER AND _miopen_enabled)
  ##############################################################################
  # hipDNN MIOpen provider
  ##############################################################################

  therock_cmake_subproject_declare(miopenprovider
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/dnn-providers/miopen-provider"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
      ${_dnn_providers_source_inputs}
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/miopenprovider"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      "-DMIOPENPROVIDER_SKIP_TESTS=${_hipdnn_skip_tests}"
      -DENABLE_CLANG_TIDY=OFF
      -DENABLE_CLANG_FORMAT=OFF
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      hipDNN
      therock-googletest
      therock-flatbuffers
      therock-nlohmann-json
    RUNTIME_DEPS
      MIOpen
    TEST_RUNTIME_DEPS
      hipdnn_integration_tests
  )
  therock_cmake_subproject_glob_c_sources(miopenprovider
  SUBDIRS
    .
  )
  therock_cmake_subproject_activate(miopenprovider)

  therock_provide_artifact(miopenprovider
    TARGET_NEUTRAL
    DESCRIPTOR artifact-miopenprovider.toml
    COMPONENTS
      dbg
      doc
      lib
      test
    SUBPROJECT_DEPS
      miopenprovider
  )
endif(THEROCK_ENABLE_MIOPENPROVIDER AND _miopen_enabled)

if(THEROCK_ENABLE_HIPBLASLTPROVIDER)
  ##############################################################################
  # hipDNN hipBLASLt provider
  ##############################################################################

  therock_cmake_subproject_declare(hipblasltprovider
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/dnn-providers/hipblaslt-provider"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
      ${_dnn_providers_source_inputs}
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipblasltprovider"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      "-DHIPDNN_SKIP_TESTS=${_hipdnn_skip_tests}"
      -DENABLE_CLANG_TIDY=OFF
      -DENABLE_CLANG_FORMAT=OFF
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      hipDNN
      therock-googletest
      therock-flatbuffers
      therock-nlohmann-json
    RUNTIME_DEPS
      hipBLAS-common
      hipBLASLt
    TEST_RUNTIME_DEPS
      hipdnn_integration_tests
  )
  therock_cmake_subproject_glob_c_sources(hipblasltprovider
  SUBDIRS
    .
  )
  therock_cmake_subproject_activate(hipblasltprovider)

  therock_provide_artifact(hipblasltprovider
    TARGET_NEUTRAL
    DESCRIPTOR artifact-hipblasltprovider.toml
    COMPONENTS
      dbg
      doc
      lib
      test
    SUBPROJECT_DEPS
      hipblasltprovider
  )
endif(THEROCK_ENABLE_HIPBLASLTPROVIDER)

set(_hipkernelprovider_enabled OFF)
if(THEROCK_ENABLE_HIPKERNELPROVIDER)
  therock_check_subproject_targets(_hipkernelprovider_enabled hipkernelprovider)
endif()

if(THEROCK_ENABLE_HIPKERNELPROVIDER AND _hipkernelprovider_enabled)
  # jitkc compiles kernels through the LLVM C API and links code objects through
  # amd-comgr, at build time (AOT kernels) and at run time (jitkc-worker).
  # amd-comgr also stays in BUILD_DEPS for rocKE AOT, which needs it with jitkc
  # off. Listing it in RUNTIME_DEPS too is intentional: only RUNTIME_DEPS add
  # RPATHs, and jitkc-worker loads amd-comgr at run time.
  set(_hipkernelprovider_jitkc_runtime_deps)
  if(THEROCK_FLAG_HIPKERNELPROVIDER_ENABLE_JITKC)
    set(_hipkernelprovider_jitkc_runtime_deps amd-llvm amd-comgr)
  endif()

  ##############################################################################
  # hipDNN hip kernel provider
  ##############################################################################
  therock_cmake_subproject_declare(hipkernelprovider
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/dnn-providers/hip-kernel-provider"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
      ${_dnn_providers_source_inputs}
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipkernelprovider"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      -DHIPKERNELPROVIDER_ENABLE_TESTS=${THEROCK_BUILD_TESTING}
      -DENABLE_CLANG_TIDY=OFF
      -DENABLE_CLANG_FORMAT=OFF
      -DROCKE_KPACK_PYTHON_DIR=${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/shared/kpack/python
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      hipDNN
      therock-googletest
      therock-flatbuffers
      therock-nlohmann-json
      amd-comgr
    RUNTIME_DEPS
      hip-clr
      rocm-kpack
      ${_hipkernelprovider_jitkc_runtime_deps}
    TEST_RUNTIME_DEPS
      hipdnn_integration_tests
  )
  therock_cmake_subproject_glob_c_sources(hipkernelprovider
  SUBDIRS
    .
  )
  therock_cmake_subproject_activate(hipkernelprovider)

  therock_provide_artifact(hipkernelprovider
    DESCRIPTOR artifact-hipkernelprovider.toml
    COMPONENTS
      dbg
      doc
      lib
      test
    SUBPROJECT_DEPS
      hipkernelprovider
  )
endif(THEROCK_ENABLE_HIPKERNELPROVIDER AND _hipkernelprovider_enabled)

set(_hipdnn_samples_enabled OFF)
if(THEROCK_ENABLE_HIPDNN_SAMPLES AND THEROCK_BUILD_TESTING)
  therock_check_subproject_targets(_hipdnn_samples_enabled hipDNN_samples)
endif()

if(THEROCK_ENABLE_HIPDNN_SAMPLES AND THEROCK_BUILD_TESTING AND _hipdnn_samples_enabled)
  ##############################################################################
  # hipDNN samples
  ##############################################################################

  therock_cmake_subproject_declare(hipDNN_samples
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/hipdnn/samples"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipdnn_samples"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      "-DHIP_DNN_SKIP_TESTS=${_hipdnn_skip_tests}"
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      hipDNN
      therock-googletest
      therock-flatbuffers
      therock-nlohmann-json
    RUNTIME_DEPS
      miopenprovider
  )
  therock_cmake_subproject_glob_c_sources(hipDNN_samples
  SUBDIRS
    .
  )
  therock_cmake_subproject_activate(hipDNN_samples)

  therock_provide_artifact(hipdnn-samples
    DESCRIPTOR artifact-hipdnn-samples.toml
    COMPONENTS
      test
    SUBPROJECT_DEPS
      hipDNN_samples
  )
endif(THEROCK_ENABLE_HIPDNN_SAMPLES AND THEROCK_BUILD_TESTING AND _hipdnn_samples_enabled)
