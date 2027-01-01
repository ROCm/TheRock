# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set(_primlibs_benchmark_enable ${THEROCK_BUILD_TESTING})
set(_primlibs_benchmark_deps)
set(_primlibs_benchmark_includes)
# amdsmi is Linux-only and only declared when THEROCK_ENABLE_CORE_AMDSMI is ON
# (see core/CMakeLists.txt). Benchmarks depend on primbench which requires
# amdsmi, so they must be disabled when amdsmi is unavailable (e.g., the
# prim-isolated CI group THEROCK_ENABLE_ALL=OFF / THEROCK_ENABLE_PRIM=ON).
if(NOT WIN32)
  if(NOT TARGET amdsmi)
    set(_primlibs_benchmark_enable "OFF")
  else()
    set(_primlibs_benchmark_deps amdsmi)
  endif()
endif()
# Benchmarks include the shared primbench sources from the monorepo.
set(_primlibs_benchmark_source_inputs)
if(_primlibs_benchmark_enable)
  list(APPEND _primlibs_benchmark_source_inputs
    "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/primbench")
endif()

if(THEROCK_ENABLE_RAND)
  ##############################################################################
  # rocRAND
  ##############################################################################
  set(_rand_subproject_names)

  therock_cmake_subproject_declare(rocRAND
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/rocrand"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
      ${_primlibs_benchmark_source_inputs}
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocRAND"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      -DBUILD_TEST=${THEROCK_BUILD_TESTING}
      -DBUILD_BENCHMARK=${_primlibs_benchmark_enable}
    CMAKE_INCLUDES
      ${_primlibs_benchmark_includes}
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      rocm-cmake
      therock-googletest
      ${_primlibs_benchmark_deps}
    RUNTIME_DEPS
      hip-clr
  )
  therock_cmake_subproject_glob_c_sources(rocRAND
    SUBDIRS
      .
  )
  therock_cmake_subproject_provide_package(rocRAND rocrand lib/cmake/rocrand)
  therock_cmake_subproject_activate(rocRAND)
  list(APPEND _rand_subproject_names rocRAND)

  ##############################################################################
  # hipRAND
  ##############################################################################
  # Note: hipRAND has no benchmarks

  therock_cmake_subproject_declare(hipRAND
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/hiprand"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipRAND"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      -DBUILD_TEST=${THEROCK_BUILD_TESTING}
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      rocm-cmake
      therock-googletest
    RUNTIME_DEPS
      hip-clr
      rocRAND
  )
  therock_cmake_subproject_glob_c_sources(hipRAND
    SUBDIRS
      .
  )
  therock_cmake_subproject_provide_package(hipRAND hiprand lib/cmake/hiprand)
  therock_cmake_subproject_activate(hipRAND)
  list(APPEND _rand_subproject_names hipRAND)

  ##############################################################################
  # rand artifact
  ##############################################################################

  therock_provide_artifact(rand
    DESCRIPTOR artifact-rand.toml
    COMPONENTS
      dbg
      dev
      doc
      lib
      run
      test
    SUBPROJECT_DEPS ${_rand_subproject_names}
  )
endif(THEROCK_ENABLE_RAND)

if(THEROCK_ENABLE_LIBHIPCXX)
  ##############################################################################
  # libhipcxx (phase 1 of 2, built BEFORE prim)
  #
  # libhipcxx is built in two phases because of a dependency cycle between it
  # and prim (hipCCL, or rocPRIM/hipCUB/rocThrust):
  #
  #   Phase 1 (this block, before PRIM): headers and CMake package, tests off.
  #     hipCUB/rocThrust (hipccl3 with the CCCL 3.1 changes) find_package(libhipcxx)
  #     at configure time, so libhipcxx must be staged before prim configures.
  #   Phase 2 (libhipcxx_tests, after PRIM): same source, tests on. The libhipcxx
  #     header tests include <hipcub/hipcub.hpp>, so they need prim to be built.
  #
  # Phase 2 also supplies the libhipcxx `test` artifact component; see the
  # "libhipcxx tests + artifact" block after PRIM. BUILD_TOPOLOGY.toml mirrors
  # this order: `prim` lists `libhipcxx` in artifact_deps.
  ##############################################################################

  set(libhipcxx_runtime_deps)
  # Used on Linux when amd-smi is available. amdsmi is only declared when
  # THEROCK_ENABLE_CORE_AMDSMI is ON (see core/CMakeLists.txt), so guard on the
  # target existing to keep narrow configs (e.g. THEROCK_ENABLE_LIBHIPCXX=ON /
  # THEROCK_ENABLE_ALL=OFF, as in the hipThreads nightly) from referencing a
  # non-existent target.
  if(NOT WIN32 AND TARGET amdsmi)
    list(APPEND libhipcxx_runtime_deps amdsmi)
  endif()

  therock_cmake_subproject_declare(libhipcxx
    # TODO: use this in case libhipcx is moved to e.g. rocm-libraries
    #EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/libhipcxx"
    EXTERNAL_SOURCE_DIR "${THEROCK_SOURCE_DIR}/math-libs/libhipcxx"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/libhipcxx"
    BACKGROUND_BUILD
    DEFAULT_GPU_TARGETS
      gfx942  # Fixes issue with empty target list for unsupported architectures.
    CMAKE_ARGS
      -DLIBHIPCXX_COPY_TO_BUILD=ON
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON # Needed for Ninja build?
      -DCMAKE_CXX_STANDARD=17
      -DLIBHIPCXX_INSTALL_INCLUDE_SUBDIR=hipccl # Install into include/hipccl/
      # Header/unit tests need hipCUB (which itself needs libhipcxx), so they
      # build in the separate libhipcxx_tests subproject after prim.
      -DLIBCUDACXX_ENABLE_LIBCUDACXX_TESTS=OFF
      -Dlibhipcxx_ENABLE_CMAKE_TESTS=OFF
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      rocm-cmake
    RUNTIME_DEPS
      amd-llvm
      hip-clr
      ${libhipcxx_runtime_deps}
  )
  therock_cmake_subproject_glob_c_sources(libhipcxx
    SUBDIRS
      .
  )
  therock_cmake_subproject_require_host_program(libhipcxx lit)
  therock_cmake_subproject_provide_package(libhipcxx libhipcxx lib/cmake/libhipcxx)
  therock_cmake_subproject_activate(libhipcxx)
endif(THEROCK_ENABLE_LIBHIPCXX)

# Set by the PRIM block below; consumed by libhipcxx_tests.
set(_libhipcxx_prim_build_deps)

if(THEROCK_ENABLE_PRIM)
  # THEROCK_FLAG_BUILD_HIPCCL selects between the unified hipCCL superbuild
  # (projects/hipccl/hipccl3) and the legacy separate rocPRIM/hipCUB/rocThrust
  # subprojects (projects/{rocprim,hipcub,rocthrust}). Both source trees exist
  # in rocm-libraries; this flag controls which TheRock builds and ships.
  if(THEROCK_FLAG_BUILD_HIPCCL)
    ##############################################################################
    # hipCCL (unified rocPRIM + hipCUB + rocThrust)
    #
    # rocPRIM, hipCUB and rocThrust are built together through the unified hipCCL
    # superbuild (projects/hipccl/hipccl3 in rocm-libraries) instead of as three
    # separate subprojects. The single subproject provides the per-component
    # rocprim/hipcub/rocthrust package configs plus a hipccl umbrella, so
    # downstream find_package() calls are unchanged. libhipcxx is built by its own
    # subproject (THEROCK_ENABLE_LIBHIPCXX), so it is disabled here.
    ##############################################################################

    therock_cmake_subproject_declare(hipCCL
      EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/hipccl/hipccl3"
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipCCL"
      CMAKE_ARGS
        -DHIP_PLATFORM=amd
        -DROCM_PATH=
        -DROCM_DIR=
        -DHIPCCL_BUILD_ALL=ON
        -DHIPCCL_BUILD_LIBHIPCXX=OFF
        # Until the rocm-libraries pin has the hipccl3 3.1 changes (where libhipcxx
        # is a hard requirement and rocThrust exports it), keep rocThrust off the
        # optional libhipcxx backend. libhipcxx is now built before hipCCL, so
        # without this rocThrust would link libhipcxx::libhipcxx but its installed
        # package config would not find_package(libhipcxx), breaking consumers.
        # Ignored (unused variable) by pins where the option no longer exists.
        -DROCTHRUST_USE_LIBHIPCXX=OFF
        -DBUILD_TEST=OFF
      COMPILER_TOOLCHAIN
        amd-hip
      BUILD_DEPS
        rocm-cmake
        # hipccl3 with the CCCL 3.1 changes requires libhipcxx via find_package at
        # configure time; it must be built and staged before hipCCL configures.
        libhipcxx
      RUNTIME_DEPS
        hip-clr
        ${THEROCK_BUNDLED_SQLITE3}
    )
    therock_cmake_subproject_glob_c_sources(hipCCL
      SUBDIRS
        .
    )
    therock_cmake_subproject_provide_package(hipCCL rocprim lib/cmake/rocprim)
    therock_cmake_subproject_provide_package(hipCCL hipcub lib/cmake/hipcub)
    therock_cmake_subproject_provide_package(hipCCL rocthrust lib/cmake/rocthrust)
    therock_cmake_subproject_provide_package(hipCCL hipccl lib/cmake/hipccl)
    therock_cmake_subproject_activate(hipCCL)

    if(THEROCK_BUILD_TESTING)
      # Separate background target so the prim test/benchmark binaries stay off
      # the critical path of libraries that only need the prim headers.
      therock_cmake_subproject_declare(hipCCL_tests
        EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/hipccl/hipccl3"
        ADDITIONAL_SOURCE_INPUTS
          # Test category helpers (TestCategories.cmake).
          "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
          ${_primlibs_benchmark_source_inputs}
        BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipCCL_tests"
        BACKGROUND_BUILD
        CMAKE_ARGS
          -DHIP_PLATFORM=amd
          -DROCM_PATH=
          -DROCM_DIR=
          -DHIPCCL_BUILD_ALL=ON
          -DHIPCCL_BUILD_LIBHIPCXX=OFF
          # Same as hipCCL above: see the ROCTHRUST_USE_LIBHIPCXX note there.
          -DROCTHRUST_USE_LIBHIPCXX=OFF
          -DBUILD_TEST=ON
          -DBUILD_BENCHMARK=${_primlibs_benchmark_enable}
          -DUSE_SYSTEM_LIB=ON
        CMAKE_INCLUDES
          ${_primlibs_benchmark_includes}
        COMPILER_TOOLCHAIN
          amd-hip
        BUILD_DEPS
          rocm-cmake
          therock-googletest
          rocRAND
          hipCCL
          libhipcxx
          ${_primlibs_benchmark_deps}
        RUNTIME_DEPS
          hip-clr
          ${THEROCK_BUNDLED_SQLITE3}
      )
      therock_cmake_subproject_glob_c_sources(hipCCL_tests
        SUBDIRS
          .
      )
      therock_cmake_subproject_activate(hipCCL_tests)
    endif()

    set(_prim_subproject_deps
      hipCCL
    )

    if(THEROCK_BUILD_TESTING)
      list(APPEND _prim_subproject_deps hipCCL_tests)
    endif()
    set(_prim_build_dep hipCCL)
    set(_libhipcxx_prim_build_deps hipCCL)
    set(_prim_artifact_descriptor artifact-prim.toml)
  else()
    ##############################################################################
    # rocPRIM
    ##############################################################################

    therock_cmake_subproject_declare(rocPRIM
      EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/rocprim"
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocPRIM"
      CMAKE_ARGS
        -DHIP_PLATFORM=amd
        -DROCM_PATH=
        -DROCM_DIR=
        -DBUILD_TEST=OFF
      COMPILER_TOOLCHAIN
        amd-hip
      BUILD_DEPS
        rocm-cmake
      RUNTIME_DEPS
        hip-clr
    )
    therock_cmake_subproject_glob_c_sources(rocPRIM
      SUBDIRS
        .
    )
    therock_cmake_subproject_provide_package(rocPRIM rocprim lib/cmake/rocprim)
    therock_cmake_subproject_activate(rocPRIM)

    set(_rocprim_tests_enabled OFF)
    if (THEROCK_BUILD_TESTING)
      therock_check_subproject_targets(_rocprim_tests_enabled rocPRIM_tests)
    endif()

    if(THEROCK_BUILD_TESTING AND _rocprim_tests_enabled)
      ##############################################################################
      # rocPRIM tests
      ##############################################################################

      # rocPRIM_tests declared as a separate target to stop the tests from clogging up the critical build path for libs
      # that depend on rocPRIM.
      # Passing BACKGROUND_BUILD ensures that the tests aren't built (too) concurrently with other projects that are demanding.
      therock_cmake_subproject_declare(rocPRIM_tests
        EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/rocprim"
        ADDITIONAL_SOURCE_INPUTS
          # Test category helpers (TestCategories.cmake).
          "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
          ${_primlibs_benchmark_source_inputs}
        BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocPRIM_tests"
        BACKGROUND_BUILD
        CMAKE_ARGS
          -DHIP_PLATFORM=amd
          -DROCM_PATH=
          -DROCM_DIR=
          -DBUILD_TEST=ON
          -DBUILD_BENCHMARK=${_primlibs_benchmark_enable}
          -DUSE_SYSTEM_LIB=ON
        CMAKE_INCLUDES
          ${_primlibs_benchmark_includes}
        COMPILER_TOOLCHAIN
          amd-hip
        BUILD_DEPS
          rocm-cmake
          therock-googletest
          rocPRIM
          ${_primlibs_benchmark_deps}
        RUNTIME_DEPS
          hip-clr
      )
      therock_cmake_subproject_glob_c_sources(rocPRIM_tests
        SUBDIRS
          .
      )
      therock_cmake_subproject_activate(rocPRIM_tests)
    endif(THEROCK_BUILD_TESTING AND _rocprim_tests_enabled)

    set(_hipcub_tests_enabled OFF)
    if (THEROCK_BUILD_TESTING)
      therock_check_subproject_targets(_hipcub_tests_enabled hipCUB_tests)
    endif()

    therock_cmake_subproject_declare(hipCUB
      EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/hipcub"
      ADDITIONAL_SOURCE_INPUTS
        # Test category helpers (TestCategories.cmake).
        "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
        ${_primlibs_benchmark_source_inputs}
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipCUB"
      BACKGROUND_BUILD
      CMAKE_ARGS
        -DHIP_PLATFORM=amd
        -DROCM_PATH=
        -DROCM_DIR=
        -DBUILD_TEST=${_hipcub_tests_enabled}
        -DBUILD_BENCHMARK=${_primlibs_benchmark_enable}
      CMAKE_INCLUDES
        ${_primlibs_benchmark_includes}
      COMPILER_TOOLCHAIN
        amd-hip
      BUILD_DEPS
        rocm-cmake
        rocPRIM
        therock-googletest
        ${_primlibs_benchmark_deps}
      RUNTIME_DEPS
        hip-clr
    )
    therock_cmake_subproject_glob_c_sources(hipCUB
      SUBDIRS
        .
    )
    therock_cmake_subproject_provide_package(hipCUB hipcub lib/cmake/hipcub)
    therock_cmake_subproject_activate(hipCUB)

    set(_rocthrust_tests_enabled OFF)
    if(THEROCK_BUILD_TESTING)
      therock_check_subproject_targets(_rocthrust_tests_enabled rocThrust_tests)
    endif()

    therock_cmake_subproject_declare(rocThrust
      EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/rocthrust"
      ADDITIONAL_SOURCE_INPUTS
        # Test category helpers (TestCategories.cmake).
        "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
        ${_primlibs_benchmark_source_inputs}
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocThrust"
      BACKGROUND_BUILD
      CMAKE_ARGS
        -DHIP_PLATFORM=amd
        -DROCM_PATH=
        -DROCM_DIR=
        -DBUILD_TEST=${_rocthrust_tests_enabled}
        -DBUILD_BENCHMARK=${_primlibs_benchmark_enable}
        # See the ROCTHRUST_USE_LIBHIPCXX note in the hipCCL block above. Here it
        # also keeps the strict package provider from rejecting rocThrust's
        # optional find_package(libhipcxx), which this subproject does not declare.
        -DROCTHRUST_USE_LIBHIPCXX=OFF
      CMAKE_INCLUDES
        ${_primlibs_benchmark_includes}
      COMPILER_TOOLCHAIN
        amd-hip
      BUILD_DEPS
        rocm-cmake
        rocPRIM
        rocRAND
        therock-googletest
        ${_primlibs_benchmark_deps}
      RUNTIME_DEPS
        hip-clr
        ${THEROCK_BUNDLED_SQLITE3}
    )
    therock_cmake_subproject_glob_c_sources(rocThrust
      SUBDIRS
        .
    )
    therock_cmake_subproject_provide_package(rocThrust rocthrust lib/cmake/rocthrust)
    therock_cmake_subproject_activate(rocThrust)

    set(_prim_subproject_deps
      rocPRIM
      hipCUB
      rocThrust
    )

    if(THEROCK_BUILD_TESTING)
      list(APPEND _prim_subproject_deps rocPRIM_tests)
    endif()
    set(_prim_build_dep rocPRIM)
    set(_libhipcxx_prim_build_deps rocPRIM hipCUB rocThrust)
    set(_prim_artifact_descriptor artifact-prim-legacy.toml)
  endif()

  therock_provide_artifact(prim
    DESCRIPTOR ${_prim_artifact_descriptor}
    COMPONENTS
      dbg
      dev
      doc
      test
    SUBPROJECT_DEPS
      ${_prim_subproject_deps}
  )
endif(THEROCK_ENABLE_PRIM)

if(THEROCK_ENABLE_LIBHIPCXX)
  ##############################################################################
  # libhipcxx tests + artifact (phase 2 of 2, built AFTER prim)
  #
  # See "libhipcxx (phase 1 of 2)" above for why libhipcxx is built in two phases.
  # Declared after PRIM because the libhipcxx header tests include
  # <hipcub/hipcub.hpp>, while hipCUB requires libhipcxx at configure time. The
  # main libhipcxx subproject (tests off) is therefore a build dep of prim, and
  # the tests build here, depending on both.
  #
  # Requires prim: without it nothing provides hipCUB and the header tests fail
  # on <hipcub/hipcub.hpp>. Prim-off builds (e.g. a hipThreads-only config) skip
  # the tests and ship no libhipcxx `test` component; no job that fetches it
  # runs without prim.
  ##############################################################################
  set(_libhipcxx_artifact_subproject_deps libhipcxx)

  if(THEROCK_BUILD_TESTING AND THEROCK_ENABLE_PRIM)
    therock_cmake_subproject_declare(libhipcxx_tests
      EXTERNAL_SOURCE_DIR "${THEROCK_SOURCE_DIR}/math-libs/libhipcxx"
      BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/libhipcxx_tests"
      BACKGROUND_BUILD
      DEFAULT_GPU_TARGETS
        gfx942  # Fixes issue with empty target list for unsupported architectures.
      CMAKE_ARGS
        -DLIBHIPCXX_COPY_TO_BUILD=ON
        -DHIP_PLATFORM=amd
        -DROCM_PATH=
        -DROCM_DIR=
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON # Needed for Ninja build?
        -DCMAKE_CXX_STANDARD=17
        -DLIBHIPCXX_INSTALL_INCLUDE_SUBDIR=hipccl
      CMAKE_INCLUDES
        therock_explicit_finders.cmake
      COMPILER_TOOLCHAIN
        amd-hip
      BUILD_DEPS
        rocm-cmake
        libhipcxx
        ${_libhipcxx_prim_build_deps}
      RUNTIME_DEPS
        amd-llvm
        hip-clr
        ${libhipcxx_runtime_deps}
    )
    therock_cmake_subproject_glob_c_sources(libhipcxx_tests
      SUBDIRS
        .
    )
    therock_cmake_subproject_require_host_program(libhipcxx_tests lit)
    therock_cmake_subproject_activate(libhipcxx_tests)
    list(APPEND _libhipcxx_artifact_subproject_deps libhipcxx_tests)
  endif()

  therock_provide_artifact(libhipcxx
    DESCRIPTOR artifact-libhipcxx.toml
    COMPONENTS
      dbg
      dev
      lib
      test
    SUBPROJECT_DEPS
      ${_libhipcxx_artifact_subproject_deps}
  )
endif(THEROCK_ENABLE_LIBHIPCXX)

set(_fft_enabled OFF)
if(THEROCK_ENABLE_FFT)
  therock_check_subproject_targets(_fft_enabled rocFFT)
endif()
set(_fft_enabled ${_fft_enabled} PARENT_SCOPE)

if(THEROCK_ENABLE_FFT AND _fft_enabled)
  if(WIN32)
    # TODO(#36): enable once `rocfft_aot_helper.exe` can access hiprtc0605.dll
    #   "The code execution cannot proceed because hiprtc0605.dll was not found."
    set(_fft_kernel_cache_enable "OFF")
  else()
    set(_fft_kernel_cache_enable "ON")
  endif()

  ##############################################################################
  # rocFFT
  ##############################################################################
  set(_fft_subproject_names)

  therock_cmake_subproject_declare(rocFFT
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/rocfft"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocFFT"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      -DBUILD_CLIENTS=OFF
      -DBUILD_SHARED_LIBS=ON
      -DUSE_HIPRAND=ON
      -DROCFFT_KERNEL_CACHE_ENABLE=${_fft_kernel_cache_enable}
      -DBUILD_CLIENTS_TESTS=${THEROCK_BUILD_TESTING}
      -DBUILD_CLIENTS_BENCH=${THEROCK_BUILD_TESTING}
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      rocm-cmake
      therock-googletest
      therock-fftw3
      therock-fftw3f
    RUNTIME_DEPS
      hip-clr
      hipRAND
  )
  therock_cmake_subproject_glob_c_sources(rocFFT
    SUBDIRS
      .
  )
  therock_cmake_subproject_provide_package(rocFFT rocfft lib/cmake/rocfft)
  therock_cmake_subproject_activate(rocFFT)
  list(APPEND _fft_subproject_names rocFFT)

  ##############################################################################
  # hipFFT
  ##############################################################################

  therock_cmake_subproject_declare(hipFFT
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/hipfft"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipFFT"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      -DBUILD_SHARED_LIBS=ON
      -DBUILD_CLIENTS_TESTS=${THEROCK_BUILD_TESTING}
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      rocm-cmake
      therock-googletest
      therock-fftw3
      therock-fftw3f
    RUNTIME_DEPS
      hip-clr
      rocFFT
  )
  therock_cmake_subproject_glob_c_sources(hipFFT
    SUBDIRS
      .
  )
  therock_cmake_subproject_provide_package(hipFFT hipfft lib/cmake/hipfft)
  therock_cmake_subproject_activate(hipFFT)
  list(APPEND _fft_subproject_names hipFFT)

  ##############################################################################
  # fft artifact
  ##############################################################################

  therock_provide_artifact(fft
    DESCRIPTOR artifact-fft.toml
    COMPONENTS
      dbg
      dev
      doc
      lib
      run
      test
    SUBPROJECT_DEPS ${_fft_subproject_names}
  )
endif(THEROCK_ENABLE_FFT AND _fft_enabled)

# The BLAS group (incl. sparse/solver) is anchored on rocBLAS: if every requested
# target is excluded for rocBLAS (e.g. an amdgcnspirv-only shard), none of the
# group can build, so skip it instead of configuring with an empty target list.
set(_blas_enabled OFF)
if(THEROCK_ENABLE_BLAS)
  therock_check_subproject_targets(_blas_enabled rocBLAS)
endif()
set(_blas_enabled ${_blas_enabled} PARENT_SCOPE)

if(THEROCK_ENABLE_BLAS AND _blas_enabled)
  add_subdirectory(support)
  add_subdirectory(BLAS)
endif()

if(THEROCK_ENABLE_ROCWMMA)
  set(_rocwmma_build_samples ON)
  set(_rocwmma_build_tests ${THEROCK_BUILD_TESTING})
  set(_rocwmma_enable_benchmarks ${THEROCK_ROCWMMA_ENABLE_BENCHMARKS})
  set(_rocwmma_artifact_components dbg dev lib test)

  # rocWMMA intentionally supports only targets with MFMA/WMMA instructions.
  # Use the same target filtering metadata as CK to recognize all-filtered
  # shards, but keep the host/API subproject declared for downstream users.
  # For those shards, omit only target-dependent samples/tests/benchmarks so
  # they do not publish an untransformed rocwmma_test_generic artifact.
  if(THEROCK_AMDGPU_TARGETS AND NOT "${THEROCK_AMDGPU_TARGETS}" MATCHES "-NOTFOUND$")
    therock_filter_amdgpu_targets(
      _rocwmma_gpu_targets rocWMMA ${THEROCK_AMDGPU_TARGETS})
    if(NOT _rocwmma_gpu_targets)
      string(JOIN " " _rocwmma_requested_targets ${THEROCK_AMDGPU_TARGETS})
      message(STATUS
        "rocWMMA: no supported GPU targets remain after filtering "
        "(${_rocwmma_requested_targets}); disabling samples, tests, "
        "and benchmarks.")
      set(_rocwmma_build_samples OFF)
      set(_rocwmma_build_tests OFF)
      set(_rocwmma_enable_benchmarks OFF)
      list(REMOVE_ITEM _rocwmma_artifact_components test)
    endif()
  endif()

  ##############################################################################
  # rocWMMA
  ##############################################################################

  # Configure optional dependencies
  set(_rocwmma_optional_deps)
  if(_rocwmma_enable_benchmarks)
    list(APPEND _rocwmma_optional_deps amdsmi)
  endif()
  # rocBLAS is only used for test validation/benchmarks.
  if(_blas_enabled)
    list(APPEND _rocwmma_optional_deps rocBLAS)
  endif()

  therock_cmake_subproject_declare(rocWMMA
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/rocwmma"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocWMMA"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      "-DROCWMMA_BUILD_SAMPLES=${_rocwmma_build_samples}"
      "-DROCWMMA_BUILD_TESTS=${_rocwmma_build_tests}"
      "-DROCWMMA_VALIDATE_WITH_ROCBLAS=${_blas_enabled}"
      "-DROCWMMA_BENCHMARK_WITH_ROCBLAS=${_rocwmma_enable_benchmarks}"
      "-DROCWMMA_BUILD_BENCHMARK_TESTS=${_rocwmma_enable_benchmarks}"
      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON # Needed for Ninja build
      -DROCWMMA_USE_SYSTEM_GOOGLETEST=ON # Use therock-googletest
      -DROCWMMA_OFFLOAD_JOBS=1 # Limit the number of concurrent offload jobs to avoid inflating peak memory.
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      rocm-cmake
      therock-googletest
    RUNTIME_DEPS
      hip-clr
      ${_rocwmma_optional_deps}
  )
  therock_cmake_subproject_glob_c_sources(rocWMMA
    SUBDIRS
      .
  )
  therock_cmake_subproject_provide_package(rocWMMA rocwmma lib/cmake/rocwmma)
  therock_cmake_subproject_activate(rocWMMA)

  therock_provide_artifact(rocwmma
    DESCRIPTOR artifact-rocwmma.toml
    COMPONENTS
      ${_rocwmma_artifact_components}
    SUBPROJECT_DEPS
      rocWMMA
  )
endif(THEROCK_ENABLE_ROCWMMA)

set(_rocalution_enabled OFF)
if(THEROCK_ENABLE_ROCALUTION)
  set(_rocalution_enabled ON)
  therock_check_subproject_targets(_rocalution_enabled rocALUTION)
endif()
set(_rocalution_enabled ${_rocalution_enabled} PARENT_SCOPE)

if(THEROCK_ENABLE_ROCALUTION AND _rocalution_enabled)
  ##############################################################################
  # rocALUTION
  ##############################################################################

  therock_cmake_subproject_declare(rocALUTION
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/rocalution"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocALUTION"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      -DSUPPORT_HIP=ON
      -DSUPPORT_MPI=OFF
      -DBUILD_CLIENTS_TESTS=${THEROCK_BUILD_TESTING}
      -DBUILD_CLIENTS_BENCHMARKS=OFF
      -DBUILD_CLIENTS_SAMPLES=OFF
      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON # Needed for Ninja build
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      rocm-cmake
      ${_prim_build_dep}
      therock-googletest
    RUNTIME_DEPS
      hip-clr
      rocBLAS
      rocSPARSE
      rocRAND
  )
  therock_cmake_subproject_glob_c_sources(rocALUTION
    SUBDIRS
      .
  )
  therock_cmake_subproject_provide_package(rocALUTION rocalution lib/cmake/rocalution)
  therock_cmake_subproject_activate(rocALUTION)

  therock_provide_artifact(rocalution
    DESCRIPTOR artifact-rocalution.toml
    COMPONENTS
      dbg
      dev
      lib
      test
    SUBPROJECT_DEPS
      rocALUTION
  )
endif(THEROCK_ENABLE_ROCALUTION AND _rocalution_enabled)

# Most libraries need to depend on the profiler, but is conditionally only used
# on Posix.
set(optional_profiler_deps)
if(THEROCK_FLAG_INCLUDE_PROFILER)
  list(APPEND optional_profiler_deps roctracer rocprofiler-sdk)
endif()

# composable_kernel only supports a subset of gfx targets (per its own
# rocm_check_target_ids allowlist). The per-arch EXCLUDE_TARGET_PROJECTS
# mechanism in cmake/therock_amdgpu_targets.cmake removes unsupported arches
# from the CK subproject's GPU_TARGETS at activate time. If no targets remain
# after that filter (e.g. a single-arch shard for a CK-unsupported arch),
# declaring CK with an empty GPU_TARGETS list breaks CK's own HIP try-compile
# with "HIP_ARCHITECTURES is empty", so flip the global gate off here and let
# MIOpen build with MIOPEN_USE_COMPOSABLEKERNEL=OFF.
# See https://github.com/ROCm/TheRock/issues/4836
set(_ck_enabled ${THEROCK_ENABLE_COMPOSABLE_KERNEL})
if(_ck_enabled)
  therock_filter_amdgpu_targets(_ck_targets composable_kernel ${THEROCK_AMDGPU_TARGETS})
  if(NOT _ck_targets)
    message(STATUS
      "composable_kernel: no supported gfx targets remain after filtering "
      "(THEROCK_AMDGPU_TARGETS='${THEROCK_AMDGPU_TARGETS}'); skipping subproject.")
    set(_ck_enabled OFF)
  endif()
endif()
# composable_kernel now lives in math-libs but MIOpen (in ml-libs) gates its CK
# usage on _ck_enabled. math-libs is configured before ml-libs, so push the
# resolved value to the parent scope where ml-libs will inherit it.
set(_ck_enabled ${_ck_enabled} PARENT_SCOPE)

if(_ck_enabled)
  ##############################################################################
  # Composable_kernel
  ##############################################################################

  # CK's prebuilt instance libraries are only consumed by MIOpen: hipTensor
  # instantiates the CK templates itself and only needs the CK headers and
  # CMake package, which CK installs in every mode. So build only the libraries
  # MIOpen needs (MIOPEN_REQ_LIBS_ONLY), and when MIOpen does not use CK in this
  # build (e.g. a hipTensor-only build), install just the headers and CMake
  # package instead of compiling any instance library (CK_HEADERS_ONLY).
  if(THEROCK_ENABLE_MIOPEN AND THEROCK_MIOPEN_USE_COMPOSABLE_KERNEL)
    set(_ck_headers_only OFF)
  else()
    set(_ck_headers_only ON)
    message(STATUS "composable_kernel: no CK instance library consumer enabled; installing headers only")
  endif()

  therock_cmake_subproject_declare(composable_kernel
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/composablekernel"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/composable_kernel"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      "-DBUILD_TESTING=${THEROCK_BUILD_TESTING}"
      -DMIOPEN_REQ_LIBS_ONLY=ON
      "-DCK_HEADERS_ONLY=${_ck_headers_only}"
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      rocm-cmake
    RUNTIME_DEPS
      hip-clr
      rocm-half
      rocRAND
      ${THEROCK_BUNDLED_BZIP2}
      ${optional_profiler_deps}
  )
  therock_cmake_subproject_provide_package(composable_kernel composable_kernel lib/cmake/composable_kernel)

  therock_cmake_subproject_activate(composable_kernel)

  therock_provide_artifact(composable-kernel
    DESCRIPTOR artifact-composable-kernel.toml
    COMPONENTS
      dbg
      dev
      doc
      lib
    SUBPROJECT_DEPS
      composable_kernel
  )
endif()

# Gate on _ck_enabled so CK-less families don't publish a stub-only hipTensor
# _generic that would clobber the real library _generic on the shared artifact key.
if(THEROCK_ENABLE_HIPTENSOR AND _ck_enabled)
  ##############################################################################
  # hipTensor
  ##############################################################################

  # The test clients sample the GPU clocks during their benchmark timing loops
  # with amd-smi, which is Linux-only and declared only when
  # THEROCK_ENABLE_CORE_AMDSMI is ON. Without it the clients report no clocks.
  set(_hiptensor_optional_deps)
  if(NOT WIN32 AND TARGET amdsmi)
    list(APPEND _hiptensor_optional_deps amdsmi)
  endif()

  therock_cmake_subproject_declare(hipTensor
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/hiptensor"
    ADDITIONAL_SOURCE_INPUTS
      # Test category helpers (TestCategories.cmake).
      "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/shared/ctest"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipTensor"
    BACKGROUND_BUILD
    CMAKE_ARGS
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      "-DHIPTENSOR_BUILD_TESTS=${THEROCK_BUILD_TESTING}"
      -DHIPTENSOR_USE_SYSTEM_GOOGLETEST=ON # Use therock-googletest
      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON # Needed for Ninja build
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      rocm-cmake
      therock-googletest
      composable_kernel
    RUNTIME_DEPS
      hip-clr
      ${_hiptensor_optional_deps}
  )
  therock_cmake_subproject_glob_c_sources(hipTensor
    SUBDIRS
      .
  )
  therock_cmake_subproject_provide_package(hipTensor hiptensor lib/cmake/hiptensor)
  therock_cmake_subproject_activate(hipTensor)

  therock_provide_artifact(hiptensor
    DESCRIPTOR artifact-hiptensor.toml
    COMPONENTS
      dbg
      dev
      lib
      test
    SUBPROJECT_DEPS
      hipTensor
  )
endif()

if(THEROCK_ENABLE_HIPTHREADS)
  ##############################################################################
  # hipthreads
  ##############################################################################

  therock_cmake_subproject_declare(hipthreads
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_LIBRARIES_SOURCE_DIR}/projects/hipthreads"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipthreads"
    BACKGROUND_BUILD
    # libhipthreads.a is a static archive of device bitcode that is identical
    # regardless of which per-arch shard builds it. Build all test targets once
    # and publish a single target-neutral (_generic) artifact (see TARGET_NEUTRAL
    # on therock_provide_artifact below) so per-arch CI upload races are harmless.
    USE_TEST_AMDGPU_TARGETS
    CMAKE_ARGS
      -DHIPTHREADS_COPY_TO_BUILD=ON
      -DHIP_PLATFORM=amd
      -DROCM_PATH=
      -DROCM_DIR=
      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
      -DCMAKE_CXX_STANDARD=17
      # hipThreads compiles with -Werror plus strict warnings (-Wshadow,
      # -Wold-style-cast, ...). The HIP runtime headers are included with -I
      # (not -isystem) and trip those warnings, so disable -Werror here.
      -DDISABLE_WERROR=ON
    CMAKE_INCLUDES
      therock_explicit_finders.cmake
    COMPILER_TOOLCHAIN
      amd-hip
    BUILD_DEPS
      rocm-cmake
      libhipcxx
    RUNTIME_DEPS
      amd-llvm
      hip-clr
  )
  therock_cmake_subproject_glob_c_sources(hipthreads
    SUBDIRS
      .
  )
  therock_cmake_subproject_require_host_program(hipthreads lit)
  therock_cmake_subproject_activate(hipthreads)

  therock_provide_artifact(hipthreads
    TARGET_NEUTRAL
    DESCRIPTOR artifact-hipthreads.toml
    COMPONENTS
      dev
      test
    SUBPROJECT_DEPS
      hipthreads
  )
endif(THEROCK_ENABLE_HIPTHREADS)
