 # Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# ROCm Emulation Tools

set(THEROCK_ROCJITSU_TEST_JOBS "1" CACHE STRING
  "Number of parallel jobs for rocJITsu tests")

if(THEROCK_ENABLE_ROCJITSU)
  ##############################################################################
  # rocjitsu
  #
  # ROCm Just-in-Time Suite: simulation, virtualization, and instrumentation
  # tools for AMD GPU applications. Provides ISA-level execution of AMD GPU
  # and RISC-V machine code from HIP fat binaries without requiring GPU
  # hardware.
  ##############################################################################

  therock_cmake_subproject_declare(rocjitsu
    USE_DIST_AMDGPU_TARGETS
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/emulation/rocjitsu"
    ADDITIONAL_SOURCE_INPUTS
      # Adds runtimes/api-headers (HSA and Linux UAPI headers) as a subdirectory.
      "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/runtimes/api-headers"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocjitsu"
    CMAKE_ARGS
      -DBUILD_TESTING=${THEROCK_BUILD_TESTING}
      -DRJ_INSTALL_MINIDEBUGINFO=ON
      -DROCJITSU_BUILD_EMBED_LIBRARY=${THEROCK_ENABLE_ROCJITSU_EMBED}
    RUNTIME_DEPS
      ${THEROCK_BUNDLED_ZLIB}
      ${THEROCK_BUNDLED_ZSTD}
    INSTALL_RPATH_DIRS
      lib
  )

  therock_cmake_subproject_glob_c_sources(rocjitsu
    SUBDIRS
      lib
      tools
      tests
  )

  therock_cmake_subproject_activate(rocjitsu)

  therock_cmake_subproject_build_test(rocjitsu
    COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure --no-tests=error
      -j "${THEROCK_ROCJITSU_TEST_JOBS}"
  )

  therock_test_validate_shared_lib(PATH rocjitsu/dist/lib
    LIB_NAMES
      librocjitsu.so
  )
  therock_provide_artifact(rocjitsu
    TARGET_NEUTRAL
    DESCRIPTOR artifact-rocjitsu.toml
    COMPONENTS
      dbg
      dev
      lib
      run
    SUBPROJECT_DEPS
      rocjitsu
  )
endif()

if(THEROCK_ENABLE_ROCJITSU_EMBED)
  # The simulator and its embedding library share one rocjitsu build. Give
  # the embedding runtime its own stage so it can be installed independently.
  therock_cmake_subproject_declare(rocjitsu-embed
    DISABLE_AMDGPU_TARGETS
    NO_MERGE_COMPILE_COMMANDS
    EXTERNAL_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/rocjitsu-embed"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocjitsu-embed"
    CMAKE_ARGS
      -DROCJITSU_EMBED_LIBRARY=${CMAKE_CURRENT_BINARY_DIR}/rocjitsu/dist/lib/librocjitsu_embed.so
      -DROCJITSU_EMBED_HELPER=${CMAKE_CURRENT_BINARY_DIR}/rocjitsu/dist/libexec/rocjitsu-embed/rocjitsu-memory
    BUILD_DEPS
      rocjitsu
    RUNTIME_DEPS
      ${THEROCK_BUNDLED_ZLIB}
      ${THEROCK_BUNDLED_ZSTD}
  )
  therock_cmake_subproject_activate(rocjitsu-embed)

  therock_test_validate_shared_lib(PATH rocjitsu-embed/dist/lib
    LIB_NAMES
      librocjitsu_embed.so
  )

  therock_provide_artifact(rocjitsu-embed
    TARGET_NEUTRAL
    DESCRIPTOR artifact-rocjitsu-embed.toml
    COMPONENTS
      lib
    SUBPROJECT_DEPS
      rocjitsu-embed
  )

  if(THEROCK_BUILD_TESTING AND NOT THEROCK_SANITIZER)
    set(_rocjitsu_embed_test_args
      "${THEROCK_BINARY_DIR}/artifacts/rocjitsu-embed_lib_generic/emulation/rocjitsu-embed/stage"
      "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/emulation/rocjitsu/tests/race-detector/race_test_config.json"
    )
    foreach(_runtime_dep ${THEROCK_BUNDLED_ZLIB} ${THEROCK_BUNDLED_ZSTD})
      get_target_property(_runtime_dep_dist "${_runtime_dep}" THEROCK_DIST_DIR)
      list(APPEND _rocjitsu_embed_test_args
        --dependency-root "${_runtime_dep_dist}"
      )
    endforeach()
    add_test(
      NAME therock-rocjitsu-embed
      COMMAND "${CMAKE_COMMAND}" -E env --unset=LD_LIBRARY_PATH
        "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/rocjitsu-embed/install_test.py"
        ${_rocjitsu_embed_test_args}
    )
  endif()
endif()

if(THEROCK_ENABLE_ROCJITSU_HOTSWAP)
  # Artifact descriptors must own distinct stage directories. Re-stage the
  # already-built hook without rebuilding rocjitsu so it can remain a
  # separately selectable artifact.
  therock_cmake_subproject_declare(rocjitsu-hotswap
    DISABLE_AMDGPU_TARGETS
    NO_MERGE_COMPILE_COMMANDS
    EXTERNAL_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/rocjitsu-hotswap"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/rocjitsu-hotswap"
    CMAKE_ARGS
      -DROCJITSU_HOTSWAP_LIBRARY=${CMAKE_CURRENT_BINARY_DIR}/rocjitsu/dist/lib/libhsa_hotswap_rocjitsu.so
      -DROCJITSU_HOTSWAP_TRANSLATOR_LIBRARY=${CMAKE_CURRENT_BINARY_DIR}/rocjitsu/dist/lib/librocjitsu_gfx1250_b0_to_a0.so
    BUILD_DEPS
      rocjitsu
    RUNTIME_DEPS
      ${THEROCK_BUNDLED_ZLIB}
      ${THEROCK_BUNDLED_ZSTD}
  )

  therock_cmake_subproject_activate(rocjitsu-hotswap)

  therock_test_validate_shared_lib(PATH rocjitsu-hotswap/dist/lib
    LIB_NAMES
      libhsa_hotswap_rocjitsu.so
  )

  therock_provide_artifact(rocjitsu-hotswap
    TARGET_NEUTRAL
    DESCRIPTOR artifact-rocjitsu-hotswap.toml
    COMPONENTS
      lib
    SUBPROJECT_DEPS
      rocjitsu-hotswap
  )
endif()

if(THEROCK_ENABLE_MIRAGE)
  ##############################################################################
  # mirage
  #
  # User-facing UX (CLI + embedded web dashboard) for the rocjitsu GPU emulator
  # and other emulator backends. The project is a Rust workspace wrapped by a
  # thin CMake layer that drives cargo; the build produces the unified `mirage`
  # binary. Building the dashboard SPA requires Node.js 20.19+ and npm on PATH.
  ##############################################################################

  therock_cmake_subproject_declare(mirage
    DISABLE_AMDGPU_TARGETS
    NO_MERGE_COMPILE_COMMANDS
    EXTERNAL_SOURCE_DIR "${THEROCK_ROCM_SYSTEMS_SOURCE_DIR}/emulation/mirage"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/mirage"
    CMAKE_ARGS
      -DMIRAGE_CARGO_PROFILE=release
  )

  therock_cmake_subproject_activate(mirage)

  therock_cmake_subproject_build_test(mirage
    COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure --no-tests=error
  )

  therock_provide_artifact(mirage
    TARGET_NEUTRAL
    DESCRIPTOR artifact-mirage.toml
    COMPONENTS
      dbg
      dev
      run
    SUBPROJECT_DEPS
      mirage
  )
endif()
