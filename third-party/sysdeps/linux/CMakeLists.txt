# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Core sysdeps: This artifact includes libraries that are widely used and are
# typically available on base systems. All of these should be small, fast to
# build, and high fanout to the codebase at large.
# Alpha order unless dependency order needed.
if(THEROCK_ENABLE_SYSDEPS)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../common/bzip2" "${CMAKE_CURRENT_BINARY_DIR}/bzip2")
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../common/libbacktrace" "${CMAKE_CURRENT_BINARY_DIR}/libbacktrace")
  add_subdirectory(libcap)
  add_subdirectory(libdrm)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../common/liblzma" "${CMAKE_CURRENT_BINARY_DIR}/liblzma")
  add_subdirectory(libmnl)
  add_subdirectory(libnl)
  add_subdirectory(numactl)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../common/sqlite3" "${CMAKE_CURRENT_BINARY_DIR}/sqlite3")
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../common/zlib" "${CMAKE_CURRENT_BINARY_DIR}/zlib")
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../common/zstd" "${CMAKE_CURRENT_BINARY_DIR}/zstd")

  # Core system deps that depend on the above.
  add_subdirectory(elfutils)
  add_subdirectory(libiberty)

  set(_core_sysdeps
    bzip2 elfutils libbacktrace libcap libdrm libiberty liblzma libmnl libnl numactl
    sqlite3 zlib zstd)
  list(TRANSFORM _core_sysdeps PREPEND therock- OUTPUT_VARIABLE _core_sysdep_targets)

  therock_provide_artifact(sysdeps
    TARGET_NEUTRAL
    DESCRIPTOR artifact.toml
    COMPONENTS
      dev
      doc
      lib
      run
    SUBPROJECT_DEPS
      ${_core_sysdep_targets}
  )

  # zlib is a static archive with hidden symbols, so each library that uses it
  # links a private copy (see common/zlib). Check that, and that no core sysdep
  # exports, imports or loads a zlib that another library in the process could
  # bind to (https://github.com/ROCm/TheRock/issues/10488). The check covers
  # every global symbol of the zlib archive; --symbols is the minimum set.
  set(_zlib_check_dirs)
  foreach(_target IN LISTS _core_sysdep_targets)
    therock_cmake_subproject_dist_dir(_dist_dir "${_target}")
    list(APPEND _zlib_check_dirs "${_dist_dir}/lib/rocm_sysdeps/lib")
  endforeach()
  set(_readelf "${CMAKE_READELF}")
  if(NOT _readelf)
    set(_readelf readelf)
  endif()
  add_test(
    NAME sysdeps-zlib-private
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../common/zlib/check_hidden_symbols.py"
      ${_zlib_check_dirs}
      --readelf "${_readelf}"
      --library z
      --symbols
        adler32 compress2 crc32 deflate inflate uncompress zlibVersion
        gzclose gzdopen gzerror gzgets gzopen gzopen64 gzread gzwrite
  )
endif()

# Optional sysdep: amd-mesa
if(THEROCK_ENABLE_SYSDEPS_AMD_MESA)
  add_subdirectory(amd-mesa)
  therock_provide_artifact(sysdeps-amd-mesa
    TARGET_NEUTRAL
    DESCRIPTOR artifact-amd-mesa.toml
    COMPONENTS
      dev
      lib
    SUBPROJECT_DEPS
      therock-amd-mesa
  )
endif()

# Optional sysdep: expat
if(THEROCK_ENABLE_SYSDEPS_EXPAT)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../common/expat" "${CMAKE_CURRENT_BINARY_DIR}/expat")
  therock_provide_artifact(sysdeps-expat
    TARGET_NEUTRAL
    DESCRIPTOR artifact-expat.toml
    COMPONENTS
      dev
      doc
      lib
    SUBPROJECT_DEPS
      therock-expat
  )
endif()

# Optional sysdep: gmp
if(THEROCK_ENABLE_SYSDEPS_GMP)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../common/gmp" "${CMAKE_CURRENT_BINARY_DIR}/gmp")
  therock_provide_artifact(sysdeps-gmp
    TARGET_NEUTRAL
    DESCRIPTOR artifact-gmp.toml
    COMPONENTS
      dev
      doc
      lib
    SUBPROJECT_DEPS
      therock-gmp
  )
endif()

# Optional sysdep: mpfr (depends on gmp)
if(THEROCK_ENABLE_SYSDEPS_MPFR)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../common/mpfr" "${CMAKE_CURRENT_BINARY_DIR}/mpfr")
  therock_provide_artifact(sysdeps-mpfr
    TARGET_NEUTRAL
    DESCRIPTOR artifact-mpfr.toml
    COMPONENTS
      dev
      doc
      lib
    SUBPROJECT_DEPS
      therock-mpfr
  )
endif()

# Optional sysdep: ncurses
if(THEROCK_ENABLE_SYSDEPS_NCURSES)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../common/ncurses" "${CMAKE_CURRENT_BINARY_DIR}/ncurses")
  therock_provide_artifact(sysdeps-ncurses
    TARGET_NEUTRAL
    DESCRIPTOR artifact-ncurses.toml
    COMPONENTS
      dev
      doc
      lib
    SUBPROJECT_DEPS
      therock-ncurses
  )
endif()

# Optional sysdep: libpciaccess (PCI device access)
if(THEROCK_ENABLE_SYSDEPS_LIBPCIACCESS)
  add_subdirectory(libpciaccess)
  therock_provide_artifact(sysdeps-libpciaccess
    TARGET_NEUTRAL
    DESCRIPTOR artifact-libpciaccess.toml
    COMPONENTS
      dev
      lib
    SUBPROJECT_DEPS
      therock-libpciaccess
  )
endif()

# Optional sysdep: hwloc (depends on numactl and libpciaccess)
if(THEROCK_ENABLE_SYSDEPS_HWLOC)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../common/hwloc" "${CMAKE_CURRENT_BINARY_DIR}/hwloc")
  therock_provide_artifact(sysdeps-hwloc
    TARGET_NEUTRAL
    DESCRIPTOR artifact-hwloc.toml
    COMPONENTS
      dev
      doc
      lib
    SUBPROJECT_DEPS
      therock-hwloc
  )
endif()

# Optional sysdep: util-linux (for libmount, etc.)
if(THEROCK_ENABLE_SYSDEPS_UTIL_LINUX)
  add_subdirectory(util-linux)
  therock_provide_artifact(sysdeps-util-linux
    TARGET_NEUTRAL
    DESCRIPTOR artifact-util-linux.toml
    COMPONENTS
      dev
      lib
    SUBPROJECT_DEPS
      therock-util-linux
  )
endif()

# Optional sysdep: userspace-rcu (liburcu; dependency of lttng-ust).
# Enabled implicitly whenever lttng-ust is enabled (see below).
if(THEROCK_ENABLE_SYSDEPS_USERSPACE_RCU OR THEROCK_ENABLE_SYSDEPS_LTTNG_UST)
  add_subdirectory(userspace-rcu)
  therock_provide_artifact(sysdeps-userspace-rcu
    TARGET_NEUTRAL
    DESCRIPTOR artifact-userspace-rcu.toml
    COMPONENTS
      dev
      lib
      doc
    SUBPROJECT_DEPS
      therock-userspace-rcu
  )
endif()

# Optional sysdep: lttng-ust (LTTng userspace tracer; depends on userspace-rcu).
# Provides liblttng-ust for the HIP/HSA curated tracepoint providers.
if(THEROCK_ENABLE_SYSDEPS_LTTNG_UST)
  add_subdirectory(lttng-ust)
  therock_provide_artifact(sysdeps-lttng-ust
    TARGET_NEUTRAL
    DESCRIPTOR artifact-lttng-ust.toml
    COMPONENTS
      dev
      lib
      doc
    SUBPROJECT_DEPS
      therock-lttng-ust
  )
endif()

# Optional sysdeps: popt and libxml2, dependencies of lttng-tools. Enabled implicitly
# whenever lttng-tools is enabled (see below).
if(THEROCK_ENABLE_SYSDEPS_POPT OR THEROCK_ENABLE_SYSDEPS_LTTNG_TOOLS)
  add_subdirectory(popt)
  therock_provide_artifact(sysdeps-popt
    TARGET_NEUTRAL
    DESCRIPTOR artifact-popt.toml
    COMPONENTS
      dev
      lib
      doc
    SUBPROJECT_DEPS
      therock-popt
  )
endif()
if(THEROCK_ENABLE_SYSDEPS_LIBXML2 OR THEROCK_ENABLE_SYSDEPS_LTTNG_TOOLS)
  add_subdirectory(libxml2)
  therock_provide_artifact(sysdeps-libxml2
    TARGET_NEUTRAL
    DESCRIPTOR artifact-libxml2.toml
    COMPONENTS
      dev
      lib
      doc
    SUBPROJECT_DEPS
      therock-libxml2
  )
endif()

# Optional sysdep: lttng-tools (LTTng session and consumer daemons, liblttng-ctl and the
# lttng command; depends on lttng-ust, userspace-rcu, popt and libxml2). Used by the
# out-of-process collector to record the runtimes' trace events.
if(THEROCK_ENABLE_SYSDEPS_LTTNG_TOOLS)
  add_subdirectory(lttng-tools)
  therock_provide_artifact(sysdeps-lttng-tools
    TARGET_NEUTRAL
    DESCRIPTOR artifact-lttng-tools.toml
    COMPONENTS
      dev
      lib
      doc
    SUBPROJECT_DEPS
      therock-lttng-tools
  )
endif()
