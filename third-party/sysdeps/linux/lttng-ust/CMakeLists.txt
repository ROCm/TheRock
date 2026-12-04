# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    # When included in TheRock, we download sources and set up the sub-project.
    set(_source_dir "${CMAKE_CURRENT_BINARY_DIR}/source")
    set(_download_stamp "${_source_dir}/download.stamp")

    therock_subproject_fetch(therock-lttng-ust-sources
      SOURCE_DIR "${_source_dir}"
      # Originally from: https://lttng.org/files/lttng-ust/lttng-ust-2.13.7.tar.bz2
      URL "https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/lttng-ust-2.13.7.tar.bz2"
      URL_HASH "SHA256=5fb4f17c307c8c1b79c68561e89be9562d07e7425bf40e728c4d66755342a5eb"
      TOUCH "${_download_stamp}"
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )

    therock_cmake_subproject_declare(therock-lttng-ust
      USE_DIST_AMDGPU_TARGETS
      EXTERNAL_SOURCE_DIR .
      FPRINT_SOURCE_DIR "${_source_dir}"
      FPRINT_FILE_GLOBS "${CMAKE_CURRENT_LIST_DIR}/*"
      BINARY_DIR build
      NO_MERGE_COMPILE_COMMANDS
      BACKGROUND_BUILD
      OUTPUT_ON_FAILURE
      CMAKE_ARGS
        "-DSOURCE_DIR=${_source_dir}"
        "-DPATCHELF=${PATCHELF}"
        "-DPython3_EXECUTABLE=${Python3_EXECUTABLE}"
      # lttng-ust's configure resolves userspace-rcu via pkg-config (headers /
      # static inlines only -- there is no DT_NEEDED on liburcu), so urcu must
      # build first and its pkgconfig dir must be visible.
      RUNTIME_DEPS
        therock-userspace-rcu
      INSTALL_DESTINATION
        lib/rocm_sysdeps
      INTERFACE_LINK_DIRS
        lib/rocm_sysdeps/lib
      INTERFACE_INSTALL_RPATH_DIRS
        lib/rocm_sysdeps/lib
      INTERFACE_PKG_CONFIG_DIRS
        lib/rocm_sysdeps/lib/pkgconfig
      INTERFACE_INCLUDE_DIRS
        lib/rocm_sysdeps/include
      EXTRA_DEPENDS
        "${_download_stamp}"
    )
    therock_cmake_subproject_activate(therock-lttng-ust)

    # Validate every default-built library so a rename/SONAME regression in
    # patch_source.sh / patch_install.py is caught by CI, not just at runtime.
    therock_test_validate_shared_lib(
      PATH build/dist/lib/rocm_sysdeps/lib
      LIB_NAMES liblttng-ust.so liblttng-ust-common.so liblttng-ust-tracepoint.so
                liblttng-ust-dl.so liblttng-ust-fd.so
                liblttng-ust-fork.so liblttng-ust-libc-wrapper.so
                liblttng-ust-pthread-wrapper.so liblttng-ust-cyg-profile.so
                liblttng-ust-cyg-profile-fast.so
    )

    # liblttng-ust-ctl cannot be dlopened on its own: it leaves
    # lttng_ust_sigbus_state for its user (lttng-consumerd) to define with
    # DEFINE_LTTNG_UST_SIGBUS_STATE(). Check its renamed SONAME instead.
    add_test(
      NAME lttng-ust_ctl_soname_test
      COMMAND "${PATCHELF}" --print-soname
        "${CMAKE_CURRENT_BINARY_DIR}/build/dist/lib/rocm_sysdeps/lib/liblttng-ust-ctl.so"
    )
    set_tests_properties(lttng-ust_ctl_soname_test PROPERTIES
      PASS_REGULAR_EXPRESSION "^librocm_sysdeps_lttng_ust_ctl\\.so\\.[0-9]+"
    )

    # The LD_PRELOAD helpers define their libc replacements unversioned, so an
    # application's fork@GLIBC_2.2.5 binds to them; the library applications
    # link against keeps its AMDROCM_SYSDEPS_1.0 version.
    set(_lttng_ust_lib "${CMAKE_CURRENT_BINARY_DIR}/build/dist/lib/rocm_sysdeps/lib")
    set(_lttng_ust_check "${CMAKE_CURRENT_SOURCE_DIR}/check_symbol_versions.py")
    foreach(_case IN ITEMS
        "fork|fork;clone;daemon"
        "fd|close;fclose"
        "libc-wrapper|malloc;free"
        "pthread-wrapper|pthread_mutex_lock"
        "dl|dlopen;dlclose"
        "cyg-profile|__cyg_profile_func_enter"
        "cyg-profile-fast|__cyg_profile_func_enter")
      string(REPLACE "|" ";" _parts "${_case}")
      list(POP_FRONT _parts _name)
      add_test(
        NAME lttng-ust_preload_${_name}_unversioned_test
        COMMAND "${Python3_EXECUTABLE}" "${_lttng_ust_check}" --unversioned
          "${_lttng_ust_lib}/liblttng-ust-${_name}.so" ${_parts}
      )
    endforeach()
    add_test(
      NAME lttng-ust_versioned_test
      COMMAND "${Python3_EXECUTABLE}" "${_lttng_ust_check}" --versioned
        "${_lttng_ust_lib}/liblttng-ust.so" lttng_ust_after_fork_child
    )
    add_test(
      NAME lttng-ust_header_test
      COMMAND ls "${CMAKE_CURRENT_BINARY_DIR}/build/dist/lib/rocm_sysdeps/include/lttng/tracepoint.h"
    )

    return()
endif()

# Otherwise, this is the sub-project build.
cmake_minimum_required(VERSION 3.25)
project(LTTNG_UST_BUILD VERSION "2.13.7")
include(GNUInstallDirs)

include(ProcessorCount)
ProcessorCount(PAR_JOBS)

find_program(ACLOCAL aclocal)
if(NOT ACLOCAL)
  message(FATAL_ERROR "lttng-ust cannot be reliably built without autotools (on Ubuntu: apt install automake autoconf libtool)")
endif()

if(NOT PATCHELF)
  message(FATAL_ERROR "Missing PATCHELF from super-project")
endif()

# The userspace-rcu sysdep install (its pkgconfig + include dirs) is exposed via
# CMAKE_PREFIX_PATH. Extract it so we can point lttng-ust's autotools configure
# at the bundled urcu rather than a system copy.
function(fetch_library_prefix input_path_list pattern output_var)
  set(_input_list "${${input_path_list}}")
  list(FILTER _input_list INCLUDE REGEX "${pattern}")
  if(_input_list)
    list(GET _input_list 0 _result_path)
    set(${output_var} "${_result_path}" PARENT_SCOPE)
    message(STATUS "Extracted path for pattern '${pattern}': ${_result_path}")
  else()
    message(SEND_ERROR "Did not find a path containing '${pattern}' in CMAKE_PREFIX_PATH.")
  endif()
endfunction()

fetch_library_prefix(CMAKE_PREFIX_PATH "/userspace-rcu/build/stage" URCU_PREFIX)

set(_lttng_ust_ldflags "${CMAKE_SHARED_LINKER_FLAGS} -L${URCU_PREFIX}/lib")

# The LD_PRELOAD helpers (lttng-ust(3)) replace libc functions: fork and clone,
# close, malloc, pthread_mutex_lock, dlopen, __cyg_profile_func_enter. An
# application's reference to a libc function carries libc's symbol version
# (fork@GLIBC_2.2.5), which an AMDROCM_SYSDEPS_1.0 definition does not satisfy,
# so with version.lds the helper is loaded but never called. Relink them
# without it; nothing links against them.
set(_lttng_ust_preload_dirs
  lttng-ust-cyg-profile
  lttng-ust-dl
  lttng-ust-fd
  lttng-ust-fork
  lttng-ust-libc-wrapper
  lttng-ust-pthread-wrapper
)
set(_lttng_ust_relink_preload)
foreach(_dir IN LISTS _lttng_ust_preload_dirs)
  list(APPEND _lttng_ust_relink_preload
    COMMAND make -C "src/lib/${_dir}" clean
    COMMAND make -C "src/lib/${_dir}" V=1 "LDFLAGS=${_lttng_ust_ldflags}"
  )
endforeach()

add_custom_target(
  build ALL
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  COMMAND
    "${CMAKE_COMMAND}" -E rm -rf -- "${CMAKE_INSTALL_PREFIX}" "${CMAKE_CURRENT_BINARY_DIR}/s"
  COMMAND
    "${CMAKE_COMMAND}" -E copy_directory "${SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/s"
  COMMAND
    bash "${CMAKE_CURRENT_SOURCE_DIR}/patch_source.sh" "${CMAKE_CURRENT_BINARY_DIR}/s"
  COMMAND
    autoreconf -f -i "${CMAKE_CURRENT_BINARY_DIR}/s"
  COMMAND
    # URCU_PREFIX already resolves to the userspace-rcu install prefix
    # (.../userspace-rcu/build/stage/lib/rocm_sysdeps) -- the dependency
    # provider backs up two levels from the advertised lib/pkgconfig dir -- so
    # do NOT append lib/rocm_sysdeps again. Mirrors hwloc's use of NUMA_PREFIX.
    "${CMAKE_COMMAND}" -E env
      "PKG_CONFIG_PATH=${URCU_PREFIX}/lib/pkgconfig:$ENV{PKG_CONFIG_PATH}"
      "CPPFLAGS=-I${URCU_PREFIX}/include"
      "LDFLAGS=${_lttng_ust_ldflags} -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/../version.lds"
      --
    "${CMAKE_CURRENT_BINARY_DIR}/s/configure"
      --prefix "${CMAKE_INSTALL_PREFIX}"
      --libdir "${CMAKE_INSTALL_PREFIX}/lib"
      --disable-static
      --disable-man-pages
      --disable-numa
      --disable-examples
  COMMAND
    make -j "${PAR_JOBS}" V=1
  ${_lttng_ust_relink_preload}
  COMMAND
    make install
  COMMAND
    "${CMAKE_COMMAND}" -E env
      "PATCHELF=${PATCHELF}"
      "THEROCK_SOURCE_DIR=${THEROCK_SOURCE_DIR}"
      "Python3_EXECUTABLE=${Python3_EXECUTABLE}" --
    "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/patch_install.py" ${CMAKE_INSTALL_PREFIX}
  COMMAND
    # The license texts, shipped with the binaries (the doc component); after
    # patch_install.py, which drops the rest of the installed documentation.
    "${CMAKE_COMMAND}" -E make_directory "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_DATAROOTDIR}/doc/lttng-ust"
  COMMAND
    "${CMAKE_COMMAND}" -E copy
      "${SOURCE_DIR}/LICENSE"
      "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_DATAROOTDIR}/doc/lttng-ust"
  COMMAND
    "${CMAKE_COMMAND}" -E copy_directory "${SOURCE_DIR}/LICENSES"
      "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_DATAROOTDIR}/doc/lttng-ust/LICENSES"
)
