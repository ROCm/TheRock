# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

function(therock_sanitizer_configure
    out_sanitizer_stanza
    out_sanitizer_selected
    cxx_compiler
    compiler_toolchain
    subproject_name)
  # Use global sanitizer setting unless if defined for a sub-project.
  set(_sanitizer "${THEROCK_SANITIZER}")
  if(DEFINED "${subproject_name}_SANITIZER")
    set(_sanitizer "${${subproject_name}_SANITIZER}")
  endif()

  # Default disabled output.
  set("${out_sanitizer_stanza}" "" PARENT_SCOPE)
  set("${out_sanitizer_selected}" "" PARENT_SCOPE)

  # Disabled.
  if(NOT _sanitizer)
    return()
  endif()

  # A wrapper that launches an independent CMake, Meson, or Autotools build
  # must propagate the sanitizer compile and link options into that inner
  # build. Forwarding THEROCK_SANITIZER alone communicates policy state but
  # does not instrument the inner artifacts.

  # Enabled.
  if(NOT compiler_toolchain)
    message(WARNING "Sub-project ${subproject_name} built with the system toolchain does not support sanitizer ${_sanitizer}")
    return()
  endif()

  # Our own toolchains get sanitizers enabled consistently.
  # ASAN: Full host+device address sanitizer (xnack+ GPU targets for gfx942, gfx950)
  # HOST_ASAN: Host-only address sanitizer (no device-side instrumentation)
  # TSAN: Thread sanitizer.
  # UBSAN: Full undefined behavior sanitizer.
  # HOST_UBSAN: Host-only undefined behavior sanitizer (no device-side instrumentation)
  set(_stanza)
  if(_sanitizer STREQUAL "ASAN" OR
     _sanitizer STREQUAL "HOST_ASAN" OR
     _sanitizer STREQUAL "TSAN" OR
     _sanitizer STREQUAL "UBSAN" OR
     _sanitizer STREQUAL "HOST_UBSAN")
    string(APPEND _stanza "set(THEROCK_SANITIZER \"${_sanitizer}\")\n")

    # Set the compiler sanitizer string for the command line.
    set(_sanitizer_string "address")
    if(_sanitizer STREQUAL "TSAN")
      set(_sanitizer_string "thread")
    elseif(_sanitizer STREQUAL "UBSAN" OR _sanitizer STREQUAL "HOST_UBSAN")
      set(_sanitizer_string "undefined")
    endif()

    set(_host_scoped FALSE)
    if(_sanitizer STREQUAL "HOST_ASAN" OR _sanitizer STREQUAL "HOST_UBSAN")
      set(_host_scoped TRUE)
    endif()
    set(_is_ubsan FALSE)
    if(_sanitizer STREQUAL "UBSAN" OR _sanitizer STREQUAL "HOST_UBSAN")
      set(_is_ubsan TRUE)
    endif()

    set(_compile_flags)
    if(_host_scoped)
      # Scope to host arch only so HIP device -cc1 never sees -fsanitize=*.
      # Avoids: (1) -Woption-ignored on gfx942 without :xnack+ (MIOpen failure due to -Werror)
      #         (2) handleSanitizeOption dropping all device -I/-D with -fno-gpu-sanitize (Bug in Driver)
      # TODO: If this is indeed a Driver bug, then this can be replaced with -fno-gpu-sanitize when that is fixed.
      # CMAKE_HIP_FLAGS_INIT is set alongside CMAKE_CXX_FLAGS_INIT/CMAKE_C_FLAGS_INIT:
      # projects that call project(... LANGUAGES ... HIP) compile .hip sources
      # via CMake's native HIP language support, which reads CMAKE_HIP_FLAGS
      # (seeded from CMAKE_HIP_FLAGS_INIT), not CMAKE_CXX_FLAGS. Without this,
      # such .hip sources silently get zero sanitizer instrumentation.
      list(APPEND _compile_flags
        "-Xarch_host" "-fsanitize=${_sanitizer_string}"
        "-Xarch_host" "-fno-omit-frame-pointer")
      if(_is_ubsan)
        # Standard ROCm UBSAN hardening: abort on the first report instead of
        # recovering, and ignore vptr checks (mostly triggered by LLVM RTTI use).
        list(APPEND _compile_flags
          "-Xarch_host" "-fno-sanitize-recover=all"
          "-Xarch_host" "-fno-sanitize=vptr")
      endif()
    else()
      # TODO: Support ASAN_STATIC/TSAN_STATIC to use static sanitizer linkage. Shared is almost always the right thing,
      # so make the sanitizer imply shared linkage.
      list(APPEND _compile_flags
        "-fsanitize=${_sanitizer_string}" "-fno-omit-frame-pointer")
      if(_is_ubsan)
        # Standard ROCm UBSAN hardening: abort on the first report instead of
        # recovering, and ignore vptr checks (mostly triggered by LLVM RTTI use).
        list(APPEND _compile_flags "-fno-sanitize-recover=all" "-fno-sanitize=vptr")
      endif()
    endif()
    string(JOIN " " _compile_flags_string ${_compile_flags})
    message(STATUS "Sanitizer ${_sanitizer} flags for ${subproject_name}: ${_compile_flags_string}")
    string(APPEND _stanza "string(APPEND CMAKE_CXX_FLAGS_INIT \" ${_compile_flags_string}\")\n")
    string(APPEND _stanza "string(APPEND CMAKE_C_FLAGS_INIT \" ${_compile_flags_string}\")\n")
    string(APPEND _stanza "string(APPEND CMAKE_HIP_FLAGS_INIT \" ${_compile_flags_string}\")\n")

    # Sharp edge: The -shared-libsan flag is compiler frontend specific:
    #   gcc (and gfortran): defaults to shared sanitizer linkage
    #   clang: defaults to static linkage and requires -shared-libsan to link shared
    # This becomes an issue in projects that build with clang and gfortran, so we have to
    # use a generator expression to target the -shared-libsan flag only to clang.
    # Only enable sanitizers for C/C++ for now. Include fortran once the toolchain
    # is available and can be used for portable builds.
    # https://github.com/ROCm/TheRock/issues/1782
    # LINK_LANGUAGE must include HIP: any target that gains a HIP-language
    # source (e.g. a .hip test file) has its LINKER_LANGUAGE flipped to HIP by
    # CMake, even when most of its sources are C/C++. Omitting HIP here would
    # silently drop the sanitizer link flags for such targets while their C/C++
    # objects are still compiled with -fsanitize=, producing undefined
    # __asan_*/__tsan_* symbols at link time.
    # See https://github.com/ROCm/TheRock/issues/7979
    string(APPEND _stanza "add_link_options($<$<LINK_LANGUAGE:C,CXX,HIP>:-fsanitize=${_sanitizer_string}>\n")
    if(_is_ubsan)
      string(APPEND _stanza "  $<$<LINK_LANGUAGE:C,CXX,HIP>:-fno-sanitize-recover=all>\n")
      string(APPEND _stanza "  $<$<LINK_LANGUAGE:C,CXX,HIP>:-fno-sanitize=vptr>\n")
    endif()
    string(APPEND _stanza "  $<$<AND:$<LINK_LANGUAGE:C,CXX,HIP>,$<OR:$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:AppleClang>>>:-shared-libsan>)\n")
    # Fix FindThreads detection under ASAN. The threads probe is a try_compile
    # that inherits CMAKE_C/CXX_FLAGS_INIT (-fsanitize) but NOT the directory
    # add_link_options() above, so it never sees -shared-libsan and links clang's
    # default STATIC sanitizer runtime, which auto-links -lpthread. The probe then
    # passes trivially, CMAKE_HAVE_LIBC_PTHREAD=1, and Threads::Threads is empty.
    # Feed the same shared-runtime flag to the probe via CMAKE_REQUIRED_LINK_OPTIONS
    # so it matches real link behavior and detects the real pthread dependency.
    # try_compile does NOT evaluate generator expressions, so guard on compiler path
    # at configure time (keeps -shared-libsan off gcc/gfortran, cf. issue #1782).
    # https://github.com/ROCm/rocm-libraries/issues/8889
    string(APPEND _stanza "if(CMAKE_CXX_COMPILER MATCHES \"clang\")\n")
    string(APPEND _stanza "  list(APPEND CMAKE_REQUIRED_LINK_OPTIONS -shared-libsan)\n")
    string(APPEND _stanza "endif()\n")

    # Note: autotools-based subprojects (e.g. rocgdb) ignore add_link_options() because
    # they pass CMAKE_*_LINKER_FLAGS directly to their configure script. Those subprojects
    # are expected to handle sanitizer linker flags in their own pre_hook.

    # Device-side instrumentation: applied for full ASAN and TSAN, not HOST_ASAN.
    # Filter GPU_TARGETS to enable xnack+ mode only for gfx targets that support it.
    if(_sanitizer STREQUAL "ASAN" OR _sanitizer STREQUAL "TSAN")
      string(APPEND _stanza "list(TRANSFORM GPU_TARGETS REPLACE \"^(gfx90a|gfx942|gfx950)$\" \"\\\\1:xnack+\")\n")
      string(APPEND _stanza "set(AMDGPU_TARGETS \"\${GPU_TARGETS}\")\n")
      string(APPEND _stanza "set(CMAKE_HIP_ARCHITECTURES \"\${GPU_TARGETS}\")\n")
      string(APPEND _stanza "message(STATUS \"Override ${_sanitizer} GPU_TARGETS = \${GPU_TARGETS}\")\n")
    else()
      # HOST_ASAN, UBSAN and HOST_UBSAN do not munge GPU_TARGETS.
      string(APPEND _stanza "message(STATUS \"${_sanitizer} enabled - GPU_TARGETS unchanged\")\n")
    endif()

    # Action at a distance: Signal that the sub-project should extend its build and install
    # RPATHs to include the clang resource dir.
    string(APPEND _stanza "set(THEROCK_INCLUDE_CLANG_RESOURCE_DIR_RPATH ON)")
  else()
    message(FATAL_ERROR "Cannot configure sanitizer '${_sanitizer}' for ${subproject_name}: unknown sanitizer")
  endif()

  set("${out_sanitizer_stanza}" "${_stanza}" PARENT_SCOPE)
  set("${out_sanitizer_selected}" "${_sanitizer}" PARENT_SCOPE)
endfunction()
