# Building ROCm with Sanitizers

## Basic Usage

Sanitizers can be enabled via the `THEROCK_SANITIZER` variable. We will be extending this to support all sanitizers. Presently supported sanitizers are:

- `ASAN` : Enables full ASAN with both host-side (`-fsanitize=address`) and device-side instrumentation (xnack+ GPU targets for gfx942, gfx950). Requires xnack-capable hardware at runtime.
- `HOST_ASAN` : Enables host-side ASAN only (`-fsanitize=address` compiler flags) without device-side instrumentation. Use this when:
  - You don't have xnack-capable hardware (gfx942, gfx950)
  - You want faster builds (no xnack+ kernel variants)
  - You only need to catch host-side memory errors
- `UBSAN` : Enables UndefinedBehaviorSanitizer for host and device code (`-fsanitize=undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -fno-sanitize=vptr`). GPU targets are left unchanged (no xnack+ munging) and no xnack-capable hardware is required.
- `HOST_UBSAN` : Enables host-side UBSAN only, using host-scoped flags (`-Xarch_host -fsanitize=undefined -Xarch_host -fno-omit-frame-pointer -Xarch_host -fno-sanitize-recover=all -Xarch_host -fno-sanitize=vptr`) without device-side instrumentation. GPU targets are left unchanged.
- `OFF` : Explicitly disable sanitizers.

The sanitizer selection can be controlled per project by using a variable of the form `{subproject}_SANITIZER={VALUE}`. This is most commonly used to disable santiziers for specific projects once enabled globally.

Because ROCm includes a compiler and uses multiple toolchains to build, there are only certain configurations of the project that support ASAN: generally, we allow ASAN to be enabled for any component that is built with the ROCm version of LLVM. This ensures that we only link to a single ASAN support library (each process can have only one) and can setup RPATH entries and other settings so that anything so compiled will function without further flags, preloads, path settings, etc. We are in the process of switching more of the project to bootstrap off of the built-in compiler, which will make more of the project capable of being instrumented out of the box with a sanitizer.

### CMake Preset

In order to simplify use, the following presets are available for setting up specific sanitizer strategies:

- `--preset linux-release-asan`: Full ASAN build with both host and device instrumentation. Enables ASAN globally and selectively disables it for the compiler and certain system libraries that are not yet ready for generic sanitizer builds. Requires xnack-capable hardware (gfx942, gfx950) at runtime.
- `--preset linux-release-host-asan`: Host-only ASAN build without device-side instrumentation. Same as above but GPU_TARGETS are not modified to include xnack+ variants. Can run on any GPU hardware.
- `--preset linux-release-ubsan`: Full UBSAN build with host and device instrumentation, using the same per-subproject overrides as the ASAN presets. GPU_TARGETS are not modified to include xnack+ variants. `hip-tests` is overridden to `HOST_UBSAN` (`hip-tests_SANITIZER=HOST_UBSAN`) because its standalone `--cuda-device-only` `.code` compile commands do not link the device UBSAN runtime.
- `--preset linux-release-ubsan-debug`: Same as `linux-release-ubsan`, but `RelWithDebInfo` with `-O2 -g1 -gdwarf-4` for symbolized stack traces.
- `--preset linux-release-host-ubsan`: Host-only UBSAN build without device-side instrumentation (`-Xarch_host`). GPU_TARGETS are unchanged.
- `--preset linux-release-host-ubsan-debug`: Same as `linux-release-host-ubsan`, but `RelWithDebInfo` with `-O2 -g1 -gdwarf-4`.
- TODO: compiler-asan preset: We will enable a build mode such that the compiler and base libraries can also be instrumented. We will use this for qualifying compiler builds but not generally for *using* the compiler.

The UBSAN presets are driven by the [`Multi-Arch CI UBSAN`](../../.github/workflows/multi_arch_ci_ubsan.yml) workflow (`multi_arch_ci_ubsan.yml`) and `.github/workflows/multi_arch_ci.yml` through the `ubsan` build variant family.

## Sanitizer Aware Project Development

### GFX Target Munging (ASAN and TSAN only)

When using full `ASAN` mode (not `HOST_ASAN`), certain GFX targets have special hardware support for device-side ASAN. This is enabled transparently where available by changing the `GPU_TARGETS` variable propagated to sub-projects:

- `gfx942` -> `gfx942:xnack+`
- `gfx950` -> `gfx950:xnack+`

`UBSAN` and `HOST_UBSAN` leave `GPU_TARGETS` unchanged; no xnack+ target munging is performed. Sub-projects receive a status message stating that the sanitizer is enabled with `GPU_TARGETS` unchanged.

Some sub-projects have strict gfx target checks that do not allow these extends target specifiers. In general, sub-projects should take targets as given vs trying to guess whether some should be ASAN enabled.

### CMake Variables

When a project is configured for sanitizers, it will have certain variables injected into it. While it is often possible to not require projects to have any special knowledge of what sanitizer they were compiled for, some do need to know. For these cases, it can be necessary to use these special variables so injected.

- `THEROCK_SANITIZER={ASAN|HOST_ASAN|UBSAN|HOST_UBSAN|TSAN}` : Set if a sanitizer is active for the project and indicates which one. `ASAN` and `UBSAN` enable both host and device instrumentation; `HOST_ASAN` and `HOST_UBSAN` enable host-only instrumentation.
- `THEROCK_SANITIZER_LAUNCHER` : If invoking certain tools at build time that dynamically link to a shared library compiled with a sanitizer, you need to prefix it with this value as `${THEROCK_SANITIZER_LAUNCHER}` (not surrounded in quotes so it can expand to multiple terms). This is most commonly needed for invoking system-python and importing native extensions that were built in the project with ASAN. This is set for `ASAN`, `HOST_ASAN`, `UBSAN`, `HOST_UBSAN` and `TSAN` modes; the UBSAN runtime is resolved as `libclang_rt.ubsan_standalone.so` (or the legacy `libclang_rt.ubsan_standalone-<arch>.so`).

You are recommended to code defensively with patterns like:

```cmake
if(NOT DEFINED THEROCK_SANITIZER)
  set(THEROCK_SANITIZER)
endif()
if(NOT DEFINED THEROCK_SANITIZER_LAUNCHER)
  set(THEROCK_SANITIZER_LAUNCHER)
endif()
```

Note that you may need to add additional environment variable special casing to support all launch modes. For example, when using system python, it is common to disable the leak sanitizer because non-debug Python (by design) does not deallocate on exit.

Example:

```cmake
if(NOT DEFINED THEROCK_SANITIZER_LAUNCHER)
  set(THEROCK_SANITIZER_LAUNCHER)
endif()
set(PYTHON_LAUNCHER ${THEROCK_SANITIZER_LAUNCHER} "${Python3_EXECUTABLE}")
# Disable leak detector for any ASAN mode (both ASAN and HOST_ASAN)
if(THEROCK_SANITIZER STREQUAL "ASAN" OR THEROCK_SANITIZER STREQUAL "HOST_ASAN")
  list(PREPEND PYTHON_LAUNCHER "${CMAKE_COMMAND}" -E ASAN_OPTIONS=detect_leaks=0 --)
endif()

# Then use ${PYTHON_LAUNCHER} (without quotes) in command lists.
```

We may add more built-in helpers if we see a lot of common usages like this. However, if history is a guide, projects that need to special case, often need to do so in bespoke ways that are hard to make common.

### Compile Time Checks

If needing to activate specific codepaths in ROCm libraries specifically for ASAN, CMake plumbing can be done to set ad-hoc defines, but it is highly recommended to instead use built-in compile definitions for this. For example:

```c
#if defined(__has_feature)
# if __has_feature(address_sanitizer)
    // Code that builds only when AddressSanitizer is enabled
#  define ASAN_ENABLED
# endif
#endif

// Later in your code:
#ifdef ASAN_ENABLED
    // Perform AddressSanitizer-specific actions
#endif
```

Note that this only works for clang so must not be done in public/API headers that may be used by any consumer.

## Implementation Details

Handling sanitizer builds can be very complicated because of the need to fit all details together. We do it in several places:

- During toolchain selection, routines are called in `therock_sanitizers.cmake` to compute and set variables/options for the sub-project.
- In `therock_subproject_dep_provider.cmake` (TODO: rename to `therock_subproject_init.cmake` to signify what it has become), we do initialization within the project. This includes:
  - Handling the special `THEROCK_INCLUDE_CLANG_RESOURCE_DIR_RPATH` injected variable which tells us to query `clang` for its resource directory and setup both BUILD and INSTALL RPATH extensions so that we can always find the sanitizer runtime.
  - This augments the lists that are used in `therock_global_post_subproject.cmake` to walk through all targets and setup RPATHs.
    - `THEROCK_PRIVATE_INSTALL_RPATH_DIRS`
    - `THEROCK_PRIVATE_INSTALL_RPATH_DIRS`
  - Setup `THEROCK_SANITIZER_LAUNCHER`

## Using ASan-Instrumented Libraries

Once you have ASan-instrumented ROCm libraries installed (via
[native packages or tarball](../../RELEASES.md#installing-asan-instrumented-libraries)),
set `ROCM_ASAN_PATH` to the root of your ASan install tree, then configure the
remaining environment variables in the shell from which you launch your
application. Your production ROCm installation is left untouched; unset the
variables to return to normal operation.

```bash
# DEB / RPM install:
export ROCM_ASAN_PATH=/opt/rocm/core
# Tarball install:
export ROCM_ASAN_PATH=<EXTRACT_PATH>
```

### Step 1: Enable XNACK

Required for device-side GPU instrumentation:

```bash
export HSA_XNACK=1
```

Without this, only host-side (CPU) errors will be detected.

### Step 2: Locate the ASan runtime directory

The host ASan runtime is used here only to resolve the directory where all ASan
runtime libraries are installed:

```bash
ASAN_LIB_PATH=$(amdclang --print-file-name=libclang_rt.asan-x86_64.so)
# ${ASAN_LIB_PATH%/*} strips the filename, giving the containing directory
```

### Step 3: Set library paths

Choose **one** of the following options:

**Option 1 — `LD_LIBRARY_PATH` (recommended)**

Prepend the instrumented library directories so the loader finds them ahead of
the default ROCm libraries:

```bash
export LD_LIBRARY_PATH="${ASAN_LIB_PATH%/*}:${ROCM_ASAN_PATH}/lib:${ROCM_ASAN_PATH}/lib/llvm/lib:${ROCM_ASAN_PATH}/lib/rocm_sysdeps/lib/:$LD_LIBRARY_PATH"
```

- `${ASAN_LIB_PATH%/*}` — ASan runtime directory, so the runtime is resolved
  without a separate `LD_PRELOAD`
- `${ROCM_ASAN_PATH}/lib` — instrumented ROCm libraries (e.g. `libamdhip64.so`,
  `libhsa-runtime64.so`)
- `${ROCM_ASAN_PATH}/lib/llvm/lib` — LLVM support libraries
- `${ROCM_ASAN_PATH}/lib/rocm_sysdeps/lib/` — ROCm system dependency libraries

**Option 2 — `LD_PRELOAD` + `LD_LIBRARY_PATH`**

Use this when the application resolves ROCm libraries through a hardcoded
`RPATH`/`RUNPATH` that `LD_LIBRARY_PATH` cannot override. `LD_PRELOAD` forces
the ASan runtime and the specified instrumented libraries to be loaded before
anything else, bypassing RPATH lookups:

```bash
ASAN_LIB_NAME=$(amdclang --print-file-name=libclang_rt.asan-gfx90a.so)
export LD_PRELOAD="${ASAN_LIB_PATH%/*}/$ASAN_LIB_NAME:${ROCM_ASAN_PATH}/lib/libamdhip64.so:${ROCM_ASAN_PATH}/lib/libhsa-runtime64.so"
```

> [!NOTE]
> `ASAN_LIB_NAME` holds only the filename of the GPU-specific ASan runtime
> (e.g. `libclang_rt.asan-gfx90a.so`). Replace `gfx90a` with your target GPU
> architecture. The GPU-specific `--print-file-name` returns only a filename,
> not a full path — that is why `ASAN_LIB_PATH` (derived from the host variant
> in Step 2) is used to supply the directory. Add or remove libraries from
> `LD_PRELOAD` depending on which ROCm components you need to instrument.

## Using UBSan-Instrumented Libraries

UBSAN builds use the same build and test plumbing as ASAN, with a few important
differences:

- **No xnack munging or `HSA_XNACK` requirement.** Both `UBSAN` and
  `HOST_UBSAN` leave `GPU_TARGETS` unchanged. Full `UBSAN` still passes
  `-fsanitize=undefined` to HIP/C/C++ compilation, while `HOST_UBSAN` scopes
  the flags with `-Xarch_host`.
- **Hardened reporting.** UBSAN compiles and links with
  `-fno-sanitize-recover=all` and `-fno-sanitize=vptr`, so the first report
  aborts the process instead of recovering. The link line uses
  `-fsanitize=undefined` and clang's `-shared-libsan`.
- **Runtime library.** The shared runtime is
  `<clang-resource-dir>/lib/<triple>/libclang_rt.ubsan_standalone.so` or the
  legacy `<clang-resource-dir>/lib/linux/libclang_rt.ubsan_standalone-<arch>.so`.
  Instrumented libraries carry an RPATH to it, and unlike ASAN, uninstrumented
  binaries that merely load UBSAN-instrumented libraries do not abort on a
  runtime link-order check, so preloading is optional. The
  `THEROCK_SANITIZER_LAUNCHER` for UBSAN prefixes build-time tools with
  `LD_PRELOAD` using this runtime.
- **Test environment.** No LeakSanitizer suppressions are needed for UBSAN.
  Resolve `llvm-symbolizer` and the runtime for test jobs (the
  `build_tools/github_actions/configure_ubsan_env.py` helper exports
  `UBSAN_RUNTIME_PATH`, `UBSAN_SYMBOLIZER_PATH` and an appropriate
  `LD_LIBRARY_PATH`). Typical UBSAN test settings are
  `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`.
- **CI workflow.** UBSAN CI is defined in
  `.github/workflows/multi_arch_ci_ubsan.yml` (`multi_arch_ci_ubsan.yml`),
  which forwards to `multi_arch_ci.yml` with the `ubsan`/`host-ubsan` and
  `-debug` build variants. It runs for manual dispatches and for pull requests
  labeled `ci:ubsan`.

## Troubleshooting

TODO: Add troubleshooting tips here.
