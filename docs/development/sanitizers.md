# Building ROCm with Sanitizers

## Basic Usage

Sanitizers can be enabled via the `THEROCK_SANITIZER` variable. We will be extending this to support all sanitizers. Presently supported sanitizers are:

- `ASAN` : Enables full ASAN with both host-side (`-fsanitize=address`) and device-side instrumentation (xnack+ GPU targets for gfx942, gfx950). Requires xnack-capable hardware at runtime.
- `HOST_ASAN` : Enables host-side ASAN only (`-fsanitize=address` compiler flags) without device-side instrumentation. Use this when:
  - You don't have xnack-capable hardware (gfx942, gfx950)
  - You want faster builds (no xnack+ kernel variants)
  - You only need to catch host-side memory errors
- `UBSAN` : Enables UndefinedBehaviorSanitizer for host and device code (`-fsanitize=undefined`). It needs no xnack, so it runs on any supported GPU and leaves `GPU_TARGETS` unchanged. See [Undefined Behavior Sanitizer (UBSAN)](#undefined-behavior-sanitizer-ubsan).
- `HOST_UBSAN` : Enables UBSAN for host code only. Use this when you only need host-side findings, or when a project's device code does not build with `UBSAN`.
- `OFF` : Explicitly disable sanitizers.

The sanitizer selection can be controlled per project by using a variable of the form `{subproject}_SANITIZER={VALUE}`. This is most commonly used to disable santiziers for specific projects once enabled globally.

Because ROCm includes a compiler and uses multiple toolchains to build, there are only certain configurations of the project that support ASAN: generally, we allow ASAN to be enabled for any component that is built with the ROCm version of LLVM. This ensures that we only link to a single ASAN support library (each process can have only one) and can setup RPATH entries and other settings so that anything so compiled will function without further flags, preloads, path settings, etc. We are in the process of switching more of the project to bootstrap off of the built-in compiler, which will make more of the project capable of being instrumented out of the box with a sanitizer.

### CMake Preset

In order to simplify use, the following presets are available for setting up specific sanitizer strategies:

- `--preset linux-release-asan`: Full ASAN build with both host and device instrumentation. Enables ASAN globally and selectively disables it for the compiler and certain system libraries that are not yet ready for generic sanitizer builds. Requires xnack-capable hardware (gfx942, gfx950) at runtime.
- `--preset linux-release-host-asan`: Host-only ASAN build without device-side instrumentation. Same as above but GPU_TARGETS are not modified to include xnack+ variants. Can run on any GPU hardware.
- `--preset linux-release-ubsan`: UBSAN build with both host and device instrumentation.
- `--preset linux-debug-ubsan`: Same as above, with debug info.
- `--preset linux-release-host-ubsan`: Host-only UBSAN build without device-side instrumentation.
- `--preset linux-debug-host-ubsan`: Same as above, with debug info.
- TODO: compiler-asan preset: We will enable a build mode such that the compiler and base libraries can also be instrumented. We will use this for qualifying compiler builds but not generally for *using* the compiler.

## Sanitizer Aware Project Development

### GFX Target Munging (ASAN only)

When using full `ASAN` mode (not `HOST_ASAN`), certain GFX targets have special hardware support for device-side ASAN. This is enabled transparently where available by changing the `GPU_TARGETS` variable propagated to sub-projects:

- `gfx942` -> `gfx942:xnack+`
- `gfx950` -> `gfx950:xnack+`

Some sub-projects have strict gfx target checks that do not allow these extends target specifiers. In general, sub-projects should take targets as given vs trying to guess whether some should be ASAN enabled.

### CMake Variables

When a project is configured for sanitizers, it will have certain variables injected into it. While it is often possible to not require projects to have any special knowledge of what sanitizer they were compiled for, some do need to know. For these cases, it can be necessary to use these special variables so injected.

- `THEROCK_SANITIZER={ASAN|HOST_ASAN|UBSAN|HOST_UBSAN}` : Set if a sanitizer is active for the project and indicates which one. `ASAN` and `UBSAN` instrument both host and device code; the `HOST_` modes instrument only host code.
- `THEROCK_SANITIZER_LAUNCHER` : If invoking certain tools at build time that dynamically link to a shared library compiled with a sanitizer, you need to prefix it with this value as `${THEROCK_SANITIZER_LAUNCHER}` (not surrounded in quotes so it can expand to multiple terms). This is most commonly needed for invoking system-python and importing native extensions that were built in the project with a sanitizer. This is set for both the full and the `HOST_` modes.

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

## Undefined Behavior Sanitizer (UBSAN)

UBSAN reports undefined behavior such as signed integer overflow, misaligned
access and out-of-range shifts. See the
[Clang documentation](https://clang.llvm.org/docs/UndefinedBehaviorSanitizer.html)
for the full list of checks.

### Building with UBSAN

```bash
cmake -B build -GNinja --preset linux-debug-ubsan -DTHEROCK_AMDGPU_FAMILIES=gfx90a
ninja -C build
```

Some projects do not build with full `UBSAN` yet. See
[#10869](https://github.com/ROCm/TheRock/issues/10869) for the current state. To
get past one, set `-D<project>_SANITIZER=HOST_UBSAN` for a device-code failure,
or `OFF` otherwise.

| Preset                     | Instrumented code | Build type       |
| -------------------------- | ----------------- | ---------------- |
| `linux-release-ubsan`      | Host and device   | `Release`        |
| `linux-debug-ubsan`        | Host and device   | `RelWithDebInfo` |
| `linux-release-host-ubsan` | Host              | `Release`        |
| `linux-debug-host-ubsan`   | Host              | `RelWithDebInfo` |

Every report names the source line of the finding. The `debug` presets also
give file and line for the other frames of the stack trace. They stay optimized
(`-O2 -g1`).

Instrumented projects are compiled with
`-fsanitize=undefined -fno-omit-frame-pointer -fno-sanitize=vptr`. In
`HOST_UBSAN` mode each flag is limited to host code with `-Xarch_host`. The
`vptr` check is off because it needs RTTI, which some projects build without.
CMake prints the flags for each project at configure time, on a line that starts
with `Sanitizer UBSAN for <project>`.

### Running with UBSAN

The checks are recoverable: by default an instrumented program prints each
finding, continues, and exits as it would without UBSAN. **A test therefore
passes despite findings unless you set `halt_on_error=1`.**

```bash
ROCM="$PWD/build/dist/rocm"
CLANG="$ROCM/lib/llvm/bin/clang++"
export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1:suppressions=$PWD/test_tools/ubsan_suppressions.txt"
export UBSAN_SYMBOLIZER_PATH="$ROCM/lib/llvm/bin/llvm-symbolizer"
export LD_LIBRARY_PATH="$ROCM/lib:$ROCM/lib/rocm_sysdeps/lib:$("$CLANG" --print-runtime-dir)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

- `halt_on_error=1` ends the process with a non-zero exit code at the first
  finding, in host or device code. Leave it out to list all findings in one run.
- `print_stacktrace=1` adds a stack trace to each report.
- `LD_LIBRARY_PATH` lets a program that is not instrumented, such as Python, find
  the UBSAN runtime (`libclang_rt.ubsan_standalone.so`) when it loads an
  instrumented library. No `LD_PRELOAD` is needed.
- Unlike ASAN, UBSAN needs no `HSA_XNACK` and has no leak checker to turn off.

CI test jobs get the same settings from
[`configure_ubsan_env.py`](../../build_tools/github_actions/configure_ubsan_env.py).
For the CI workflow, see
[UBSAN CI](ci_behavior_manipulation.md#ubsan-ci).

### Suppressions

Fix a finding where possible. When a fix has to wait, for example because the
code is third-party, add an entry to
[`test_tools/ubsan_suppressions.txt`](../../test_tools/ubsan_suppressions.txt):

```
# https://github.com/ROCm/TheRock/issues/<number>
signed-integer-overflow:some_file.cpp
```

- Put a comment with the issue link above each entry, and remove the entry when
  the issue is fixed.
- Name one specific check. `undefined` would hide every kind of finding at that
  location.
- Make the pattern as narrow as you can. It matches a function, source file or
  library name.

> [!IMPORTANT]
> Suppressions only work for host code. The runtime ignores them for findings in
> device code. For those, mark the function with
> `__attribute__((no_sanitize("<check>")))`, or set
> `-D<project>_SANITIZER=HOST_UBSAN` to leave the project's device code
> uninstrumented.

Suppressions are also ignored for checks built with `-fno-sanitize-recover`, so
do not add that flag to a project.

### What is not instrumented

TheRock only instruments projects that it builds with its own LLVM. Projects
built with the system compiler, usually GCC, are **not instrumented** even when
`THEROCK_SANITIZER` is set. CMake warns about each one with
`built with the system toolchain does not support sanitizer`, unless its
sanitizer is set to `OFF`. A clean UBSAN run says nothing about these projects:

| Group            | Projects                                                                                                                                                       |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Compiler         | `amd-llvm`, `amd-comgr`, `hipcc`, `hipify`                                                                                                                     |
| Base and runtime | `rocm-core`, `rocm_smi_lib`, `rocprofiler-register`, `rocm-kpack`, `ocl-icd`                                                                                   |
| Profiler         | `rocprof-trace-decoder`                                                                                                                                        |
| Emulation        | `rocjitsu`, `rocjitsu-hotswap`, `mirage`                                                                                                                       |
| Third-party      | Everything under `third-party/`, including the bundled system libraries in `third-party/sysdeps/`, except `therock-grpc`, `therock-spdlog` and `therock-elfio` |

To see whether a project is covered, look for `COMPILER_TOOLCHAIN` in its
`therock_cmake_subproject_declare()` call. Without it, the project uses the system
compiler.

`amd-comgr` is the most visible gap, because the HIP runtime loads it into every
application that compiles code at run time. The ASAN modes instrument it through
its own `ADDRESS_SANITIZER` option, but it has no UBSAN equivalent. See
[#10875](https://github.com/ROCm/TheRock/issues/10875).

The UBSAN presets also change these projects, which TheRock's LLVM does build:

| Project                   | Setting      | Effect                                                                                                                                                        |
| ------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `aqlprofile`, `roctracer` | `OFF`        | Not instrumented, as in the ASAN presets.                                                                                                                     |
| `hip-tests`               | `HOST_UBSAN` | Device code is not instrumented, because its standalone device builds do not link the UBSAN runtime ([#10874](https://github.com/ROCm/TheRock/issues/10874)). |
| `composable_kernel`       | `HOST_UBSAN` | Device code is not instrumented in the full presets, because some of its files take about an hour or more each to compile that way.                           |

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

## Troubleshooting

TODO: Add troubleshooting tips here.
