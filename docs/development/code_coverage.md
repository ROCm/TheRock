# Code Coverage

TheRock can build a ROCm library with code coverage instrumentation when the
library implements a `<PROJECT>_ENABLE_COVERAGE` option.

## Enabling coverage for a local build

```bash
cmake -B build -GNinja . \
  -DTHEROCK_AMDGPU_FAMILIES=gfx94X-dcgpu \
  -DTHEROCK_ENABLE_ALL=OFF \
  -DTHEROCK_ENABLE_HIPDNN=ON \
  -DHIPDNN_ENABLE_COVERAGE=ON
```

TheRock passes `-D<PROJECT>_ENABLE_COVERAGE` to the matching subproject
unchanged. `<PROJECT>` is the subproject name in upper case: `hipDNN` reads
`HIPDNN_ENABLE_COVERAGE`. The subproject implements the option itself; TheRock
adds no compiler or linker flags. A subproject that doesn't read the option
builds uninstrumented, and CMake reports the variable as unused at the end of
that subproject's configure.

Most rocm-libraries projects still use an older option name, such as
`BUILD_CODE_COVERAGE`, and build uninstrumented until their CMake moves to
`<PROJECT>_ENABLE_COVERAGE`. Of the projects in the group lists below, only
hipBLASLt, hipDNN, and hipCCL read the new name so far.

### Enabling a whole group

| Option                                | Instruments                                                   |
| ------------------------------------- | ------------------------------------------------------------- |
| `THEROCK_COVERAGE_ROCM_LIBRARIES_ALL` | the subprojects in `THEROCK_COVERAGE_ROCM_LIBRARIES_PROJECTS` |
| `THEROCK_COVERAGE_ROCM_SYSTEMS_ALL`   | the subprojects in `THEROCK_COVERAGE_ROCM_SYSTEMS_PROJECTS`   |
| `THEROCK_COVERAGE_ALL`                | both of the above                                             |

Both lists are in the top-level `CMakeLists.txt`. Each group option sets
`<PROJECT>_ENABLE_COVERAGE=ON` for the subprojects in its list. An explicit
`-D<PROJECT>_ENABLE_COVERAGE=OFF` wins over a group option. These options
default to `OFF` and have no effect on a normal build.

hipCCL's instrumented build doesn't link on the CI build image yet, so add
`-DHIPCCL_ENABLE_COVERAGE=OFF` when using `THEROCK_COVERAGE_ROCM_LIBRARIES_ALL`
or `THEROCK_COVERAGE_ALL`.

## What a project's coverage option must do

TheRock passes only the flag, so `<PROJECT>_ENABLE_COVERAGE` must be complete in
the project itself:

- **LLVM source-based coverage** (`-fprofile-instr-generate -fcoverage-mapping`),
  not gcov. gcov writes `.gcda` files rather than the `.profraw` files the
  coverage tooling merges.
- **Host code only.** For HIP sources, qualify the flags with `-Xarch_host`.
  Otherwise the HIP driver forwards them to device compilation: the runtime
  aborts looking up missing profiling symbols in the device image, and when
  readback succeeds it writes a profile named after the device target (colons
  included, which breaks CI artifact upload).
- **The profile runtime's link dependencies.** `libclang_rt.profile_rocm.a`
  needs libdl and libpthread, which the compiler driver doesn't link. On the
  manylinux_2_28 build image (glibc 2.28) they are separate from libc, so link
  `${CMAKE_DL_LIBS}` and `Threads::Threads` when coverage is on.

## Producing a report locally

Set `LLVM_PROFILE_FILE` with `%p`/`%m` substitutions to keep per-process files
distinct, run the tests, then call `merge_coverage_report.py`:

```bash
export LLVM_PROFILE_FILE="$PWD/coverage-report/profraw/%p-%m.profraw"
ctest --test-dir build/ml-libs/hipDNN/build

python build_tools/github_actions/merge_coverage_report.py \
  --profraw-dir coverage-report/profraw \
  --rocm-dir build/dist/rocm \
  --object-globs "lib/libhipdnn_backend.so*" \
  --summary-output coverage-report/coverage_summary.txt
```

This writes the merged profile to `coverage-report/coverage.profdata`, the lcov
report to `coverage-report/coverage.info` and the per-file table to
`coverage-report/coverage_summary.txt`. None of them reads source files; they
work from coverage mappings alone. `llvm-profdata` and `llvm-cov` must match the
compiler that built the objects; the script uses the copies under
`<rocm-dir>/lib/llvm/bin`, or under `--llvm-bin-dir` if given.

## Coverage CI

```mermaid
graph TD
    dispatch[Dispatch with projects_to_test] --> matrix[setup_coverage_matrix]
    matrix --> compilerRuntime[Build compiler-runtime]
    compilerRuntime --> mathLibs[Build instrumented math-libs]
    mathLibs --> report[Per project: configure, test, report]
```

`multi_arch_ci_coverage_linux.yml` is the entry point: it computes the matrix,
builds the instrumented stack, then fans out to
`multi_arch_ci_coverage_report.yml` per project per GPU family.
`COVERAGE_PROJECTS` in `build_tools/github_actions/configure_coverage_ci.py`
lists the projects it runs for and the binaries each report covers. By
default the report name also selects the `<PROJECT>_ENABLE_COVERAGE` option
and test configuration. A nested project can use its parent's build option
and select its own test jobs.

### Dispatching a run

Start from the Actions tab or `gh` CLI, or let the rocm-libraries nightly
call it via a cross-repo reusable `uses:` workflow call. There is no cron trigger.

Set `projects_to_test`; other inputs use sensible defaults. Each run tests the
instrumented stack it builds, so it doesn't depend on any other run. Running
coverage separately keeps failures off the nightly's status. Automatic nightly
dispatch is a follow-up.

Set `rocm_libraries_sha` to a full commit SHA from `ROCm/rocm-libraries` to
test a change before it reaches TheRock's submodule. If omitted, the math-libs
build uses the submodule commit pinned by TheRock.

To instrument whole groups as well, set `coverage_rocm_libraries_all`,
`coverage_rocm_systems_all` or `coverage_all`. Each passes the matching option
from [Enabling a whole group](#enabling-a-whole-group). Reports still cover
only `projects_to_test`, but see
[What scopes a report to one project](#what-scopes-a-report-to-one-project).
`coverage_rocm_libraries_all` and `coverage_all` also pass
`-DHIPCCL_ENABLE_COVERAGE=OFF`, since hipCCL's instrumented build doesn't link
yet. The rocm-systems projects are in `comm-libs`, which this workflow does not
build yet; see [Adding a stage](#adding-a-stage).

### The instrumented build

`setup_coverage_matrix` runs `configure_coverage_ci.py`, emitting the matrix
and `coverage_cmake_options`. A selection naming a project that is not in
`COVERAGE_PROJECTS` fails immediately.

`build_compiler_runtime` always runs first — every other stage pulls its
inbound artifacts from it. It is a regular, non-instrumented build.
`build_instrumented_math_libs` fans out over GPU families. Report jobs wait for
the whole fan-out, so with several families one failed build skips every
family's report; the default is a single family until multi-arch lands.

`coverage_cmake_options` holds the selected projects' CMake options, such as
`-DHIPDNN_ENABLE_COVERAGE=ON`, and any group options. It is passed to the
math-libs build's `extra_cmake_options` input, which appends it to that stage's
configure line only; TheRock then passes each option to its subproject as
described in
[Enabling coverage for a local build](#enabling-coverage-for-a-local-build).
Everything else builds normally. Artifacts publish under `release_type: ci`.

The instrumented math-libs stage keeps GPU code in the original binaries.
Splitting them with kpack can move ELF program headers so that LLVM's profile
runtime crashes while reading them at exit. This does not change packaging
for regular builds.

### Test execution

Per shard, `test_code_coverage_component.yml` does three things:

1. **Install this run's stack.** The report workflow passes its own run id as
   `generic_run_id`, so `install_rocm_code_coverage_build.py` installs the
   instrumented artifacts as built.
1. **Set `LLVM_PROFILE_FILE`** to a per-shard path (`%p`/`%m`) so concurrent
   processes don't overwrite each other.
1. **Run tests and upload profraw** under `always()` — a failing shard still
   exercised code.

Coverage runs use each component's normal `timeout_minutes` from
`fetch_test_configurations.py`; nothing extends it for instrumented builds.
Instrumented tests run slower, so a component close to its limit may time out.

#### What scopes a report to one project

`object_globs` limits what `llvm-cov` reports on, but not which counters reach
the merged profile. Every project the build instrumented writes profiles when
the tests load it. Inline and template code is `linkonce_odr` and lands in
every binary that uses it, so an instrumented dependency's counters for that
code merge into the report, and no `-object` filter can remove them. This
matters most for header-only libraries such as rocPRIM. For exact numbers, run
one project at a time with the group inputs off.

### Artifacts

| Artifact     | Where                               | Purpose                       |
| ------------ | ----------------------------------- | ----------------------------- |
| Instrumented | CI bucket, this run                 | Stack under test + LLVM tools |
| Profraw      | GitHub Actions artifacts, per shard | Raw profiles for aggregation  |

Profraw names include the project, GPU family, and shard index.

### Report generation

`aggregate_coverage` runs only when every test shard passed, since a failed
shard leaves the report incomplete. It downloads profraw artifacts, reinstalls
the run's artifacts (LLVM tools must match the compiler that produced the
profiles), then runs `merge_coverage_report.py`. Two conditions are fatal: no
profraw files (tests didn't run or the wrong library was loaded) and no
matching objects (`object_globs` doesn't match the project's install layout).

The `coverage-report-<project>-<family>` artifact:

| File                   | What it is                 |
| ---------------------- | -------------------------- |
| `coverage.info`        | lcov report                |
| `coverage_summary.txt` | per-file table with totals |

The job log also prints the table. Uploading the report to Codecov is a
follow-up.

## Selecting projects to run

`projects_to_test` takes comma-separated names from `COVERAGE_PROJECTS`,
case-insensitive. Empty selects all of them. The supported projects are
`hipBLASLt`, `hipDNN`, `stinkytofu`, and `tensilelite`; see
[Adding a project](#adding-a-project).

The hipBLASLt report reads `libhipblaslt.so` and excludes source paths under
`projects/hipblaslt/tensilelite/`, including TensileLite headers instantiated
in that library. It does not read the hipBLASLt test executable. The Jenkins
Math CI report also reads the test executable and excludes other dependency
paths, so compare the two reports with those differences in mind.

The separate `tensilelite` report uses the same `HIPBLASLT_ENABLE_COVERAGE`
build flag and collects profiles from the `tensilelite` and
`tensilelite-common` test jobs. It reads `libtensilelite-host.so` and the three
installed executables that link the client-common archive: `tensilelite-client`,
`cpu-gemm-driver`, and `tensilelite-tests`. The quick tier exercises the client
through `tensilelite-common`; standard also runs TensileLite's installed C++
tests. The initial coverage lane is limited to `gfx94X-dcgpu` so quick runs
include the common job. Other projects can still report on other families.
Python coverage stays in the existing rocm-libraries component CI lane.

The `stinkytofu` report also uses `HIPBLASLT_ENABLE_COVERAGE`. In this build
StinkyTofu is a static archive linked into the rocisa Python extension used
for kernel generation, not into `libhipblaslt.so`. One CPU job on the Linux
`gfx94X-dcgpu` build runs StinkyTofu's C++ unit tests, FileCheck fixtures,
Python bindings tests, and a rocisa conversion test. The report reads the
test executable, FileCheck's `stinkytofu-opt` tool, and both Python
extensions. It does not use profiles from kernel generation at build time.

## Adding a project

1. Implement `<PROJECT>_ENABLE_COVERAGE` upstream as described above. Keep the
   project's old option name as a deprecated alias for a while.
1. Bump the submodule in TheRock.
1. Add the subproject to `THEROCK_COVERAGE_ROCM_LIBRARIES_PROJECTS` or
   `THEROCK_COVERAGE_ROCM_SYSTEMS_PROJECTS` in `CMakeLists.txt`.
1. Verify that a local instrumented build produces a non-empty report; see
   [Producing a report locally](#producing-a-report-locally).
1. To run it in coverage CI, add its subproject name and the globs for its
   instrumented binaries to `COVERAGE_PROJECTS` in
   `build_tools/github_actions/configure_coverage_ci.py`. Match the installed
   paths: the report warns about each unmatched glob and fails if none match.
   The project also needs tests in
   `fetch_test_configurations.py` and an entry per test job in `COMPONENT_MAP` in
   `build_tools/install_rocm_code_coverage_build.py`, since each test shard
   passes `--replace-<job-name>` to that script.

## Adding a stage

Coverage CI builds only `compiler-runtime` and `math-libs`, so every project in
`COVERAGE_PROJECTS` must get its binaries from `math-libs`; a unit test checks
this. Covering a
project from another stage, such as `rccl` in `comm-libs`, needs a build job for
that stage in `multi_arch_ci_coverage_linux.yml` that also receives
`coverage_cmake_options`. A stage needs its inbound artifacts built first: check
its `artifact_group_deps` in `BUILD_TOPOLOGY.toml`, since a missing inbound
artifact won't surface until deep in the build.
