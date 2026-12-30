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
adds no compiler flags, and its only linker flags are the profile runtime's
libraries (see
[What a project's coverage option must do](#what-a-projects-coverage-option-must-do)).
A subproject that doesn't read the option builds uninstrumented, and CMake
reports the variable as unused at the end of that subproject's configure.

Most rocm-libraries projects still use an older option name, such as
`BUILD_CODE_COVERAGE`, and build uninstrumented until their CMake moves to
`<PROJECT>_ENABLE_COVERAGE`. Of the projects in the group lists below, only
hipDNN, rocRAND, hipRAND, hipTensor and hipCCL read the new name so far.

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
  manylinux_2_28 build image (glibc 2.28) they are separate from libc.
  TheRock appends `-ldl -lpthread` to the executable and shared library link
  flags of a subproject whose option is on, on Linux, so the project doesn't
  need to. A project that replaces those link flags itself must keep them.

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
work from coverage mappings alone. Add `--html-output coverage-report/html` for
an annotated line-by-line report; that one does read the sources, so pass
`--path-equivalence <build-path>,<local-path>` if they moved since the build. `llvm-profdata` and `llvm-cov` must match the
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
lists the projects it runs for, by TheRock subproject name, with the binaries
each report covers. The rest follows from the name: the
`<PROJECT>_ENABLE_COVERAGE` option that instruments the project and its tests
in `fetch_test_configurations.py`.

### Dispatching a run

Start from the Actions tab or `gh` CLI, or let the rocm-libraries nightly
call it via a cross-repo reusable `uses:` workflow call. There is no cron trigger.

Set `projects_to_test`; other inputs use sensible defaults. The alias
`rocm_libraries_all` selects every project in `COVERAGE_PROJECTS` that is in
`THEROCK_COVERAGE_ROCM_LIBRARIES_PROJECTS`, so newly onboarded projects are
picked up without editing callers. An alias only selects report jobs; it does
not instrument the whole group.

By default a run tests the instrumented stack it builds, so it doesn't depend
on any other run. Set `baseline_run_id` (with `baseline_repository` and
`baseline_release_type` when that run is in another repository or channel) to
take the non-instrumented dependencies from a regular run instead: each test job
installs the baseline and replaces only the project under test from the
instrumented stack, keeping instrumented dependencies out of the profiles. The
rocm-libraries nightly does this, passing its own regular build's run as the
baseline, `projects_to_test: rocm_libraries_all`, its `external_repo_config` and
`secrets: inherit`.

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
Everything else builds normally. Artifacts publish under `release_type: ci`,
in the `<run_id>-coverage` namespace rather than `<run_id>`: a caller that
builds a regular stack in the same workflow run (such as the rocm-libraries
nightly) produces artifacts with the same names, and the two would overwrite
each other. See
[Variant builds](workflow_outputs.md#variant-builds).

`external_repo_config` is forwarded to both builds, so a caller such as the
rocm-libraries nightly measures the commit under test rather than TheRock's
pinned submodules.

### Test execution

Per shard, `test_code_coverage_component.yml` does three things:

1. **Install the stack under test.** `install_rocm_code_coverage_build.py`
   installs `generic_run_id`, then replaces the project's files from
   `code_coverage_run_id` (this run's `<run_id>-coverage`). With
   `baseline_run_id` the base install is the baseline run, fetched from
   `baseline_repository` in `baseline_release_type`'s bucket; without it, both
   ids are this run's, so the instrumented artifacts are tested as built.
1. **Set `LLVM_PROFILE_FILE`** to a per-shard path (`%p`/`%m`) so concurrent
   processes don't overwrite each other.
1. **Run tests and upload profraw** under `always()` — a failing shard still
   exercised code. Device-side profiles (named after the GPU target, with
   colons that `upload-artifact` rejects) are dropped first with a warning:
   their presence means kernels were instrumented, which they should not be.

Instrumented tests run slower, so with `BUILD_VARIANT=coverage`
`fetch_test_configurations.py` scales each component's `timeout_minutes` by 4,
capped at 180 minutes so the step stays inside the job's 210-minute limit. A
timeout already above the cap is never shortened.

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
| Instrumented | CI bucket, `<run_id>-coverage`      | Stack under test + LLVM tools |
| Profraw      | GitHub Actions artifacts, per shard | Raw profiles for aggregation  |

Profraw names include the project, GPU family, and shard index.

### Report generation

`aggregate_coverage` runs only when every test shard passed, since a failed
shard leaves the report incomplete. It downloads profraw artifacts, reinstalls
the run's artifacts (LLVM tools must match the compiler that produced the
profiles), fetches the sources of the project's `build_stage` for the HTML
report, then runs `merge_coverage_report.py`.

A report that measured nothing fails rather than publishing 0%. These are
fatal:

- no profraw files (tests didn't run or the wrong library was loaded)
- no matching objects (`object_globs` doesn't match the install layout)
- profiles holding no counters (the coverage flags never reached the compiler,
  or every process died before writing its profile)
- objects with no coverage mapping (the project's coverage option did not take
  effect)
- no instrumented line hit (the tests loaded a different copy of the project)

The `coverage-report-<project>-<family>` artifact:

| File                   | What it is                                            |
| ---------------------- | ----------------------------------------------------- |
| `coverage.info`        | lcov report, paths relative to rocm-libraries         |
| `coverage_summary.txt` | per-file table with totals                            |
| `html/index.html`      | annotated report; skipped if sources can't be fetched |

The totals are also written to the job's summary page.

#### Codecov

The lcov is uploaded to Codecov with `codecov/codecov-action`, filed under the
flag `<codecov_flag> - Nightly` (the subproject name, e.g. `hipDNN`). The
upload needs a `CODECOV_TOKEN` repository secret, passed down with
`secrets: inherit`, so a cross-repo caller must pass `secrets: inherit` too.
Without the token the upload is skipped with a notice, and the lcov artifact is
still published. An upload failure does not fail the job.

The lcov's `SF:` paths are rewritten to be relative to the rocm-libraries
repository (`--lcov-strip-prefix`), and build-tree generated files are dropped
(`--ignore-filename-regex '.*/build/.*'`), so Codecov can match them against
the repository tree. Both assume the rocm-libraries nightly's checkout layout,
with Codecov's `working-directory` at `rocm-libraries/`.

## Selecting projects to run

`projects_to_test` takes comma-separated names from `COVERAGE_PROJECTS`,
case-insensitive. Empty selects all of them. `hipDNN`, `rocRAND`, `hipRAND`
and `hipTensor` are listed so far; see [Adding a project](#adding-a-project).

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
   `build_tools/github_actions/configure_coverage_ci.py`. The globs must match
   what the project actually installs — a miss fails the report job rather than
   publishing zero. The project also needs tests in
   `fetch_test_configurations.py` and an entry in `COMPONENT_MAP` in
   `build_tools/install_rocm_code_coverage_build.py`, since each test shard
   passes `--replace-<project>` to that script.

## Adding a stage

Coverage CI builds only `compiler-runtime` and `math-libs`, so every project in
`COVERAGE_PROJECTS` must be in `math-libs`; a unit test checks this. Covering a
project from another stage, such as `rccl` in `comm-libs`, needs a build job for
that stage in `multi_arch_ci_coverage_linux.yml` that also receives
`coverage_cmake_options`. A stage needs its inbound artifacts built first: check
its `artifact_group_deps` in `BUILD_TOPOLOGY.toml`, since a missing inbound
artifact won't surface until deep in the build.
