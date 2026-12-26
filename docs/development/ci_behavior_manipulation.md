# CI Behavior Manipulation

**Multi-Arch CI** ([`multi_arch_ci.yml`](https://github.com/ROCm/TheRock/actions/workflows/multi_arch_ci.yml)) is configured by [`configure_multi_arch_ci.py`](../../build_tools/github_actions/configure_multi_arch_ci.py) and reads GPU family definitions from [`amdgpu_family_matrix.py`](../../build_tools/github_actions/amdgpu_family_matrix.py).

## Trigger behavior

The CI pipelines test a growing set of GPU targets depending on trigger type/frequency:

| Trigger type   | Included family groups                                                                                                                             | Notes                                           |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `pull_request` | <ul><li>`amdgpu_family_info_matrix_presubmit`</li></ul>                                                                                            | Common targets with the most test runners       |
| `push`         | <ul><li>`amdgpu_family_info_matrix_presubmit`</li><li>`amdgpu_family_info_matrix_postsubmit`</li></ul>                                             | High priority targets with limited test runners |
| `schedule`     | <ul><li>`amdgpu_family_info_matrix_presubmit`</li><li>`amdgpu_family_info_matrix_postsubmit`</li><li>`amdgpu_family_info_matrix_nightly`</li></ul> | All targets, even those that fail to build      |

### Pull request

CI runs on pull requests if modified files pass the filters in
[`configure_ci_path_filters.py`](../../build_tools/github_actions/configure_ci_path_filters.py).

Builds and tests are skipped on **draft** pull requests. See
[Draft pull requests](#draft-pull-requests).

The following labels may be added to a pull request to modify CI behavior:

| Label or group             | Description                                                                                                                                                                                       |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ci:skip`                  | Skip all builds and tests                                                                                                                                                                         |
| `ci:run-on-draft`          | Run builds and tests on a draft pull request. See [Draft pull requests](#draft-pull-requests).                                                                                                    |
| `ci:run-all-archs`         | Build and test all possible architectures                                                                                                                                                         |
| `ci:exactly`               | Build and test only the architectures named by the `ci:gfx...` labels, dropping the defaults. See [Running exactly the architectures you label](#running-exactly-the-architectures-you-label).    |
| `ci:asan`                  | Enable ASAN CI builds and tests. ASAN CI is skipped by default on PRs unless this label is present.                                                                                               |
| `ci:host-asan`             | Run host-ASAN CI (`multi_arch_ci_host_asan.yml`): build and test gfx90a.                                                                                                                          |
| `ci:asan-debug`            | Run ASAN-Debug CI (`multi_arch_ci_asan_debug.yml`): build asan-debug, test gfx94X and gfx950 on ASAN sandbox runners.                                                                             |
| `ci:windows-driver`        | Enable Windows driver CI, which builds Comgr and the HIP/OpenCL runtimes with the `windows-release-driver` preset. Skipped by default on PRs unless this label is present.                        |
| `ci:run-multi-gpu`         | Opt-in to running multi-GPU tests.                                                                                                                                                                |
| `ci:run-wsl`               | Also test the Linux build on the WSL GPU runner (`test-runs-on-wsl`), as non-blocking `Test <family> (WSL)` jobs for WSL-capable components (hip-tests, rocrtst). Adds to native tests.           |
| `ci:cpu-test-only`         | Run only CPU tests (skip GPU tests). Useful for changes that don't require GPU testing.                                                                                                           |
| `ci:no-downstream-test`    | Test only changed components, skip downstream consumer tests. Useful for submodule bumps where you only want to validate the changed project itself without testing its dependents.               |
| `ci:artifact-cache`        | Experimental: reuse artifacts from the artifact cache instead of building them. See [artifact_cache](/build_tools/artifact_cache/README.md).                                                      |
| `ci:platform:linux`        | Run CI only on Linux (skip Windows builds/tests)                                                                                                                                                  |
| `ci:platform:windows`      | Run CI only on Windows (skip Linux builds/tests)                                                                                                                                                  |
| `ci:gfx...`                | Opt-in to building and testing the specified gfx family (e.g. `ci:gfx120X-all`, `ci:gfx950-dcgpu`)                                                                                                |
| `ci:build:gfx...`          | Opt-in to building only (no tests) for the specified gfx family (e.g. `ci:build:gfx94x`, `ci:build:gfx950`). See [Build/Test-specific labels](#buildtest-specific-architecture-labels).           |
| `ci:test:gfx...`           | Opt-in to testing only for the specified gfx family (e.g. `ci:test:gfx94x`). Requires a corresponding build label. See [Build/Test-specific labels](#buildtest-specific-architecture-labels).     |
| `test:...`                 | Run tests only for the specified projects (e.g. `test:rocthrust`, `test:hipblaslt`). Multiple `test:` labels can be combined.                                                                     |
| `test_runner:...`          | Run tests on only custom test machines (e.g. `test_runner:oem`). Single-arch CI only.                                                                                                             |
| `test_filter:...`          | Override the test level (e.g. `test_filter:comprehensive`, `test_filter:quick`). Takes priority over all other test level logic. See [test_filtering.md](./test_filtering.md) for allowed values. |
| `ci:build-native-linux`    | Opt-in to building native Linux packages (deb/rpm).                                                                                                                                               |
| `ci:skip-native-linux`     | Skip native Linux package builds.                                                                                                                                                                 |
| `ci:build-native-windows`  | Opt-in to building native Windows packages (MSI).                                                                                                                                                 |
| `ci:skip-native-windows`   | Skip native Windows package builds.                                                                                                                                                               |
| `ci:build-python-packages` | Opt-in to building Python packages.                                                                                                                                                               |
| `ci:skip-python-packages`  | Skip Python package builds.                                                                                                                                                                       |
| `ci:skip-rocm`             | Skip ROCm builds and tests; use published ROCm packages for frameworks. See [Building frameworks with published ROCm](#building-frameworks-with-published-rocm).                                  |
| `ci:build-pytorch`         | Opt-in to building PyTorch packages.                                                                                                                                                              |
| `ci:skip-pytorch`          | Skip PyTorch package builds.                                                                                                                                                                      |
| `ci:test-pytorch`          | Run PyTorch GPU tests against the wheels built by this run. Implies `ci:build-pytorch`. See [Testing PyTorch on a pull request](#testing-pytorch-on-a-pull-request).                              |
| `ci:test-pytorch-all`      | Run the PyTorch GPU tests on every built AMDGPU family instead of just the default. Requires `ci:test-pytorch`.                                                                                   |
| `ci:test-pytorch-standard` | Run the `standard` PyTorch test level instead of the `reduced` pull request level. Requires `ci:test-pytorch`.                                                                                    |
| `ci:build-jax`             | Opt-in to building JAX packages.                                                                                                                                                                  |
| `ci:skip-jax`              | Skip JAX package builds.                                                                                                                                                                          |

#### Draft pull requests

Multi-Arch CI skips builds and tests on draft pull requests. A draft is usually
not ready for review, and every push to one would otherwise cost a full CI run
(builds plus GPU test time). The setup job still runs, logs why CI was skipped,
and reports the reason in the job summary.

The workflow's summary check (for example `Multi-Arch CI Summary`) **fails** on
a draft skip, with a message saying why. This is on purpose: a run that built
and tested nothing must never satisfy a required check. A draft cannot be
merged anyway, and the failure clears as soon as a run builds and tests.
Skips for other reasons (`ci:skip`, docs-only changes, the per-workflow labels
below) still pass. That includes a draft that would skip for one of those
reasons once it is ready; for example, the ASAN workflow's summary stays green
on a draft without the `ci:asan` label.

The setup job reads the draft state and labels from the GitHub API when it
starts, not from the event that triggered the run. GitHub does not guarantee the
order in which runs start, so a run for a push made while the pull request was
a draft can start after the pull request is marked ready. Reading the live state
means that run builds instead of skipping. If the API lookup fails, setup falls
back to the event's values and logs why.

To get CI signal on a draft:

- **Mark the pull request ready for review.** CI starts immediately — no new
  push is needed.
- **Add the `ci:run-on-draft` label.** CI starts immediately (the workflows
  trigger on `labeled`) and keeps running on every subsequent push while the
  pull request stays a draft.
- **Re-run all jobs** on the skipped run after doing either of the above.
  Setup reads the current state, so the re-run builds and tests. **Re-run
  failed jobs** does not work here: it re-runs only the failed summary, which
  reuses the setup job's earlier draft-skip result and fails again.

If a pull request has both `ci:skip` and `ci:run-on-draft`, `ci:skip` wins and
nothing runs.

Converting a pull request back to draft also triggers the workflows, so any
in-flight build and test is cancelled instead of finishing a run nobody is
waiting on. With `ci:run-on-draft` present the new run builds and tests again
rather than skipping, so remove that label first if you only want to stop the
run.

`push`, `schedule`, and `workflow_dispatch` runs are unaffected.

#### Per-workflow label inputs

Workflows that call
[`setup_multi_arch.yml`](../../.github/workflows/setup_multi_arch.yml) can set
these inputs. They apply only to `pull_request` events and are ignored on
`push`, `schedule` and `workflow_dispatch`.

| Input                        | Description                                                                                                       |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `pull_request_opt_in_label`  | Skip the run unless the pull request has this label (case-sensitive). Empty by default, which disables the check. |
| `pull_request_opt_out_label` | Skip the run if the pull request has this label (case-sensitive). Empty by default, which disables the check.     |

CI is skipped by the first matching check:

1. The `ci:skip` label is present.
1. `pull_request_opt_in_label` is set and the pull request lacks it.
1. `pull_request_opt_out_label` is set and the pull request has it. The opt-out
   label takes precedence over the opt-in label.
1. The `asan` variant is built without the `ci:asan` or `ci:host-asan` label.
1. Only skippable files changed (see [Pull request](#pull-request)).
1. The pull request is a draft without the `ci:run-on-draft` label. This is
   the only skip that fails the summary check (see
   [Draft pull requests](#draft-pull-requests)).

For example, with `pull_request_opt_in_label: "ci:asan"`, a pull request
without the `ci:asan` label is skipped even if it has `ci:gfx...` or
`ci:run-all-archs` labels.

TheRock's own workflows set the inputs as follows:

- [`multi_arch_ci.yml`](../../.github/workflows/multi_arch_ci.yml) passes empty
  values for both by default, so only the common skip checks apply. Callers
  may set `pull_request_opt_in_label`.
- [`multi_arch_ci_windows_driver.yml`](../../.github/workflows/multi_arch_ci_windows_driver.yml)
  calls main CI with `build_variant: windows-driver` and
  `pull_request_opt_in_label: "ci:windows-driver"`. With that label, it builds
  the compiler-runtime stage, including Comgr and the HIP/OpenCL runtimes,
  with the driver preset. This
  variant disables other stages, artifact reuse, GPU tests, packages, and
  frameworks, regardless of their enabling labels. Architecture labels select
  the Windows GPU families as usual.
- [`multi_arch_ci_asan.yml`](../../.github/workflows/multi_arch_ci_asan.yml)
  defaults `pull_request_opt_in_label` to `ci:asan` when a caller omits it. An
  explicit empty value disables the opt-in check, so the workflow runs on every
  pull request. Because the opt-in check runs before the `asan` variant check, a
  pull request with only `ci:host-asan` is skipped by a caller that keeps the
  `ci:asan` default. Add `ci:asan` to run it.
- [`multi_arch_ci_asan_debug.yml`](../../.github/workflows/multi_arch_ci_asan_debug.yml)
  runs `asan-debug` on pull requests that have the `ci:asan-debug` label, which
  the bump automation adds to the `compiler/amd-llvm` bump pull requests it
  opens. It passes `pull_request_opt_in_label: "ci:asan-debug"`, builds every
  family that supports `asan-debug`, and tests gfx94X and gfx950 on their ASAN
  sandbox runners.

#### Build/Test-specific architecture labels

For fine-grained control over which architectures build vs. test, you can use
`ci:build:gfx...` and `ci:test:gfx...` labels instead of (or in addition to) the
standard `ci:gfx...` labels.

**Use cases:**

- **Build-only (`ci:build:gfx...`)**: Verify compilation for an architecture without
  running tests. Useful when you only need to validate that code compiles for a
  specific GPU target, or when test hardware isn't available/needed.

- **Test-only (`ci:test:gfx...`)**: Force-enable tests for an architecture that
  wouldn't normally run tests on PRs (e.g., due to trigger-based gating). This
  requires a corresponding build label (`ci:gfx...` or `ci:build:gfx...`) since
  tests depend on build artifacts.

**Examples:**

| Labels                               | Result                                             |
| ------------------------------------ | -------------------------------------------------- |
| `ci:build:gfx950`                    | Build for gfx950, skip tests                       |
| `ci:gfx94x`                          | Build and test for gfx94x (standard behavior)      |
| `ci:gfx950` + `ci:test:gfx950`       | Build for gfx950 and force-enable tests            |
| `ci:build:gfx90a` + `ci:test:gfx90a` | Build for gfx90a and force-enable tests            |
| `ci:test:gfx950` (alone)             | **Error**: test label requires corresponding build |

> [!NOTE]
> The `ci:test:gfx...` label will only enable tests if test hardware is available
> for that architecture. If no test runner exists for the family, the label is
> ignored with a warning.

#### Running exactly the architectures you label

The architecture labels above _add to_ the default presubmit families. Add
`ci:exactly` to drop those defaults, making the `ci:gfx...`, `ci:build:gfx...`,
and `ci:test:gfx...` labels the complete architecture selection.

| Labels                                             | Result                                 |
| -------------------------------------------------- | -------------------------------------- |
| `ci:gfx950`                                        | Presubmit families **plus** gfx950     |
| `ci:exactly` + `ci:gfx950`                         | gfx950 only                            |
| `ci:exactly` + `ci:build:gfx950`                   | gfx950 only, no tests                  |
| `ci:exactly` + `ci:gfx950` + `ci:gfx94x`           | gfx950 and gfx94x only                 |
| `ci:exactly` + `ci:run-all-archs`                  | All architectures                      |
| `ci:exactly` (alone)                               | **Error**: no architecture would build |
| `ci:exactly` + `ci:test:gfx950`                    | **Error**: no build label              |
| `ci:exactly` + `ci:gfx94x` + `ci:platform:windows` | **Error**: gfx94x has no Windows build |

Only the architecture selection is narrowed. Package builds, `test:...`,
`test_filter:...`, and `ci:platform:...` keep their usual meaning. `ci:exactly`
also works on `workflow_dispatch` through the `pr_labels` input, where it drops
the caller-supplied `linux_amdgpu_families` / `windows_amdgpu_families`.

#### Disabling ROCm tests (`run_rocm_tests`)

Callers of `setup_multi_arch.yml` can set the boolean input `run_rocm_tests`
(default `true`). Like `build_pytorch` and `build_jax`, it maps to a job group
decided in the setup job (`test_rocm`). Setting it to `false` skips the ROCm
tests for the whole workflow: no GPU or CPU test runners are configured for any
family, and builds are unaffected.

`multi_arch_ci.yml` exposes this as a `workflow_dispatch` input of the same name
(default `true`); set it to `false` for a build-only run.

With the default (`true`):

- The sanitizer nightly-only test gates no longer exist. `asan`, `host-asan` and
  their `-debug` variants run tests on pull request, push, schedule and
  `workflow_dispatch` events wherever `tests_on_trigger` and runners allow.
- `tests_on_trigger`, `ci:test:gfx...`, `ci:build:gfx...`, `ci:cpu-test-only`
  and `run-full-tests-only` behave as described elsewhere in this document.

Callers that want build-only runs on pull requests can pass an expression, as
[`multi_arch_ci_asan.yml`](../../.github/workflows/multi_arch_ci_asan.yml) does:

```yaml
with:
  build_variant: "asan"
  run_rocm_tests: ${{ github.event_name != 'pull_request' }}
```

> [!IMPORTANT]
> Behavior change: asan-family workflows previously had tests disabled whenever
> the family's sandbox runner was blank, which is the case outside rocm-systems
> pull requests, including nightly and `workflow_dispatch` runs. With
> `run_rocm_tests` defaulting to `true`, they now run on the regular runner.
> Callers that want the old behavior set `run_rocm_tests: false`.

#### Building frameworks with published ROCm

When CI-relevant changes are confined to PyTorch or JAX files, CI can skip ROCm
builds and use published ROCm packages. Ownership is listed under `[job_paths]`
in [`skip-ci-config.toml`](../../build_tools/github_actions/skip-ci-config.toml).

Explicit labels override automatic selection:

- Use `ci:skip-rocm` with `ci:build-pytorch` or `ci:build-jax` (or both) to
  build frameworks using the latest nightly ROCm packages.
- Use `ci:skip-pytorch` or `ci:skip-jax` to disable a framework that the
  workflow enables by default.

> [!NOTE]
> Automatic use of published packages is disabled by:
>
> - Build variants other than `release`, until ROCm releases include Python
>   packages for other build variants (see
>   https://github.com/ROCm/TheRock/issues/3161 for example).
> - `ci:build-python-packages`, `ci:build-native-linux`, or
>   `ci:build-native-windows` labels, which request ROCm packaging jobs.
> - Nonempty `build_stages`, `prebuilt_stages`, or `baseline_run_id` inputs,
>   which request specific stage builds or artifact reuse.
> - An `external_repo` input, whose changes are treated as ROCm changes.

See
[ci_overview.md - "Skipping ROCm builds for Framework-only CI runs"](ci_overview.md#skipping-rocm-builds-for-framework-only-ci-runs)
for more details.

#### Testing PyTorch on a pull request

PRs that change [`external-builds/pytorch`](../../external-builds/pytorch) build
_and_ test PyTorch automatically — no label needed.

For PRs to ROCm components that PyTorch consumes, both jobs are opt-in, because
the tests need a GPU runner on top of the build:

| Label              | Effect                                                   |
| ------------------ | -------------------------------------------------------- |
| `ci:build-pytorch` | Build the PyTorch wheels                                 |
| `ci:test-pytorch`  | Build _and test_ the wheels (implies `ci:build-pytorch`) |

Reach for `ci:test-pytorch` when a change is expected to reach PyTorch — a fix
for a downstream bug report, or a feature PyTorch consumes. Without it, the
breakage surfaces later in a submodule bump PR, where it blocks the bump and the
regression range covers everything in the bump rather than one change.

```
ci:test-pytorch
```

Two further knobs widen whatever runs, independently of each other:

| Label                      | Default                  | With the label               |
| -------------------------- | ------------------------ | ---------------------------- |
| `ci:test-pytorch-all`      | `gfx94X-dcgpu` only      | Every built family           |
| `ci:test-pytorch-standard` | The `reduced` test level | The `standard` nightly level |

```
ci:test-pytorch
ci:test-pytorch-all
ci:test-pytorch-standard
```

The default keeps a pull request to one GPU runner and the modules a ROCm-side
change is most likely to break:

| Test level | Modules                                                                                                                    |
| ---------- | -------------------------------------------------------------------------------------------------------------------------- |
| `reduced`  | `test_cuda`, `test_unary_ufuncs`, `test_binary_ufuncs`                                                                     |
| `standard` | `test_nn`, `test_torch`, `test_cuda`, `test_unary_ufuncs`, `test_binary_ufuncs`, `test_autograd`, plus `test_transformers` |

`test_cuda` covers the HIP runtime, stream and memory surface; the ufunc modules
cover elementwise kernel codegen. The modules `standard` adds are the largest and
the least likely to fail for reasons specific to this repository, which is why
they are opt-in. Membership is defined by `WHEEL_TEST_LEVELS` in
[`run_pytorch_tests_full.py`](../../external-builds/pytorch/run_pytorch_tests_full.py).

Notes:

- `ci:test-pytorch` implies `ci:build-pytorch`, since the tests install this
  run's wheels. Pairing it with `ci:skip-pytorch` is rejected as a conflict.
  `ci:skip-pytorch` also turns the automatic tests off: the run then produces
  no wheels to test.
- `ci:test-pytorch-all` and `ci:test-pytorch-standard` only widen an existing
  opt-in, so both are rejected without `ci:test-pytorch`. Add it alongside them
  even on a PyTorch change, where it is otherwise redundant.
- Coverage is resolved against the families the run actually builds. A run that
  does not build a default family falls back to testing what it did build, so
  the label is never a no-op. Families without a configured test runner, or with
  PyTorch tests disabled, drop out.
- Narrowing coverage does not require narrowing the build. Arch labels (or
  `ci:exactly`) still work if you want both.
- Combine with `ci:skip-rocm` to test against published ROCm packages when the
  change does not require a ROCm build.
- Linux only for now. The Windows PyTorch build has no test job yet.
- Smoketests and `rocm-sdk test` run before the suite either way. The much
  larger full suite
  ([`test_pytorch_wheels_full.yml`](../../.github/workflows/test_pytorch_wheels_full.yml))
  remains `workflow_dispatch`-only.

### Push

CI runs on pushes to `main` if modified files pass the filters in
[`configure_ci_path_filters.py`](../../build_tools/github_actions/configure_ci_path_filters.py).

### Schedule

The
[`multi_arch_release.yml`](https://github.com/ROCm/rockrel/blob/main/.github/workflows/multi_arch_release.yml)
workflow in https://github.com/ROCm/rockrel runs once a day. It selects _all_
families, builds release artifacts, and runs comprehensive tests. Families with
a WSL runner (`test-runs-on-wsl`) are also tested on WSL, as with the
`ci:run-wsl` label, in a separate non-blocking `test_artifacts.yml` run whose
name includes the WSL runner label.

### Workflow dispatch

The Multi-Arch CI pipeline can be triggered manually from its GitHub
Actions workflow page:
\[\[ [Multi-Arch CI workflow dispatch](https://github.com/ROCm/TheRock/actions/workflows/multi_arch_ci.yml) \]\]
Inputs allow per-platform family selection, test label filtering, and prebuilt
stage configuration.

The `pr_labels` input accepts comma-separated labels using the same names and
label-driven behavior as pull requests. For example,
`test:rocprim,test_filter:comprehensive` selects rocPRIM tests and requests
comprehensive testing.

#### Running tests against existing artifacts (`test_artifacts.yml`)

[`test_artifacts.yml`](https://github.com/ROCm/TheRock/actions/workflows/test_artifacts.yml)
runs tests against pre-built artifacts. Find a recent successful
[Multi-Arch CI](https://github.com/ROCm/TheRock/actions/workflows/multi_arch_ci.yml)
run on `main`, note its run ID, then go to **Actions** > **Test Artifacts** >
**Run workflow**:

| Input              | Example                                                                                                                                     |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `artifact_run_id`  | `35193881163` (from the Multi-Arch CI run URL). **Required** — this workflow only runs tests and needs artifacts from a previous build run. |
| `artifact_group`   | `multi-arch-release`                                                                                                                        |
| `amdgpu_families`  | `gfx94X-dcgpu`, `gfx110X-all`, `gfx120X-all`, `gfx950-dcgpu`                                                                                |
| `test_runs_on`     | Runner label, e.g. `linux-gfx942-1gpu-ccs-ossci-rocm`                                                                                       |
| `test_type`        | `quick` / `standard` / `comprehensive` / `full`                                                                                             |
| `test_labels`      | `test:rocblas,test:hipblas` (comma-separated, empty = all). Directly selects which test components to run by name.                          |
| `changed_projects` | `rocblas,hipblas` (comma-separated, empty = all). Selects projects and their downstream consumers via the dependency graph.                 |

When both `test_labels` and `changed_projects` are set, the effective test set
is the **intersection** of both filters — only components that match both a
`test_labels` entry and a `changed_projects` dependency are run.

## Prebuilt stages

> [!NOTE]
> This feature is under active development and will evolve as
> automatic stage selection and baseline run lookup are added.
>
> See https://github.com/ROCm/TheRock/issues/3399 for details and
> [`stage_reuse.md`](stage_reuse.md) for the automatic stage-reuse layer
> that builds on the manual inputs described below.

The [Multi-Arch CI](https://github.com/ROCm/TheRock/actions/workflows/multi_arch_ci.yml)
workflow supports skipping individual build stages by copying their artifacts
from a previous workflow run. This will be used in a few scenarios. For example:

- Changes to the rocm-libraries project will use prebuilt artifacts for
  `compiler-runtime`
- Changes to just test scripts or python packages will use prebuilt artifacts for
  all stages

Two workflow inputs control this:

- **`prebuilt_stages`**: Comma-separated list of stage names to skip
  (e.g. `compiler-runtime,runtime-tests,math-libs`). Artifacts for these stages are copied
  from the baseline run instead of being built. Applied to both Linux and
  Windows; stages not present on a platform are ignored.
- **`baseline_run_id`**: The workflow run ID to copy prebuilt artifacts from.
  Required when `prebuilt_stages` is set. Find this in the URL of a previous
  successful Multi-Arch CI run
  (e.g. https://github.com/ROCm/TheRock/actions/runs/22777631940).

> [!IMPORTANT]
> The baseline run must have built the GPU families you want for the current
> run, otherwise the copy will find no matching artifacts.

### Stage names

Stage names come from [`BUILD_TOPOLOGY.toml`](/BUILD_TOPOLOGY.toml).

Currently, stage names must be explicitly specified. In the future these may
be computed based on dependencies and a special "all" option may be available.

<!-- TODO: The workflows currently use `contains(prebuilt_stages, 'name')` for
     substring matching, which would break if a stage name is a prefix of
     another. When configure_multi_arch_ci.py generates the stage list
     automatically, switch to a JSON array and use `fromJSON()` + `contains()`
     for exact matching. -->

For now, these are the common configurations used for testing:

```
compiler-runtime
compiler-runtime,runtime-tests,math-libs,comm-libs,debug-tools,dctools-core,profiler-apps,cv-libs,media-libs
```
