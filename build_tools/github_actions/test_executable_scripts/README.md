# Test Runner

`test_runner.py` is a **generic test runner** used by GitHub Actions to run component tests (e.g. MIOpen). It relies on a standardized CTest naming and labeling scheme so that only tests valid for the current scenario are run.

This document describes how the mechanism works, what the component must provide, and how it ties into CI.

For test tiers, bundle-selection examples, and runner inputs, see
[test filtering](/docs/development/test_filtering.md).

______________________________________________________________________

## Overview

1. The script is invoked by the **Test component** workflow with env vars set (component name, GPU arch, test type, sharding).
1. The script expects the component under test to have a ctest based interface, with labels corresponding to test categories like quick, standard, comprehensive and full(which can be run for scenarios like quick test, pre-commit etc)
1. The component can opt to always exclude some tests or based on condition like OS and GPU where the test is getting run
1. The script discovers which **GPU-specific test suites** exist by running `ctest --print-labels` and parsing labels of the form `ex_gpu_{gpu_arch}`.
1. It builds and runs a **ctest** command with the right labels and options (category, parallelism, sharding, etc.).

Component-specific directory, environment, and execution settings are defined
in the runner's `COMPONENT_OVERRIDES` map.

______________________________________________________________________

## Test Naming and Labels (Component Contract)

For this runner to work, the component’s CTest configuration must follow this convention.

### CTest labels (discovery)

The script runs `ctest --print-labels --test-dir <component>` and collects every label that starts with **`ex_gpu_`**. The suffix is treated as the GPU architecture (e.g. `ex_gpu_gfx110X` → `gfx110X`, `ex_gpu_gfx950` → `gfx950`). Only labels whose suffix starts with `gfx` are used.

### CTest labels (selection)

- **Category:** `TEST_TYPE` selects a supported test tier and defaults to `quick` when unset or empty. Values are lowercased and checked against `VALID_TEST_CATEGORIES`; unknown values retain the existing error and fallback to `quick`. The category label is matched exactly.
- **Optional bundles:** `CTEST_LABELS` is a comma-separated list of exact, case-sensitive labels. The runner trims whitespace, removes duplicates, and matches any listed label within the selected category. Unknown labels and empty comma-separated entries fail before tests run. An unset or whitespace-only value adds no filter. See [selection examples](/docs/development/test_filtering.md#selecting-ctest-bundles-with-the-generic-runner).
- **GPU-specific suites:** For a given `gpu_arch`, the script looks for a label `ex_gpu_{gpu_arch}` (e.g. `ex_gpu_gfx1150`, `ex_gpu_gfx11X`). It uses `-L ex_gpu_<arch>` when it finds a matching label, or `-LE ex_gpu` to exclude all GPU-specific tests when no match is found or when no GPU is specified.

So the component must assign GPU-specific tests the label `ex_gpu_{gpu_arch}` (and typically a category label like `quick` or `standard`).

______________________________________________________________________

## Component directory routing

The default test directory is `$THEROCK_BIN_DIR/<component-directory>`, where
`COMPONENT_DIR_MAPPING` maps job names to directory names. The runner applies
`COMPONENT_OVERRIDES` in this order:

1. `test_dir_by_type[TEST_TYPE]`, when a matching entry exists.
1. A fixed `test_dir`, when provided.
1. The default directory.

Override paths are relative to the ROCm installation prefix, the parent of
`THEROCK_BIN_DIR`. `TEST_TYPE` is a lookup key, not a directory name appended to
the path. For example:

```python
COMPONENT_OVERRIDES = {
    "rocwmma": {
        "test_dir_by_type": {
            "quick": ["bin", "rocwmma", "regression"],
        },
    },
}
```

This sends rocWMMA's `quick` tier to `<ROCm prefix>/bin/rocwmma/regression`.
Other tiers use its default directory unless they have their own override.
`CTEST_LABELS` filters entries within the directory chosen by `TEST_TYPE`.
For example, `TEST_TYPE=quick CTEST_LABELS=api` selects entries labeled both
`quick` and `api` in the regression directory. No directory override is needed
for the bundle label.

______________________________________________________________________

## Execution Flow

1. **Resolve component directory**
   Map `TEST_COMPONENT` (e.g. `miopen`) to the test directory name (e.g. `MIOpen`) via `COMPONENT_DIR_MAPPING`, then apply the [directory routing](#component-directory-routing) above using the validated `TEST_TYPE`. Fail if the resolved directory does not exist.

1. **Discover GPU suites and labels**
   Check that the directory contains tests, then run `ctest --print-labels --test-dir <TEST_DIR>`. Collect labels beginning with `ex_gpu_` whose suffix starts with `gfx` (e.g. `ex_gpu_gfx110X` → `gfx110X`). These identify category variants with architecture-specific test exclusions already applied. Also collect tier exclusion labels and check that every requested `CTEST_LABELS` name exists in this directory.

1. **Choose category and optional bundles**
   Use the lowercased, validated `TEST_TYPE` as the category label. An unset or empty value defaults to `quick`; an unknown category logs an error and falls back to `quick`. Multi-GPU split jobs select `multigpu_<category>`. If `CTEST_LABELS` is set, require a match against any of its exact, case-sensitive labels in addition to the category. Bundle labels are used as supplied.

1. **Resolve GPU arch**
   Parse `AMDGPU_FAMILIES` for the first `gfx...` token (e.g. `gfx1151`). If missing or generic, exclude all GPU-specific variants with `-LE ex_gpu` and use the ordinary category entries.

1. **Match GPU to suite**
   `find_matching_gpu_arch()` first prefers an exact match in the discovered set (e.g. `gfx1151`). Otherwise, it tries family patterns from most to least specific: for `gfx1151`, `gfx115X` before `gfx11X`. If a match exists, add an exact `-L '^ex_gpu_<matching_arch>$'` filter. Otherwise, exclude the GPU-specific variants with `-LE ex_gpu`.

1. **Build the CTest command**
   Start with an exact category filter, such as `ctest -L '^standard$'`. Add the GPU filter above and, when requested, a bundle filter such as `-L '^(api|numerics)$'`. CTest ANDs separate `-L` options, so the result is the tier intersected with the requested bundles and GPU variant. Regex characters in label names are escaped.

   Combine tier exclusion labels (`<category>_exclude` and `<category>_therock_ci_exclude`, using the `multigpu_` prefix for split jobs) and any `ex_gpu` exclusion into one `-LE` expression with OR semantics. Apply configured component/GPU-family test-name exclusions with `--exclude-regex`.

   Common options include `--output-on-failure`, `--no-tests=error`, `--parallel <N>`, `--timeout <seconds>`, `--test-dir <TEST_DIR>`, and `-V`. Parallelism defaults to `1`; component overrides can change it or omit the parallel option, and can disable verbose output. Components with a resource-spec generator also receive `--resource-spec-file`.

   When CTest sharding is active, add `--tests-information <SHARD_INDEX>,,<TOTAL_SHARDS>` to partition the filtered entries. Validate the one-based shard configuration; for multiple CTest shards, reject a starting index beyond the filtered entry count because CTest can otherwise execute the whole selection. In `auto` mode, a selection with exactly one entry runs on every GTest shard, preserving existing jobs such as rocBLAS.

1. **Run CTest**
   Execute the command in `THEROCK_DIR` with the component environment and `ROCM_PATH`. `TEST_SHARD_MODE=ctest` removes inherited GTest sharding variables so each entry runs all its cases. `gtest` sets `GTEST_SHARD_INDEX` and `GTEST_TOTAL_SHARDS` and disables CTest stride sharding. The default `auto` mode retains the existing per-component behavior. Every mode fails on an empty CTest selection and propagates CTest's result.

______________________________________________________________________

## CI Integration

- **Workflow:** `.github/workflows/test_component.yml` runs the test step with env vars such as `TEST_COMPONENT`, `TEST_TYPE`, `AMDGPU_FAMILIES`, `SHARD_INDEX`, `TOTAL_SHARDS`.
- **Optional selection:** Callers can pass `CTEST_LABELS` to narrow a tier to component-defined bundles. Each selected entry must carry both its tier and a matching bundle label.
- **Component-owned job splitting (`ci_jobs.toml`):** `component_test_jobs.py` emits `CTEST_LABEL_INCLUDE_REGEX`, `CTEST_LABEL_EXCLUDE_REGEX`, `CTEST_LABEL_DISJOINT_REGEX`, and `CTEST_ALLOW_EMPTY` (mutually exclusive with `CTEST_LABELS`). The runner verifies disjointness and gtest-sharding safety via `ctest --show-only=json-v1` before running tests; see [Component-owned job splitting](/docs/development/test_filtering.md#component-owned-job-splitting-ci_jobstoml).
- **Test script:** For components that use this mechanism, the test script is set to `python .../test_runner.py` in `build_tools/github_actions/fetch_test_configurations.py` (e.g. MIOpen).
- **Sharding:** The workflow matrix uses `shard_arr` from the same config. `TEST_SHARD_MODE` selects the sharding layer; see [runner inputs and examples](/docs/development/test_filtering.md#selecting-ctest-bundles-with-the-generic-runner). Both shard variables default to `1`.

______________________________________________________________________

## Adding a New Component to This Runner

1. **In the component (e.g. CMake/CTest):**

- Name GPU-specific tests `{target}_{category}_{gpu_arch}_suite`.
- Assign labels `ex_gpu_{gpu_arch}` and the category label (`quick` / `standard` or equivalent).

2. **In TheRock:**

- In `test_runner.py`, add a job name → directory mapping in `COMPONENT_DIR_MAPPING` if the names differ.
- In `fetch_test_configurations.py`, set the component’s `test_script` to `python .../test_runner.py` and set `job_name` (and shards, timeout, etc.) as needed.

After that, the generic flow resolves the directory, discovers labels, matches the
GPU, and runs CTest with the selected labels and sharding mode.
