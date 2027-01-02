# Test Filtering

`TheRock` has various stages where each stage will apply a specific test filter.

> Note: Execution time means total test time (excluding environment setup) on a single shard (no parallelization)

## Types of filters

- <b>quick</b>: A "sanity check" to ensure the system is fundamentally working

  - Runs on: pull requests (non-component changes), push to main branch, dev releases
  - Characteristics: Shallow validation, focus on critical paths, component runs properly
  - Execution time: < 5 min
  - Target: build system updates, CI system updates, non-component specific updates

> Note: This label is not intended to run on component changes, this is for build/CI changes that impacts all components and need a quick sanity check

<br/>

- <b>standard</b>: The core baseline tests that ensures the most important and most commonly used functionality of the system are working
  - Runs on: pull requests (component changes), push to main branch (component changes)
  - Characteristics: business-critical logic, covers functionality that would block users or cause major regressions, high signal-to-noise ratio
  - Execution time: < 30 min
  - Target: component-specific core updates, submodule bumps

<br/>

- <b>comprehensive</b>: Test set that builds on top of standard tests, extending deeper test coverage
  - Runs on: nightly releases, scheduled CI
  - Characteristics: deeper validation of edge cases, more expensive scenarios, more combinations of tests
  - Execution time: < 2 hours
  - Target: nightly release validation, daily scheduled run, on-demand PR label

<br/>

- <b>full</b>: Test set that provides the highest level of confidence, validating a system under all conditions and edge cases
  - Runs on: prerelease builds, submodule updates, on-demand
  - Characteristics: exhaustive scenarios, extreme edge cases, aim to eliminate unknown risks
  - Execution time: 2+ hours
  - Target: pre-release testing, submodule bumps, on-demand PR label (`test_filter:full`)

## Test filter implementation

Test filter implementation is done with CTest.
Whatever be the underlying test framework - say gtest, pytest etc - a ctest wrapper will be created over it exposing the capability to run each test category using ctest labels.

To do this the implementation uses a test_categories.yaml file which provides the template to add/exclude the tests to be run for each category, which has to be updated by the component teams. We can add/exclude tests based on the gpu model and OS where the tests are run.

TheRock CI uses the environment variables `TEST_TYPE` to specify the test category and `AMDGPU_FAMILIES` for gpu.

A sample ctest command for a `quick` test run on `gfx110X` will look like

```
ctest -L quick -L ex_gpu_gfx110X
```

More information on implementation and integration is available in the below links:

https://github.com/ROCm/rocm-libraries/blob/develop/shared/ctest/README.md
https://github.com/ROCm/TheRock/blob/main/build_tools/github_actions/test_executable_scripts/README.md

## Selecting CTest bundles with the generic runner

The generic
[`test_runner.py`](/build_tools/github_actions/test_executable_scripts/test_runner.py)
uses `TEST_TYPE` to select a standard test tier. Set `CTEST_LABELS` to narrow that
tier to component-defined bundles, such as `api` or `numerics`. The installed
CTest entries define the bundle labels; adding one does not require adding its
name to TheRock.

| Environment variable          | Meaning                                                                                                                                                                                                                                              |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TEST_TYPE`                   | Standard category, defaulting to `quick` when unset or empty. Values are lowercased and checked against `VALID_TEST_CATEGORIES`, which includes the standard, FFM, and emulation categories. Also selects any component-specific directory override. |
| `CTEST_LABELS`                | Optional comma-separated exact, case-sensitive labels. Match **any** listed label **within** the selected tier and architecture. Unset, empty, or whitespace-only means no additional filter.                                                        |
| `TEST_SHARD_MODE=ctest`       | Partition whole CTest entries. Clear inherited GTest sharding variables so each entry runs all its cases.                                                                                                                                            |
| `TEST_SHARD_MODE=gtest`       | Visit every selected CTest entry on every shard and let GTest partition its cases. Use only when every entry supports GTest sharding.                                                                                                                |
| `TEST_SHARD_MODE=auto`        | Default: retain the existing per-component partitioning strategy, including both layers for components outside the GTest-only list.                                                                                                                  |
| `SHARD_INDEX`, `TOTAL_SHARDS` | One-based index and positive count, both defaulting to `1`.                                                                                                                                                                                          |

For example, after a component installs entries carrying both a tier label and
an `api` or `numerics` label:

```bash
TEST_TYPE=standard CTEST_LABELS=api,numerics TEST_SHARD_MODE=ctest \
python build_tools/github_actions/test_executable_scripts/test_runner.py
```

The caller also supplies the usual `TEST_COMPONENT`, `THEROCK_BIN_DIR`, and
`AMDGPU_FAMILIES`. This selects `standard AND (api OR numerics)`, subject to the
existing architecture selection and exclusions. The corresponding label options
are `-L '^standard$' -L '^(api|numerics)$'`: CTest ANDs separate `-L` arguments.
Omitting `CTEST_LABELS` selects the normal tier. Bundle labels describe test
contents and do not imply an expected result.

Whitespace around each label is trimmed and duplicates are removed. Label
names are matched literally, with regex characters escaped. Empty list entries
such as `api,,numerics` are errors. Each requested label must exist in the
resolved test directory, so `api,numreics` fails before executing tests.
A known label may still match no entries in the selected tier or architecture;
that empty final selection also fails. `TEST_TYPE` retains its existing
validation behavior: an unknown category logs an error and falls back to `quick`.

`CTEST_LABELS` does not change directory routing or tier exclusions. For
example, `TEST_TYPE=quick CTEST_LABELS=api` still uses rocWMMA's `quick`
directory override and filters its entries by `api`; see
[directory routing](../../build_tools/github_actions/test_executable_scripts/README.md#component-directory-routing).
Multi-GPU split components retain the `multigpu_` tier convention: the same
inputs select `multigpu_quick AND api`. Bundle labels are used as supplied.

Both shard variables default to `1` and can be omitted for an unsharded set.
To partition a larger selection, set `TOTAL_SHARDS` and run each `SHARD_INDEX`
from `1` through that count with the same tier, labels, and installed inventory.
Filtering happens before CTest partitions the selected entries. Separate sets
with different CI policies use separate runner invocations; shard indices divide
the entries within each selection.

A selection matching zero CTest entries after filtering fails in every sharding
mode. A CTest shard index beyond the selected entry count also fails, because
CTest can otherwise execute the entire selection. In `auto` mode, a selection
with exactly one entry instead runs that entry on every GTest shard, preserving
existing jobs such as rocBLAS. These checks count CTest
entries, not the cases inside a test executable. Components must still detect
empty GTest filters or unexpected skips when their test policy requires it.

The runner returns CTest's failure status for every selection. The calling CI
owns result handling and unique output paths for each set/shard.

## Component-owned job splitting (`ci_jobs.toml`)

A component can split its single CI test job into per-subsystem jobs without adding static entries to `fetch_test_configurations.py` by committing a `ci_jobs.toml` manifest (schema v1) in its own repository and setting `jobs_manifest = {"submodule": ..., "path": ...}` on its `test_matrix` entry.

- **Lockstepped with artifacts:** `build_tools/github_actions/component_test_jobs.py` reads `ci_jobs.toml` at the submodule commit recorded in the run's `therock_manifest.json`, falling back to the single unsplit job outside CI or on fetch failure, and failing fast on an invalid manifest.
- **Complete, disjoint partition:** Each `[[group]]` selects a subset of CTest labels (for `test_runner.py` and wrappers forwarding env vars) or pytest markers (for `pytest_runner.py`); the `[remainder]` job (default `unit`) runs everything not claimed by any group. Groups may specify `test_types`, `shard_mode` (`auto` | `ctest` | `gtest`), per-tier/platform `shards` (≤ 4/job, ≤ 12/component), `timeout_minutes`, `allow_empty`, and `[[group.exclude_family]]`.
- **Budget enforcement:** `quick` tier jobs are capped at 1 shard and **≤ 5 minutes** `timeout_minutes` at manifest parse time, matching the `< 5 min` single-shard requirement above.
- **Runner compatibility:** Only runners registered in `component_test_jobs.SUPPORTED_RUNNERS` (`test_runner.py`, `test_hipkernelprovider.py`, `pytest_runner.py`) may opt into `jobs_manifest`; unsupported scripts fail config validation instead of silently ignoring group filters.

## Additional information

- Each test filter should build on top of each other, to bring confidence to ROCm at each stage of development
- These test execution times will be enforced with GitHub Actions step timeouts, and going over the timeout will cause a CI failure
