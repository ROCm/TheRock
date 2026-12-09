# Emulated (rocjitsu) Tests

Emulated tests run a component's tests on a GPU family's Linux build under the
[rocjitsu](https://github.com/ROCm/rocm-systems/tree/develop/emulation/rocjitsu)
GPU emulator, on CPU-only runners. The test binaries and scripts are the same
ones the GPU runners use: rocjitsu stands in for the kernel driver, so the tests
see an emulated GPU of that family. Emulated tests supplement real-GPU testing;
they do not replace it.

How to request emulated tests on a pull request (`ci:rocjitsu:<family>` and
`ci:run-rocjitsu`) is in
[CI Behavior Manipulation](ci_behavior_manipulation.md#emulated-rocjitsu-tests).
This page is for maintainers: how it works, and how to add an architecture or
a test component.

## How it works

Emulated tests are ordinary CPU-runner test jobs (`linux_cpu_runner`), listed
beside the family's other test jobs as `<component> (rocjitsu)`.

1. **Selection.** `configure_multi_arch_ci.py` decides which families to
   emulate, independently of their real-hardware tests:

   - a `ci:rocjitsu:<family>` label emulates that family;
   - `ci:run-rocjitsu` emulates the families marked `rocjitsu-default`;
   - on unlabeled runs, a family emulates when the run's trigger is in its
     `rocjitsu-tests-on-trigger`, like `tests_on_trigger` for real hardware.

   Each emulated family is added to the Linux build, and its `per_family_info`
   entry gets `rocjitsu_emulate`.

1. **Jobs.** The family's usual test job passes `rocjitsu_emulate` to
   `test_artifacts.yml`. `fetch_test_configurations.py` then adds a
   `<component> (rocjitsu)` job for each selected component with a `rocjitsu`
   block. The usual selection applies (changed projects, `test:` labels,
   skipped stages), but not the component's hardware family filters. The job
   runs on a Linux CPU runner from the `sanitizer` pool (the many-core,
   large-memory runners ASAN tests use) with no GPU devices, its artifact fetch adds
   `--rocjitsu`, and its test script is wrapped by
   [`run_under_rocjitsu.py`](../../build_tools/github_actions/test_executable_scripts/run_under_rocjitsu.py).

1. **Sanity check.** `test_component.yml` runs
   `print_driver_gpu_info.py --rocjitsu-config` first. It fails the job if the
   emulator does not present a GPU of the family's target, or if a target in
   `_SHIPPING_REVISION_TARGETS` reports ASIC revision 0.

1. **Tests.** `run_under_rocjitsu.py` starts the rocjitsu launcher in daemon mode,
   so the test script and every process it starts share one emulated GPU.

### Timeouts and shards

Tests run many times slower under emulation. The family's
`rocjitsu-timeout-multiplier` (default `ROCJITSU_DEFAULT_TIMEOUT_MULTIPLIER`,
5\) is exported as `ROCM_TEST_TIMEOUT_MULTIPLIER`, which stretches per-test
timeouts: see
[Test Filtering](test_filtering.md#slow-runners-rocm_test_timeout_multiplier).
One emulator runs a test about 18 times slower than a GPU, but with batches each
test process runs only a small slice of a suite, so a much smaller stretch is
enough. Raise it for a family whose tests need more. Emulated jobs also set
`ROCM_TEST_EMULATION=1`, so tests and test runners can leave out hardware-only
tests.

Each emulated job keeps the component's step timeout, so it is bounded by the
same per-job limit as on a GPU. The work is split over more shards instead. A
component must set its shard count in its `rocjitsu` block's `total_shards`;
there is no derived default, because a test script that ignores `SHARD_INDEX`
and `TOTAL_SHARDS` would run its whole suite in every shard. A starting point is
the Linux shard count for the tier times the multiplier, then measure. Unlike
hardware jobs, the quick tier may use several shards: they run on CPU runners,
not scarce GPUs, and each shard should still finish within the quick tier's
time budget.

### Test tiers and categories

Emulated jobs run the run's test tier (`quick` on most pull requests, deeper
with a `test_filter:` label, a `test:` label, or on scheduled runs), capped by
the block's `test_types`, which defaults to `["quick"]`. A job runs the deepest
listed tier that is no deeper than the run's; if none qualifies, no emulated job
is scheduled. The family's `test_type_for_family` does not apply: it reflects
scarce hardware, not the emulator. A block that lists more than one tier gives
`total_shards` as a map from tier to shard count, for example
`{"quick": 3, "standard": 12}`.

Which tests a tier runs under emulation is up to the component. Its block's
`test_categories` maps a tier to a test category, for example
`{"standard": "rocjitsu-standard"}`, defined in the component's own test
categories like the `ffm-*` ones. That leaves out tests that only make sense
on hardware (very large buffers, stress, live tuning) without any special
mechanism. Without a mapping, the tier's own category runs.

Within a job, `run_under_rocjitsu.py` gives each batch the time left in the job,
less a reserve for each wave of batches still waiting after it. A batch that runs
out of time is stopped with its emulator and reported, and the rest still run.
An empty gtest shard exits 0, so the job also fails if its batches' gtest
summaries add up to 0 tests (a filter that matches nothing). A test script that
prints no gtest summary gets a warning instead.

### Memory and batches

Emulated device memory lives in host RAM, and a test process keeps it until it
exits. hipBLASLt's tests hold about 1 to 1.5 GB each. The block's `batches` runs
each shard as that many fresh processes (shard `k` of `T` becomes sub-shards
`k`, `k+T`, ... of `T` times the batch count), which bounds memory per process.

### Parallel batches

One emulator keeps only a few host cores busy most of the time: a hipBLASLt
batch averaged about 2 busy cores on a 32-core host, with short bursts during
large kernels. The block's `parallel` runs that many batches at once, each with
its own emulator, and prints each batch's output whole when it ends. Each
emulated job ends with a `rocjitsu CPU use:` line giving the average busy cores,
read from the container's cgroup. For hipBLASLt on 128-core CI runners, 8 at a
time kept about 95 cores busy and cut a shard's time to about a quarter. Peak
memory is about the parallel count times one batch's peak. On a smaller runner,
`run_under_rocjitsu.py` caps the count at one batch per 16 host cores.

### Advisory until gating

Emulated jobs are advisory: a failing emulated test does not fail the run,
whatever the component's `expect_failure` says. A component's block sets
`"gating": True` once its emulated results are reliable.

### Family filters

The component's `include_family` and `exclude_family` lists are for hardware
and do not apply to emulated jobs; the block has its own. For example,
hipBLASLt excludes `gfx1250` on Linux GPU runners but runs under gfx1250
emulation.

### Retries

The Test step is not retried for emulated jobs. An emulated failure is not a
hardware flake, and `run_under_rocjitsu.py` already uses the step's time budget,
so a retry would only run into the step timeout.

## Adding an architecture

1. **Find a rocjitsu config.** It lives in `emulation/rocjitsu/configs/` in
   rocm-systems and ships in the `rocjitsu` artifact under
   `share/rocjitsu/configs/`. It must emulate one GPU through the emulated
   kernel driver.
1. **Check it locally** (see [Running locally](#running-locally)):
   `print_driver_gpu_info.py --rocjitsu-config <config>` must report the family's
   gfx target. Time one component's tests to estimate the slowdown against a
   GPU.
1. **Edit the family's `linux` entry** in
   [`amdgpu_family_matrix.py`](../../build_tools/github_actions/amdgpu_family_matrix.py):
   - `rocjitsu-config`: the config file name. This lets the family be emulated
     and gives it a `ci:rocjitsu:<family>` label.
   - `rocjitsu-default` (optional): include the family in `ci:run-rocjitsu`.
     Keep this set small.
   - `rocjitsu-tests-on-trigger` (optional): triggers that emulate the family
     without a label, for example `["nightly"]`.
   - `rocjitsu-timeout-multiplier` (optional): the measured slowdown, if it
     differs much from the default.
1. **Revision constraints.** If only some revisions of the target ship, add the
   target to `_SHIPPING_REVISION_TARGETS` in
   [`print_driver_gpu_info.py`](../../build_tools/print_driver_gpu_info.py) and a
   check of its config to `amdgpu_family_matrix_test.py`, like the gfx1250 one.
1. **Create the label.** `configure_ci_labels.py` generates `ci:rocjitsu:<family>`
   from the matrix. After the change merges, a maintainer with label permissions
   runs `configure_ci_labels.py --repo <OWNER/REPO> --create` for TheRock and for
   the repositories whose CI uses TheRock's workflows. In those repositories the
   label does nothing until their TheRock pin includes the family's
   `rocjitsu-config`.
1. **Test it** with a Multi-Arch CI `workflow_dispatch` that sets
   `pr_labels=ci:exactly,ci:build:<family>,ci:rocjitsu:<family>` (`ci:build:`
   keeps the family's real-hardware tests off).

## Opting in a component

Add a `rocjitsu` block to the component's entry in
[`fetch_test_configurations.py`](../../build_tools/github_actions/fetch_test_configurations.py).
Its test script must honor `SHARD_INDEX` and `TOTAL_SHARDS`. hipBLASLt's block
is an example:

```
"rocjitsu": {
    "total_shards": {"quick": 3},
    "batches": 130,
    "parallel": 8,
},
```

1. **Shards (required).** Set `total_shards`. Start from the Linux shard count
   for the tier times the multiplier, then adjust to measured times so each
   shard fits in the step timeout.
1. **Family filters.** Set the block's `include_family` or `exclude_family` if
   needed; the component's hardware ones do not apply.
1. **Deeper tiers (optional).** To run more than `quick` under emulation, list
   the tiers in `test_types`, give a shard count per tier, and map each tier to
   the component's emulation category in `test_categories`. Tune each tier
   separately; see [Test tiers and categories](#test-tiers-and-categories).
1. **Batches.** If the test process grows large under emulation, set `batches`
   so each process runs fewer tests. Measure peak memory locally first.
1. **Parallel batches.** Set `parallel` so the runner's cores stay busy, then
   check the `rocjitsu CPU use:` line in a CI run. Keep the parallel count times
   one batch's peak memory well under the runner's RAM.
1. **Overrides (optional).** `test_script` runs a different script under the
   emulator, such as a component's own launcher; `timeout_minutes` changes the
   step timeout; `cpu_runner_pool` names a different Linux CPU runner pool.
1. **Test it** locally and with a `workflow_dispatch` run, as above.
1. **Make it gating.** Set `"gating": True` once emulated results are reliable,
   so emulated failures fail the run.

## Running locally

```bash
python build_tools/install_rocm_from_artifacts.py \
  --amdgpu-family gfx125X-dcgpu --amdgpu-targets gfx1250 \
  --run-id <CI run ID> --output-dir build --rocjitsu --blas --tests

export THEROCK_BIN_DIR=build/bin
python build_tools/print_driver_gpu_info.py --rocjitsu-config gfx1250_mi455x.json

SHARD_INDEX=1 TOTAL_SHARDS=10 TEST_COMPONENT=hipblaslt TEST_TYPE=quick \
AMDGPU_FAMILIES=gfx125X-dcgpu \
python build_tools/github_actions/test_executable_scripts/run_under_rocjitsu.py \
  --config gfx1250_mi455x.json --batches 40 --timeout-multiplier 5 \
  --script "python build_tools/github_actions/test_executable_scripts/test_runner.py"
```

- Memory grows with each test. Watch it on a workstation: one unbatched
  hipBLASLt shard reached 38 GB in under two minutes, and a batch of about 10
  tests peaks near 17 GB. Add `--parallel N` only if N such batches fit in RAM.
- `run_under_rocjitsu.py` and the sanity check set `HSA_ENABLE_DXG_DETECTION=0`,
  which keeps the runtime off the WSL `/dev/dxg` path. Without it, under WSL the
  tests silently run on the host's real GPU instead of the emulator.
