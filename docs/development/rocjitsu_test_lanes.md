# Emulated (rj) Test Lanes

rj test lanes run a GPU family's Linux build under the
[rocjitsu](https://github.com/ROCm/rocm-systems/tree/develop/emulation/rocjitsu)
GPU emulator on CPU-only runners. The test binaries and scripts are the same
ones the GPU runners use: rocjitsu stands in for the kernel driver, so the tests
see an emulated GPU of that family. rj lanes supplement real-GPU testing; they
do not replace it.

How to request rj tests on a pull request (`ci:rj:gfx...` labels) is in
[CI Behavior Manipulation](ci_behavior_manipulation.md#emulated-rj-test-lanes).
This page is for maintainers: how the lanes work, and how to add an
architecture or a test component.

## How it works

1. **Selection.** `configure_multi_arch_ci.py` turns each `ci:rj:<family>` label
   into a Linux build of that family plus an entry in
   `rocjitsu_per_family_info`, independently of the family's real-hardware
   tests.
1. **Jobs.** `multi_arch_ci_linux.yml` runs a `Test <family> (rj)` job per entry,
   calling `test_artifacts.yml` with `test_platform: rocjitsu` and the family's
   CPU runner.
1. **Components.** `fetch_test_configurations.py` selects the components that
   list `"rocjitsu"` in their `platform`. Their containers get no GPU devices,
   their artifact fetch adds `--rocjitsu`, and their test script is wrapped by
   [`run_under_rocjitsu.py`](../../build_tools/github_actions/test_executable_scripts/run_under_rocjitsu.py).
1. **Sanity check.** `test_component.yml` runs
   `print_driver_gpu_info.py --rocjitsu-config` instead of the driver check. It
   fails the job if the emulator does not present a GPU of the family's target,
   or if a target in `_SHIPPING_REVISION_TARGETS` reports ASIC revision 0.
1. **Tests.** `run_under_rocjitsu.py` starts the rocjitsu launcher in daemon mode,
   so the test script and every process it starts share one emulated GPU.

### Timeouts and shards

Tests run many times slower under emulation. The family's
`rocjitsu-timeout-multiplier` (default `RJ_DEFAULT_TIMEOUT_MULTIPLIER`, 20) is
exported as `ROCM_TEST_TIMEOUT_MULTIPLIER`, which stretches per-test timeouts:
see [Test Filtering](test_filtering.md#slow-runners-rocm_test_timeout_multiplier).

Each rj job keeps the component's step timeout, so an rj job is bounded by the
same per-job limit as on a GPU. The work is split over more shards instead. A
component must set its rj shard count with a `"rocjitsu"` entry in
`total_shards_dict`; there is no derived default, because a test script that
ignores `SHARD_INDEX` and `TOTAL_SHARDS` would run its whole suite in every
shard. A starting point is the Linux shard count for the tier times the
multiplier, then measure.

### Test tiers

rj jobs run the run's test tier (`quick` on most pull requests, deeper with a
`test_filter:` label, a `test:` label, or on scheduled runs), capped by the
component's `"rocjitsu_test_types"`, which defaults to `["quick"]`. A job runs
the deepest listed tier that is no deeper than the run's; if none qualifies, no
rj job is scheduled. The family's `test_type_for_family` does not apply: it
reflects scarce hardware, not the emulator. A component that lists more than
one tier gives `total_shards_dict["rocjitsu"]` as a map from tier to shard
count, for example `{"quick": 3, "standard": 12}`. Deeper tiers usually also
need tests that only make sense on hardware (very large buffers, stress, live
tuning) excluded under emulation, ideally in the component's own test
categories.

Within a job, `run_under_rocjitsu.py` gives each batch the time left in the job,
less a reserve for each wave of batches still waiting after it. A batch that runs
out of time is stopped with its emulator and reported, and the rest still run.
An empty gtest shard exits 0, so the job also fails if its batches' gtest
summaries add up to 0 tests (a filter that matches nothing). A test script that
prints no gtest summary gets a warning instead.

### Memory and batches

Emulated device memory lives in host RAM, and a test process keeps it until it
exits. hipBLASLt's tests hold about 1 to 1.5 GB each. `"rocjitsu_batches"` runs
each rj shard as that many fresh processes (shard `k` of `T` becomes sub-shards
`k`, `k+T`, ... of `T` times the batch count), which bounds memory per process.

### Parallel batches

One emulator keeps only a few host cores busy most of the time: a hipBLASLt
batch averaged about 2 busy cores on a 32-core host, with short bursts during
large kernels. `"rocjitsu_parallel"` runs that many batches at once, each with
its own emulator, and prints each batch's output whole when it ends. Each rj job
ends with an `rj CPU use:` line giving the average busy cores, read from the
container's cgroup. For hipBLASLt on 128-core CI runners, 8 at a time kept about
95 cores busy and cut a shard's time to about a quarter. Peak memory is about the
parallel count times one batch's peak.

### Advisory by default

rj jobs are advisory: a failing rj test does not fail the run, whatever the
component's `expect_failure` says. A component opts out with
`"rocjitsu_trusted": True` once its rj results are reliable, and can then still
keep some families advisory with `expect_failure["rocjitsu"]`.

### Family filters

rj jobs are platform `rocjitsu`, so only `"rocjitsu"` keys in a component's
`include_family`, `exclude_family`, and `expect_failure` apply to them. The
`"linux"` lists do not. For example, hipBLASLt excludes `gfx1250` on Linux GPU
runners but runs in the rj gfx1250 lane.

### Retries

The Test step is not retried for rj jobs. An emulated failure is not a hardware
flake, and `run_under_rocjitsu.py` already uses the step's time budget, so a
retry would only run into the step timeout.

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
   - `rocjitsu-config`: the config file name. This makes the family rj-capable.
   - `rocjitsu-timeout-multiplier` (optional): the measured slowdown, if it
     differs much from the default.
   - `test-runs-on-rocjitsu` (optional): a CPU runner label; the default is the
     Linux `sanitizer` runner (the large-memory pool ASAN tests use). Pool
     labels usually belong in therock-ci-config.
1. **Revision constraints.** If only some revisions of the target ship, add the
   target to `_SHIPPING_REVISION_TARGETS` in
   [`print_driver_gpu_info.py`](../../build_tools/print_driver_gpu_info.py) and a
   check of its config to `amdgpu_family_matrix_test.py`, like the gfx1250 one.
1. **Add the label** `ci:rj:<family>` to
   [`configure_ci_labels.py`](../../build_tools/github_actions/configure_ci_labels.py).
   After the change merges, a maintainer with label permissions runs
   `configure_ci_labels.py --repo <OWNER/REPO> --create` for TheRock and for the
   repositories whose CI uses TheRock's workflows. In those repositories the
   label does nothing until their TheRock pin includes the family's
   `rocjitsu-config`.
1. **Test it** with a Multi-Arch CI `workflow_dispatch` that sets
   `pr_labels=ci:build:<family>,ci:rj:<family>` (`ci:build:` keeps the family's
   real-hardware tests off).

## Opting in a component

1. **List the platform.** Add `"rocjitsu"` to the component's `platform` in
   [`fetch_test_configurations.py`](../../build_tools/github_actions/fetch_test_configurations.py).
   Its test script must honor `SHARD_INDEX` and `TOTAL_SHARDS`.
1. **Shards (required).** Set a `"rocjitsu"` entry in `total_shards_dict`. Start
   from the Linux shard count for the tier times the multiplier, then adjust to
   measured times so each shard fits in the step timeout.
1. **Family filters.** Add `"rocjitsu"` entries to `include_family` or
   `exclude_family` if needed; the `"linux"` ones do not apply.
1. **Deeper tiers (optional).** To run more than `quick` under emulation, list
   the tiers in `"rocjitsu_test_types"` and give a shard count per tier. Tune
   each tier separately; see [Test tiers](#test-tiers).
1. **Batches.** If the test process grows large under emulation, set
   `"rocjitsu_batches"` so each process runs fewer tests. Measure peak memory
   locally first.
1. **Parallel batches.** Set `"rocjitsu_parallel"` so the runner's cores stay
   busy, then check the `rj CPU use:` line in a CI run. Keep the parallel count
   times one batch's peak memory well under the runner's RAM.
1. **Test it** locally and with a `workflow_dispatch` run, as above.
1. **Trust it.** Set `"rocjitsu_trusted": True` once rj results are reliable, so
   rj failures fail the run.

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
  --config gfx1250_mi455x.json --batches 40 --timeout-multiplier 20 \
  --script "python build_tools/github_actions/test_executable_scripts/test_runner.py"
```

- Memory grows with each test. Watch it on a workstation: one unbatched
  hipBLASLt shard reached 38 GB in under two minutes, and a batch of about 10
  tests peaks near 17 GB. Add `--parallel N` only if N such batches fit in RAM.
- `run_under_rocjitsu.py` and the sanity check set `HSA_ENABLE_DXG_DETECTION=0`,
  which keeps the runtime off the WSL `/dev/dxg` path. Without it, under WSL the
  tests silently run on the host's real GPU instead of the emulator.
