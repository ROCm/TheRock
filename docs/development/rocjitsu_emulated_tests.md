# Emulated (rocjitsu) Tests

Emulated tests run a component's tests against a GPU family's Linux build on
CPU-only runners, under the
[rocjitsu](https://github.com/ROCm/rocm-systems/tree/be2d0cfbda5a85ec0d914ab7075e3430aa836d27/emulation/rocjitsu)
GPU emulator. The test binaries and scripts are the same ones the GPU runners
use: rocjitsu stands in for the kernel driver, so the tests see an emulated GPU of
that family. Emulated tests supplement real-GPU testing; they do not replace it.

## Requesting emulated tests

An emulated architecture is requested just like a real one, with an architecture
label: `ci:rocjitsu:gfx125x` builds gfx125x for Linux and runs its emulated test
entries on CPU runners. It combines with the other architecture labels, and it
does not change the family's real-hardware tests. See
[Build/Test-specific labels](ci_behavior_manipulation.md#buildtest-specific-architecture-labels).

Emulated jobs are on request only, and advisory: a failing emulated test does not
fail the run.

## How an emulated job runs

An emulated test entry runs its test script through
[`run_under_rocjitsu.py`](../../build_tools/github_actions/test_executable_scripts/run_under_rocjitsu.py),
using the emulator from the `rocjitsu` artifact:

1. **Sanity check.** It first checks that the emulator presents a GPU of the
   job's target (`AMDGPU_TARGETS`), and that a target in
   `SHIPPING_REVISION_TARGETS` (in
   [`rocjitsu_helpers.py`](../../build_tools/_therock_utils/rocjitsu_helpers.py))
   reports a nonzero ASIC revision, the revision that ships.
1. **Batches.** Emulated device memory lives in host RAM, and a test process
   keeps it until it exits; hipBLASLt's tests hold about 1 to 1.5 GB each.
   `--batches N` runs the job's shard as N sub-shards, each with a fresh emulator
   and test process, which bounds memory per process.
1. **Parallel.** One emulator keeps only a few host cores busy, so `--parallel N`
   runs up to N batches at once, each with its own emulator, capped at one per 12
   host cores. Each job ends with a `rocjitsu CPU use:` line giving the average
   busy cores.
1. **Time budget.** `--time-budget-minutes` bounds all batches together, a few
   minutes under the step timeout. A batch that runs out of time is stopped with
   its emulator and reported, and the rest still run.
1. **Results.** Each batch's output is printed whole when it ends. An empty gtest
   shard exits 0, so the job fails if the batches' gtest JSON reports add up to 0
   tests.

Tests run several times slower under emulation. The wrapper exports
`ROCM_TEST_TIMEOUT_MULTIPLIER` (default 5), which stretches test timeouts (see
[Test Filtering](test_filtering.md#slow-runners-rocm_test_timeout_multiplier)),
and `ROCM_TEST_EMULATION=1`, so tests and test runners can leave out
hardware-only tests.

## Adding a test entry

Add an entry to `test_matrix` in
[`fetch_test_configurations.py`](../../build_tools/github_actions/fetch_test_configurations.py),
named `<component>-rocjitsu`. `hipblaslt-rocjitsu` is the example:

- `"rocjitsu": True`, so the entry runs only for families with a
  `ci:rocjitsu:<family>` label, and keeps its shards on the quick tier.
- `"linux_cpu_runner": True`, and a `"cpu_runner_pool"` with enough cores and
  memory (`"default"` for hipBLASLt).
- `"base_project"`: the component, so its `test:` label and its changes select
  the entry.
- `"include_family"` for the families its emulator config covers,
  `"skip_build_variant"` for ASAN, and `"expect_failure"` while it is advisory.
- A test script that runs the component's usual one under `run_under_rocjitsu.py`
  with the family's emulator config. The script must honor `SHARD_INDEX` and
  `TOTAL_SHARDS`. Size `--batches` from the peak memory per test process,
  `--parallel` from the runner's memory, and `"total_shards_dict"` and
  `"timeout_minutes"` from measured times.

## Adding an architecture

1. Find a rocjitsu config that emulates the family's GPU, in
   `emulation/rocjitsu/configs/` in rocm-systems. Check it locally (see
   [Running locally](#running-locally)) and time a component's tests.
1. Set `"rocjitsu_enabled": True` in the family's `linux` entry in
   [`amdgpu_family_matrix.py`](../../build_tools/github_actions/amdgpu_family_matrix.py),
   and add its `ci:rocjitsu:<family>` label to `CI_LABEL_REQUIRED_ARTIFACTS`
   there and to
   [`configure_ci_labels.py`](../../build_tools/github_actions/configure_ci_labels.py).
   After the change merges, a maintainer runs
   `configure_ci_labels.py --repo <OWNER/REPO> --create` to create the label.
1. If only some revisions of the target ship, add it to
   `SHIPPING_REVISION_TARGETS`.
1. Add or extend test entries for the family, as above.

## Running locally

```bash
python build_tools/install_rocm_from_artifacts.py \
  --amdgpu-family gfx125X-dcgpu --amdgpu-targets gfx1250 \
  --run-id <CI run ID> --output-dir build --rocjitsu --blas --tests

export THEROCK_BIN_DIR=build/bin AMDGPU_TARGETS=gfx1250
SHARD_INDEX=1 TOTAL_SHARDS=10 TEST_COMPONENT=hipblaslt TEST_TYPE=quick \
python build_tools/github_actions/test_executable_scripts/run_under_rocjitsu.py \
  --config gfx1250_mi455x.json --batches 40 \
  --script "python build_tools/github_actions/test_executable_scripts/test_runner.py"
```

Memory grows with each test: one unbatched hipBLASLt shard reached 38 GB in under
two minutes, and a batch of about 10 tests peaks near 17 GB. Add `--parallel N`
only if N such batches fit in RAM. The wrapper sets `HSA_ENABLE_DXG_DETECTION=0`,
which keeps the runtime off the WSL `/dev/dxg` path: without it, under WSL, tests
silently run on the host's real GPU instead of the emulator.
