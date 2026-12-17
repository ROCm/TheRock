# Emulated (rocjitsu) Tests

Emulated tests run a component's tests against a GPU family's Linux build on
CPU-only runners, under the
[rocjitsu](https://github.com/ROCm/rocm-systems/tree/be2d0cfbda5a85ec0d914ab7075e3430aa836d27/emulation/rocjitsu)
GPU emulator. The test binaries and scripts are the same ones the GPU runners
use: rocjitsu stands in for the kernel driver, so the tests see an emulated GPU of
that family. Emulated tests supplement real-GPU testing; they do not replace it.

## Requesting emulated tests

Add `ci:run-rocjitsu` to a PR. It emulates the default emulated families (gfx125x
today) and any emulatable family the PR names with an architecture label, such as
`ci:build:gfx103x`, alongside the usual CI. It does not change the real-hardware
tests. See
[Emulated tests (rocjitsu)](ci_behavior_manipulation.md#emulated-tests-rocjitsu).

A quick run schedules each component's quick set. A standard or higher run, such
as a rocm-libraries pull request, also schedules the standard set
(`<component>-rocjitsu-standard`), which has many more shards. Scheduled runs that
also test gfx125X hardware (nightly) lower the family to quick before the test
configuration is computed, so they get the quick set only.

Emulated jobs are on request only, and advisory: a failing emulated test does not
fail the run.

## How an emulated job runs

An emulated test entry runs its test script through
[`rocjitsu_runner.py`](../../build_tools/github_actions/test_executable_scripts/rocjitsu_runner.py),
using the emulator from the `rocjitsu` artifact:

```mermaid
flowchart LR
    A["1. Sanity check<br/>emulated GPU is the job's target"] --> Q["2. Run the tests<br/>the shard's N batches<br/>(--batches N) wait in a queue"]
    Q --> S1["slot 1<br/>fresh emulator per batch"]
    Q --> S2["slot 2<br/>fresh emulator per batch"]
    Q --> SP["slot P<br/>fresh emulator per batch"]
    S1 --> C["3. Report results<br/>count passed tests from<br/>gtest's JSON reports"]
    S2 --> C
    SP --> C
```

1. **Sanity check.** It checks that the emulator presents a GPU of the job's target
   (`AMDGPU_TARGETS`), and that a target in `SHIPPING_REVISION_TARGETS` reports a
   nonzero ASIC revision, the revision that ships.
1. **Run the tests.** It runs the job's test script on the emulated GPU:
   - **Batches** (`--batches N`). Emulated device memory lives in host RAM, and a
     test process keeps it until it exits; hipBLASLt's tests hold about 1 to
     1.5 GB each. The job's shard runs as N sub-shards, each with a fresh emulator
     and test process, which bounds memory per process.
   - **Parallel** (`--parallel P`). One emulator keeps only a few host cores busy,
     so P slots run batches at once, each with its own emulator. When a slot's
     batch ends, it takes the next waiting batch. P is capped at one slot per 12
     host cores.
   - **Time budget** (`--time-budget-minutes`). It bounds all batches together, a
     few minutes under the step timeout. A batch that runs out of time is stopped
     with its emulator and reported, and the rest still run.
   - **Timeouts and test selection.** Tests run several times slower under
     emulation, so the runner exports `ROCM_TEST_TIMEOUT_MULTIPLIER` (default 5),
     which stretches test timeouts (see
     [Test Filtering](test_filtering.md#slow-runners-rocm_test_timeout_multiplier)).
     It also exports `ROCM_TEST_EMULATION=1`, so tests and test runners can leave
     out hardware-only tests.
1. **Report results.** Each batch's output is printed whole when it ends. The job
   counts the tests that passed from gtest's JSON reports, and fails if no batch
   wrote a report or no test passed: an empty or fully skipped gtest shard exits 0.
   It ends with a `rocjitsu CPU use:` line giving the average busy cores.

## Adding a test entry

Add an entry to `test_matrix` in
[`fetch_test_configurations.py`](../../build_tools/github_actions/fetch_test_configurations.py),
named `<component>-rocjitsu`. `hipblaslt-rocjitsu` is the example:

- `"rocjitsu": True`, so the entry runs only for the families `ci:run-rocjitsu`
  emulates, and keeps its shards on the quick tier. A standard-set entry,
  `<component>-rocjitsu-standard`, also sets
  `"test_types": ["standard", "comprehensive", "full"]`. For emulated entries
  that list is checked against the run's own test type, not the family's
  `test_type_for_family` (gfx125X forces quick for its hardware runners), so a
  standard run, such as a rocm-libraries pull request, schedules it.
- `"linux_cpu_runner": True`, and a `"cpu_runner_pool"` with enough cores and
  memory (`"default"` for hipBLASLt).
- `"base_project"`: the component, so its `test:` label and its changes select
  the entry.
- `"include_family"` for the families its emulator config covers,
  `"skip_build_variant"` for ASAN, and `"expect_failure"` while it is advisory.
- A test script that runs the component's usual one under `rocjitsu_runner.py`
  with the family's emulator config. The script must honor `SHARD_INDEX` and
  `TOTAL_SHARDS`. Size `--batches` from the peak memory per test process,
  `--parallel` from the runner's memory, and `"total_shards_dict"` and
  `"timeout_minutes"` from measured times. A component with its own launcher
  runs that instead: `tensilelite-rocjitsu-standard` runs TensileLite's pytest under its
  `run_rocjitsu.py`, which gives each xdist worker its own emulator.

## Adding an architecture

1. Find a rocjitsu config that emulates the family's GPU, in
   `emulation/rocjitsu/configs/` in rocm-systems. Check it locally (see
   [Running locally](#running-locally)) and time a component's tests.
1. Set `"rocjitsu_enabled": True` in the family's `linux` entry in
   [`amdgpu_family_matrix.py`](../../build_tools/github_actions/amdgpu_family_matrix.py).
   `ci:run-rocjitsu` then emulates it whenever a PR names it with an
   architecture label. Add `"rocjitsu_default": True` too to emulate it
   whenever the label is set. No new labels are needed.
1. If only some revisions of the target ship, add it to
   `SHIPPING_REVISION_TARGETS`.
1. Add or extend test entries for the family, as above.

### A GPU with no hardware in CI

rocjitsu can emulate GPUs that CI has no runners for, including ones that may
never exist as hardware. Such a GPU still needs everything a CI family needs
except runners:

1. TheRock builds for it: a `therock_add_amdgpu_target(...)` line in
   [`cmake/therock_amdgpu_targets.cmake`](../../cmake/therock_amdgpu_targets.cmake),
   with compiler and library support for the target.
1. A family entry in `amdgpu_family_matrix.py` with its family name,
   `fetch-gfx-targets`, build variants and build triggers, `rocjitsu_enabled`,
   and no `test-runs-on`.
1. Its architecture labels in `configure_ci_labels.py` (`ci:gfx...`,
   `ci:build:gfx...`), like any family. `ci:build:<family>` + `ci:run-rocjitsu`
   then builds it and runs its emulated tests.
1. A rocjitsu config for it, in `emulation/rocjitsu/configs/` in rocm-systems.
1. Test entries that use that config. Each emulated entry names its emulator
   config and families (`hipblaslt-rocjitsu` is gfx1250 only), so a new GPU
   needs its own entries for now.

## Running locally

The machine needs no GPU and no GPU driver: any Linux x86-64 host with Python 3
and enough RAM (see the note on memory below). CI runs emulated jobs in the same
container image as other CPU test jobs, `ghcr.io/rocm/no_rocm_image_ubuntu24_04`,
which works locally too:

```bash
docker run --rm -it -v "$PWD:/therock" -w /therock \
  ghcr.io/rocm/no_rocm_image_ubuntu24_04 bash
```

Install the artifacts from any Multi-Arch CI run that built the family. The run
ID is the number at the end of the run's URL, for example `48867014380` in
`https://github.com/ROCm/TheRock/actions/runs/48867014380`. See also
[Running tests against existing artifacts](ci_behavior_manipulation.md#running-tests-against-existing-artifacts-test_artifactsyml).

```bash
python build_tools/install_rocm_from_artifacts.py \
  --amdgpu-family gfx125X-dcgpu --amdgpu-targets gfx1250 \
  --run-id 48867014380 --output-dir build --rocjitsu --blas --tests
```

Then run a shard. `--config` names an emulator config in the rocjitsu artifact,
installed at `build/share/rocjitsu/configs`; it decides which GPU is emulated
(`gfx1250_mi455x.json` emulates gfx1250). A path to a config file works too.

```bash
export THEROCK_BIN_DIR=build/bin AMDGPU_TARGETS=gfx1250
SHARD_INDEX=1 TOTAL_SHARDS=10 TEST_COMPONENT=hipblaslt TEST_TYPE=quick \
python build_tools/github_actions/test_executable_scripts/rocjitsu_runner.py \
  --config gfx1250_mi455x.json --batches 40 \
  --script "python build_tools/github_actions/test_executable_scripts/test_runner.py"
```

Memory grows with each test: one unbatched hipBLASLt shard reached 38 GB in under
two minutes, and a batch of about 10 tests peaks near 17 GB. Add `--parallel N`
only if N such batches fit in RAM. The runner sets `HSA_ENABLE_DXG_DETECTION=0`,
which keeps the runtime off the WSL `/dev/dxg` path: without it, under WSL, tests
silently run on the host's real GPU instead of the emulator.
