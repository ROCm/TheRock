---
author: Madhan Kumar (mparamas-amd)
created: 2026-12-10
modified: 2026-12-10
status: draft
---

# Shift-Left System Tests From rocm-tests Into TheRock CI

## Summary

This RFC proposes running a selected subset of the system tests in
[rocm-tests][rocm-tests] at the TheRock CI stages that come before nightly
publication, starting with the submodule-bump gate. At present, the rocm-tests nightly
run is triggered after [rockrel][rockrel] has published the nightly artifacts.
The tests stay in rocm-tests; this integration moves only the point at which a
subset of them runs.

The integration reuses TheRock's existing CI and test infrastructure instead of adding
a new one:

- Tiers are the `quick`, `standard`, `comprehensive`, and `full` filters from
  [test filtering][test-filtering], selected by TheRock's `TEST_TYPE`.
- The suite is configured in [`fetch_test_configurations.py`][fetch-test-config],
  following [adding tests][adding-tests], in a separate system-test matrix that
  sits beside the component `test_matrix`. Its entries run rocm-tests' own
  pytest command; TheRock's runner scripts, including `pytest_runner.py`, and
  the component test jobs are not changed.
- rocm-tests tests declare the TheRock components they exercise with a
  `components` marker that uses TheRock's component names (the consumer graph
  keys). Selecting by component is then a match on names TheRock already uses.
- System tests are targeted at designated GPU families and profiles, keeping the
  GPU budget in mind. They run only on the designated families (initially gfx942
  and gfx950), in `single`, `multi-gpu`, and `baremetal` profiles, rather than on
  every family a stage builds.

The implementation order is set out in [Milestones](#milestones). Phase 1 is
opt-in by pull request label. A label such as `system-test:standard`
on a TheRock submodule-bump pull request runs the `standard` tier in parallel
with the existing tests. Every rocm-tests job is non-gating and in monitor mode
to start with. Whether any stage becomes a required check is decided from the
data it produces.

## Motivation and scope

rocm-tests validates the installed ROCm stack the way users run it, across the
runtime, compiler, math and communication libraries, system tools, and
frameworks. TheRock's component tests answer whether each component passes its
own tests; rocm-tests answers whether the components work together. The two are
complementary.

rocm-tests runs once a day, on the latest published nightly. By then a nightly
contains several submodule bumps from `rocm-libraries` and `rocm-systems` plus a
compiler bump, so a system-level result applies to a large batch of changes.
Running part of the suite at the submodule-bump gate gives a result for a single
bump, before it merges into TheRock `main`.

Goals:

1. Run rocm-tests tiers at selected TheRock CI stages, against the artifacts
   those stages build.
1. Reuse TheRock's tiers, test matrix, change-based selection, and advisory
   mechanism.
1. Make the move from monitor to required an explicit, data-based decision for
   each stage.
1. Avoid blocking pull requests on failures their authors cannot fix in the same
   change.
1. Run on a designated set of GPU platforms, including multi-GPU and bare-metal
   hosts, from the same CI trigger, without changing the component test jobs.

In scope:

- TheRock CI stages: submodule-bump pull requests, post-commit on `main`, and
  direct pull requests.
- rockrel nightly and prerelease runs.
- Dev CI in `rocm-libraries` and `rocm-systems`, which calls TheRock's reusable
  workflows.
- Linux first.

Out of scope:

- Moving or copying rocm-tests code into `TheRock`, `rocm-libraries`, or
  `rocm-systems`.
- Changing TheRock's existing component tests or tier definitions.
- Retiring rocm-tests' own post-nightly run, which stays as the backstop.
- Windows, which can follow once Linux is stable.

This RFC follows the [contributing guidance][contributing-issues] to signal
intent early. A tracking issue will be linked from the pull request that adds
this RFC.

## Shift-left rocm-tests to TheRock CI

### Where the tests run

Blue, orange, and purple nodes are existing stages and the `TEST_TYPE` TheRock
already selects for them. Green nodes are where rocm-tests is enabled, each
running in parallel with its stage on the artifacts that stage built. The dark
green node is Phase 1. The grey node is the existing post-nightly run, which is
unchanged. Every green node starts in monitor mode with a selected set of
priority tests and is assessed for gating afterwards. Each stage is one run: it
builds once, runs the component tests for every built GPU family, and runs
rocm-tests only for the designated GPU families
([Designated GPU families and profiles](#designated-gpu-families-and-profiles)).

```mermaid
flowchart TD
    classDef dev fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef rock fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    classDef rel fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef sl fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef first fill:#86efac,stroke:#15803d,color:#14532d,stroke-width:5px
    classDef today fill:#f3f4f6,stroke:#6b7280,color:#374151,stroke-dasharray:5 4

    subgraph DEV["Dev CI: rocm-libraries / rocm-systems"]
        D1["Pull request and merge to develop<br/>TheRock reusable workflows<br/>TEST_TYPE: standard"]:::dev
    end

    subgraph ROCK["TheRock CI"]
        B1["Submodule-bump pull request<br/>opened by bump_submodules.yml<br/>TEST_TYPE: standard"]:::rock
        P1["Direct pull request<br/>TEST_TYPE: quick"]:::rock
        B2["Push to main, post-commit<br/>TEST_TYPE: quick, or standard<br/>when submodules change"]:::rock
    end

    subgraph REL["rockrel"]
        R1["Nightly build and tests<br/>TEST_TYPE: comprehensive"]:::rel
        R2["Publish nightly"]:::rel
        R3["Prerelease candidate<br/>TEST_TYPE: full"]:::rel
    end

    D1 --> B1 --> B2 --> R1 --> R2 --> R3
    P1 --> B2

    S1["rocm-tests [standard], Opt-in<br/>Milestone: Phase 1, monitor, then decide"]:::first
    S2["rocm-tests [same as TEST_TYPE]<br/>Milestone: Phase 2, baseline for new failures"]:::sl
    S3["rocm-tests [quick], Opt-in<br/>Milestone: Phase 3"]:::sl
    S4["rocm-tests [quick], Opt-in<br/>Milestone: Phase 3"]:::sl
    S5["rocm-tests [comprehensive]<br/>Milestone: Phase 2, monitor then decide to gate nightly artifacts"]:::sl
    S6["rocm-tests [full]<br/>Milestone: Phase 4"]:::sl
    T0["rocm-tests post-nightly run<br/>exists today, unchanged"]:::today

    B1 -. parallel .-> S1
    B2 -. parallel .-> S2
    P1 -. parallel .-> S3
    D1 -. parallel .-> S4
    R1 -. parallel .-> S5
    R3 -. parallel .-> S6
    R2 --> T0
```

| Stage                                | Workflow                                                        | TheRock `TEST_TYPE`   | rocm-tests tier                                | Milestone | Initial mode                                   |
| ------------------------------------ | --------------------------------------------------------------- | --------------------- | ---------------------------------------------- | --------- | ---------------------------------------------- |
| TheRock submodule-bump pull request  | `multi_arch_ci.yml`, `submodule_bump` trigger                   | `standard`            | `standard`, opt-in with `system-test:standard` | Phase 1   | monitor, then decide                           |
| TheRock post-commit (push to `main`) | `multi_arch_ci.yml` on `push`                                   | `quick` or `standard` | same as `TEST_TYPE`                            | Phase 2   | monitor, baseline for new failures             |
| TheRock direct pull request          | `multi_arch_ci.yml` on `pull_request`                           | `quick`               | `quick`, opt-in with `system-test:quick`       | Phase 3   | monitor                                        |
| Dev CI pull request and post-commit  | `therock-multi-arch-ci.yml` in `rocm-libraries`, `rocm-systems` | `standard`            | `quick`, opt-in with `system-test:quick`       | Phase 3   | monitor                                        |
| rockrel nightly                      | rockrel `multi_arch_release.yml`, `release_type=nightly`        | `comprehensive`       | `comprehensive`                                | Phase 2   | monitor, then decide to gate nightly artifacts |
| rockrel prerelease                   | rockrel `multi_arch_release.yml`, `release_type=prerelease`     | `full`                | `full`                                         | Phase 4   | monitor, then release signal                   |

The rocm-tests tier follows TheRock's `TEST_TYPE`, so no separate tier logic is
introduced.

#### Phase 1: pull request label opt-in, non-gating

Phase 1 starts with opt-in by pull request label, not with automatic runs:

- A pull request labeled `system-test:<tier>` (`system-test:quick`,
  `system-test:standard`, and so on) runs that rocm-tests tier. A pull request
  without the label does not run rocm-tests. The label follows the existing
  convention in [CI behavior manipulation][ci-behavior] (`test_filter:...`,
  `test:...`) and is independent of them: `test_filter:` selects the tier of
  TheRock's component tests, and `system-test:` selects the rocm-tests tier.
- The label can be added by an author or gardener, or by the bump automation on
  bot-opened bump pull requests. As with any label, adding it to an open pull
  request restarts the CI run.
- Every rocm-tests job is non-gating and in monitor mode: it runs in parallel,
  reports results in the job summary, and cannot fail the run
  (`expect_failure`).

Opt-in keeps GPU load proportional to demand, leaves other contributors' pull
request experience unchanged, and lets the data build up before any gating
decision.

Submodule bumps come first because that is where changes from many upstream pull
requests first meet each other and the rest of the stack. Bump pull
requests are also opened by automation rather than by an individual
contributor, and gardeners ([RFC0002][rfc0002]) already respond to breakages,
so an early failure does not block a contributor's own change.

### Controls

Three settings steer a rocm-tests run. They are read where TheRock already reads
`TEST_TYPE`, and they have no effect on the component tests.

| Setting                         | Pull request label                | Manual or scheduled run input | Meaning                                                                        |
| ------------------------------- | --------------------------------- | ----------------------------- | ------------------------------------------------------------------------------ |
| Tier (required to run)          | `system-test:<tier>`              | `system_test_tier`            | `quick`, `standard`, `comprehensive`, or `full`                                |
| Test filter (optional)          | `system-test-filter:<expression>` | `system_test_filter`          | pytest `-k` expression that narrows the tier, for example `rccl and allreduce` |
| Profiles (optional, repeatable) | `system-test-profile:<profile>`   | `system_test_profiles`        | `single`, `multi-gpu`, `baremetal`, or `all`                                   |

- The tier is required. With no tier there is no rocm-tests job. The default
  profiles are `single` and `multi-gpu`, and the default filter is empty.
- One tier label and one filter label are allowed per pull request. The
  configure step fails on an invalid tier or on a filter that uses characters
  outside letters, digits, spaces, `_ . : [ ] ( ) -`, and the words `and`, `or`,
  and `not`.
- A manual `multi_arch_ci.yml` run takes the same labels in its existing
  `pr_labels` input, which also suits a filter longer than the 50 characters
  GitHub allows in a label name. Filters cannot contain commas, because that
  input is comma-separated. The rockrel dispatch takes the three inputs
  directly ([Nightly and prerelease runs](#nightly-and-prerelease-runs)).

### Designated GPU families and profiles

rocm-tests runs only on designated GPU families, initially gfx942 and gfx950,
whatever set of families the run builds and tests components on. If a labeled
run builds no designated family, the job summary says so and no rocm-tests job
runs.

Within a designated family, rocm-tests tests are split into three profiles
selected by markers, so one run can cover all of them:

| Profile     | Tests selected                           | Where it runs                      |
| ----------- | ---------------------------------------- | ---------------------------------- |
| `single`    | Single-GPU tests                         | In the test container              |
| `multi-gpu` | Tests that need more than one GPU        | In the test container              |
| `baremetal` | Tests marked `baremetal` (host-specific) | Directly on the host, no container |

[Runner selection](#runner-selection) describes which runners each profile uses.

### Workflow

```mermaid
flowchart TD
    A["Trigger<br/>PR with labels, or rockrel cron / dispatch"] --> B["configure_multi_arch_ci.py<br/>existing: TEST_TYPE, GPU families<br/>new: system_test_tier, filter, profiles"]
    B --> C["Build artifacts once<br/>unchanged"]
    C --> D["test_artifacts.yml<br/>one call per built GPU family<br/>same artifact_run_id"]
    D --> E["Component tests<br/>unchanged, every built family"]
    D --> F{"system_test_tier set and<br/>family is designated?"}
    F -- no --> G["No rocm-tests job"]
    F -- yes --> H["test_system.yml, one job per profile"]
    H --> H1["single<br/>container, common pool"]
    H --> H2["multi-gpu<br/>container, multi-GPU pool"]
    H --> H3["baremetal<br/>host, designated hosts"]
```

Steps for a labeled pull request:

1. The existing `multi_arch_ci.yml` run starts on `labeled`, `opened`, or
   `synchronize`. `configure_multi_arch_ci.py` reads the labels and computes
   `TEST_TYPE` as today. It also computes `system_test_tier`,
   `system_test_filter`, and `system_test_profiles`.
1. The build runs once, for the requested GPU families.
1. `test_artifacts.yml` is called once per built family, as today, and the
   component jobs run for every family, as today.
1. In the same call, a separate `test_system` job is added. Its matrix is empty
   unless a tier is set and the family is designated.
1. Each profile in the matrix runs `test_system.yml` on its own runner, against
   the same `artifact_run_id` as the component tests.

For example, a pull request that builds gfx942, gfx950, gfx1100, and gfx120X and
carries `system-test:standard` and `system-test-filter:rccl`:

| Family  | Component tests | rocm-tests                                           |
| ------- | --------------- | ---------------------------------------------------- |
| gfx942  | Yes             | `single` and `multi-gpu`, tier `standard`, `-k rccl` |
| gfx950  | Yes             | `single` and `multi-gpu`, tier `standard`, `-k rccl` |
| gfx1100 | Yes             | None, not a designated family                        |
| gfx120X | Yes             | None, not a designated family                        |

#### Component jobs stay unchanged

- `test_components`, `test_component.yml`, `test_matrix`, and the component
  runner selection are not edited.
- The new workflow inputs default to empty. With empty inputs the new job's
  matrix is empty and the job is skipped, so a run without a request is
  identical to a run today.
- `test_system` depends on the configure and sanity-check jobs only, not on
  component results, and it starts as non-gating (`expect_failure`).
- System jobs never change a component job's runner choice.

### Integration steps

The integration follows the steps in [adding tests][adding-tests], with test
selection done by markers inside rocm-tests rather than by a TheRock-side runner:

1. **Markers and options in rocm-tests.** rocm-tests adds a `tier` marker that
   uses TheRock's tier names (`quick`, `standard`, `comprehensive`, `full`), with
   a `--tier` option that selects cumulatively as [test filtering][test-filtering]
   requires. It also adds a `components` marker with a `--components` option, as
   described in [Component markers](#component-markers), and a `baremetal` marker
   for tests that need a bare-metal host. They are validated by rocm-tests'
   existing marker linter, and tests keep their current hardware, schedule, and
   duration markers.
1. **System-test matrix in TheRock.** Add a `system_test_matrix` to
   [`fetch_test_configurations.py`][fetch-test-config], separate from
   `test_matrix`, with one entry per profile
   ([Configuration](#configuration)), and optional runner keys per GPU family
   ([Runner selection](#runner-selection)). No existing runner script or
   `test_matrix` entry changes.
1. **Execution.** `test_artifacts.yml` gains the three settings as inputs that
   default to empty, and a `test_system` job that calls a new `test_system.yml`,
   modelled on `test_component.yml`. The job keeps per-family runners, artifact
   installation, the single retry, and the
   [reproduction steps][test-reproduction] used for other components, and it
   uses the same build artifacts as the component tests
   ([Workflow](#workflow)).
1. **Advisory first.** Every entry starts with `expect_failure` set for all
   designated families. The job is scheduled and reports results, but cannot
   fail the run. Making it required for a family means removing that family
   from `expect_failure`.

### Configuration

A `system_test_matrix` in `fetch_test_configurations.py` holds one entry per
profile. Its fields match the existing `test_matrix` fields where one exists.

| Field                 | Meaning                                                                  |
| --------------------- | ------------------------------------------------------------------------ |
| `profile`             | `single`, `multi-gpu`, or `baremetal`                                    |
| `include_family`      | Designated families, matched as for components                           |
| `test_types`          | Tiers the profile runs at                                                |
| `marker_expr`         | pytest `-m` expression that selects the profile's tests                  |
| `multi_gpu_pool`      | `2gpu` or the default 8-GPU pool, as for components                      |
| `run_on_host`         | Run without a container (bare metal only)                                |
| `fetch_artifact_args` | Artifacts installed for this profile                                     |
| `setup_script`        | Optional host-specific script that runs before the tests on this profile |
| `timeout_minutes`     | Per-tier step timeout                                                    |
| `expect_failure`      | Families where the job is advisory                                       |

The entries below are illustrative. Names and values are set when the matrix is
implemented.

```python
_DESIGNATED = {"linux": ["gfx94X-dcgpu", "gfx950-dcgpu"]}

system_test_matrix = {
    "rocm-tests-single-gpu": {
        "profile": "single",
        "platform": ["linux"],
        "include_family": _DESIGNATED,
        "marker_expr": "hw.gpu and not baremetal",
        "fetch_artifact_args": "--tests --blas --rccl --prim --solver",
        "timeout_minutes": {"quick": 20, "standard": 45, "comprehensive": 270},
        "expect_failure": _DESIGNATED,
    },
    "rocm-tests-multi-gpu": {
        "profile": "multi-gpu",
        "platform": ["linux"],
        "include_family": _DESIGNATED,
        "multi_gpu": _DESIGNATED,
        "multi_gpu_pool": "2gpu",
        "marker_expr": "hw.multi_gpu and not baremetal",
        "test_types": ["standard", "comprehensive", "full"],
        "fetch_artifact_args": "--tests --rccl --prim",
        "timeout_minutes": {"standard": 60, "comprehensive": 270},
        "expect_failure": _DESIGNATED,
    },
    "rocm-tests-baremetal": {
        "profile": "baremetal",
        "platform": ["linux"],
        "include_family": {"linux": ["gfx94X-dcgpu"]},
        "run_on_host": True,
        "marker_expr": "baremetal",
        "test_types": ["comprehensive", "full"],
        "fetch_artifact_args": "--tests --rccl --debug-tools",
        "timeout_minutes": {"comprehensive": 270},
        "expect_failure": {"linux": ["gfx94X-dcgpu"]},
    },
}
```

For each run, the configure step selects entries in this order:

1. Drop profiles that are not in `system_test_profiles`.
1. Drop entries whose `test_types` does not contain the tier, or whose
   `include_family` does not match the family.
1. Assign a runner ([Runner selection](#runner-selection)). An entry with no
   runner is skipped, and the skip is logged.

### Runner selection

Three optional per-family keys are added to `amdgpu_family_matrix.py` and to the
`therock-ci-config` overlay. Each is a list of `{"label", "count"}` entries, the
format `select_weighted_label` already reads.

| Key                                    | Used by                       |
| -------------------------------------- | ----------------------------- |
| `system-test-runs-on-labels`           | `single`, designated hosts    |
| `system-test-runs-on-multi-gpu-labels` | `multi-gpu`, designated hosts |
| `system-test-runs-on-baremetal-labels` | `baremetal`, required         |

| Profile     | Pull request, push, or manual run                        | Nightly or prerelease                                     |
| ----------- | -------------------------------------------------------- | --------------------------------------------------------- |
| `single`    | Common family pool (OSSCI and Crusoe), in container      | Designated hosts if configured, otherwise the common pool |
| `multi-gpu` | Common multi-GPU pool for `multi_gpu_pool`, in container | Designated hosts if configured, otherwise the common pool |
| `baremetal` | Designated bare-metal hosts, on the host                 | Designated bare-metal hosts, on the host                  |

- `single` and `multi-gpu` jobs use the runner behavior TheRock applies to
  component tests today: Crusoe container options, whole-node mapping, and the
  excluded-label list all apply.
- A `baremetal` job never falls back to the common pool, because its tests
  cannot run there. For a family with no bare-metal host, it is skipped.
- The `baremetal` profile is dropped for pull requests from forks, because it
  would run untrusted code on a persistent host. It runs for same-repository
  pull requests, pushes, manual runs, nightly, and prerelease.

### Installation and test execution

`test_system.yml` installs ROCm with the existing `setup_test_environment`
action, using the profile's `fetch_artifact_args` and the shared
`artifact_run_id`. Artifacts go to the job workspace, not `/opt/rocm`, so a
bare-metal job does not change the host's ROCm install. A profile can name a
`setup_script`, which runs after the install and before the tests. For
`baremetal` it checks the driver version and required kernel modules, and a
non-zero exit fails the job before any test runs.

Each bare-metal host is a self-hosted runner with its own label, and a new host
is validated with a `test_artifacts.yml` dispatch before it enters the pool, as
in the [machine bring-up guide][machine-bring-up].

The test step checks out rocm-tests and runs its own pytest command with `--tier`,
the profile's `-m` expression, the GPU architecture, and the path of the installed artifacts.
It adds `-k` only when a filter is set, and `--components` only where narrowing
is enabled. The filter reaches pytest through an environment variable and a quoted
array argument, never through string substitution in the script. If the filter
selects no tests in a profile, pytest exits with code 5, which the job reports
as a notice instead of a failure.

### Nightly and prerelease runs

A scheduled rockrel run has no labels, so the three settings come from defaults
and can be overridden:

- **Defaults.** The nightly runs `comprehensive` with all profiles and no
  filter. The prerelease runs `full` with all profiles and no filter.
- **Override.** The rockrel `multi_arch_release.yml` dispatch gains
  `system_test_tier`, `system_test_filter`, and `system_test_profiles` inputs.
  For the scheduled run, a rockrel repository variable,
  `SYSTEM_TEST_NIGHTLY_TIER`, replaces the default tier without a code change,
  and the value `off` disables rocm-tests on the nightly.
- **Flow.** TheRock's release workflow passes the settings through
  `multi_arch_release_linux.yml` into the existing per-family `test_artifacts.yml`
  dispatch. The routing is then the same as for a pull request: only designated
  families get rocm-tests jobs, and each profile uses the runner in the
  [Runner selection](#runner-selection) table.
- **Input limit.** `test_artifacts.yml` has 17 `workflow_dispatch` inputs today.
  The three new inputs make 20, under GitHub's limit of 25.

### Component markers

Each rocm-tests test names the components it exercises with a `components`
marker, using the names TheRock already uses: the keys of
[`therock_consumer_graph.json`][consumer-graph], which are also the names used by
`test_labels`, `changed_projects`, and the `test_matrix` job names.

```python
@pytest.mark.tier.standard
@pytest.mark.components("rccl", "hip-clr")
def test_allreduce_two_gpus(target_executor):
    pass
```

- **Selection.** `--components rccl,hipblaslt` runs the tests whose components
  overlap the list, plus tests with no `components` marker, which are
  stack-wide (for example installation sanity). `--components` is optional; when
  it is absent, the whole tier runs.
- **Same graph, no new methodology.** TheRock's
  [`determine_rocm_test_dependencies.py`][determine-deps] and
  [`test_policies.toml`][test-policies] ([RFC0013][rfc0013]) decide which
  components a change affects, including downstream consumers. rocm-tests only
  matches the resulting names.
- **Kept honest.** rocm-tests' marker linter rejects a `components` name that is
  not a key in the committed consumer graph at the pinned TheRock revision.
- **Declared intent, not full dependency.** A system test often exercises more
  components than it names. How far to rely on the marker for narrowing is an
  [open question](#open-questions).

### Changes

| Repository | File                                      | Change                                                                                     |
| ---------- | ----------------------------------------- | ------------------------------------------------------------------------------------------ |
| TheRock    | `configure_multi_arch_ci.py`              | Parse and validate the three settings; compute tier, filter, and profiles                  |
| TheRock    | `setup_multi_arch.yml`                    | Expose the three values next to `test_type`                                                |
| TheRock    | `multi_arch_ci_linux.yml`                 | Pass the three values to `test_artifacts.yml`                                              |
| TheRock    | `multi_arch_release.yml` and `_linux.yml` | New inputs, passed into the `test_artifacts.yml` dispatch                                  |
| TheRock    | `test_artifacts.yml`                      | Three inputs, a `system_tests` output, and the `test_system` job                           |
| TheRock    | `test_system.yml` (new)                   | Modelled on `test_component.yml`; adds the rocm-tests checkout, filter handling, host mode |
| TheRock    | `fetch_test_configurations.py`            | `system_test_matrix` and its configuration function; shared runner helper                  |
| TheRock    | `amdgpu_family_matrix.py`                 | Three `system-test-runs-on-*` keys and their overlay                                       |
| TheRock    | `ci_behavior_manipulation.md`             | Document the three labels                                                                  |
| rockrel    | `multi_arch_release.yml`                  | Dispatch inputs and the `SYSTEM_TEST_NIGHTLY_TIER` default                                 |
| rocm-tests | Marker taxonomy and plugins               | `tier`, `components`, and `baremetal` markers; `--tier` and `--components` options         |
| CI config  | `therock-ci-config`                       | Designated and bare-metal host labels per family                                           |

## Test and gate tiers and runner budgets

### Tiers

Tier names and intent are taken from [test filtering][test-filtering]. As in
test filtering, a budget is total serial test time on one shard, excluding
environment setup, and is enforced by step timeouts.

System tests need longer setup and runs than component tests, so the budgets
differ from test filtering for `quick` (under 5 minutes there), `comprehensive`
(under 2 hours there), and `full` (2 hours or more there). They are proposed
here as a separate set for rocm-tests, however this shall not impact Phase 1.

| Tier            | Intent from test filtering                       | Budget           |
| --------------- | ------------------------------------------------ | ---------------- |
| `quick`         | Sanity check that the system fundamentally works | Under 10 minutes |
| `standard`      | Core baseline, business-critical functionality   | Under 30 minutes |
| `comprehensive` | Deeper validation, more combinations             | Under 4 hours    |
| `full`          | Highest confidence, exhaustive scenarios         | 4 hours or more  |

### Initial tier assignment

The first assignment is derived from existing markers and then reviewed per test.
A test enters `quick` or `standard` only if it has measured runtime within the
budget, no flaky results over its recent history, no network downloads at test
time, and no side effects on the host. Tests with a higher signal-to-noise
ratio are prioritized, and each behavior is covered once, across the system
tests and the existing component tests. rocm-tests maintainers propose the list;
component owners and TheRock CI maintainers review the tests and runner budget
for inclusion.

### Runners

Runner selection for each profile is described in
[Runner selection](#runner-selection). It uses TheRock's existing pools in
`amdgpu_family_matrix.py`, and the designated and bare-metal hosts are the only
additions. Destructive `full` tests, such as GPU reset or checkpoint/restore,
run only on dedicated runners at the prerelease stage. Because Phase 1 is
label-driven, runner load follows demand. Phase 1 measures GPU time and queue
time on the bump pool, and that data is reviewed before Phase 2.

## Ownership

| Area                                                                                                         | Owner                                                                  |
| ------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------- |
| Test content, markers, hardware requirements, and fixes to tests                                             | rocm-tests maintainers                                                 |
| System-test matrix, tier selection, change-based selection, runner routing, scheduling, and gating decisions | TheRock CI maintainers, with rocm-tests component owners               |
| First response to a failing gate                                                                             | Gardener on rotation ([RFC0002][rfc0002]), with rocm-tests maintainers |
| Test defects and product defects                                                                             | rocm-tests maintainers, or the owning component team                   |

## Milestones

| Phase                                                | Work                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Phase 1. Label opt-in on bump pull requests, monitor | The `system-test:standard` label on a TheRock submodule-bump pull request runs the `standard` tier in parallel with the existing tests on the designated GPU families, non-gating, through the system-test matrix with `expect_failure`. Results are compared with the latest post-nightly rocm-tests run and reviewed weekly with TheRock CI maintainers and gardeners for two weeks. GPU time and queue time are measured |
| Phase 2. Baseline, nightly, and gating decision      | `quick` or `standard` on post-commit `main` as the baseline for detecting new failures, and `comprehensive` on the rockrel nightly, both non-gating. The `baremetal` profile runs on designated hosts where they exist. Decide per GPU family whether the bump check becomes required, and whether a failing `comprehensive` result gates nightly artifacts                                                                 |
| Phase 3. Quick/pre-commit                            | `quick` on TheRock direct pull requests and in Dev CI, opt-in with the `system-test:quick` label                                                                                                                                                                                                                                                                                                                            |
| Phase 4. Release signal                              | `full` on rockrel prerelease runs, on dedicated runners                                                                                                                                                                                                                                                                                                                                                                     |

## Risks and mitigations

| Risk                                               | Mitigation                                                                                                                                 |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| GPU capacity and queue time grow with the new jobs | Phase 1 is opt-in by label, runs only on designated families, and measures GPU and queue time before Phase 2                               |
| False failures slow bump pull requests             | Every job is non-gating through `expect_failure`, expected failures can be noted with trailers, and gating is decided per family from data |
| The new jobs disturb the component tests           | The matrix, job, and workflow are additive, the new inputs default to empty, and no component workflow or runner selection is edited       |
| Untrusted code runs on persistent bare-metal hosts | The `baremetal` profile is dropped for fork pull requests, runs only on designated hosts, and installs artifacts into the job workspace    |
| A malformed filter breaks or abuses the job        | The configure step accepts only a fixed character set and keywords, and the filter reaches pytest as one quoted argument                   |
| rocm-tests component names drift from TheRock's    | The marker linter rejects names that are not keys in the consumer graph at the pinned TheRock revision                                     |

## Open questions

### Test selection: static or hybrid

- **Static:** each stage runs its whole tier (`--tier` only). This is
  predictable and reproducible, and gives a stable baseline for detecting new
  failures. The cost is that it may run tests unrelated to a change. However
  the tier contents are curated and budgeted for system tests, confidence in
  the result stays high.
- **Hybrid:** the tier defines what may run, and `--components` narrows it
  only where it has proven safe. The components come from the consumer graph
  and `changed_projects`, as described in [CI behavior manipulation][ci-behavior].
  System tests cross components by design, so a test's declared components,
  which name the components it primarily targets, can understate what it exercises,
  and a test skipped in error means a regression surfaces a day later at the
  post-nightly run. The whole tier therefore runs at the bump, post-commit,
  and nightly stages.
  Narrowing is considered only at high-volume stages such as Dev CI, and only
  after a monitor period shows that it would have selected every test that
  failed. Phase 1 runs the whole tier, and hybrid selection is evaluated in
  Phase 2.

### Blocking failures that pull request authors cannot control

The tests live in a different repository, so the author of a `rocm-libraries` or
`rocm-systems` pull request cannot update a rocm-tests test in the same commit.
If a change alters behavior that a test asserts, the failure first appears on a
TheRock bump pull request that bundles many upstream changes. A gardener then
sees a failing job and cannot tell whether it is a regression or a known
consequence of a change that is waiting for a test update.

#### Proposal: Record expected failures and select a rocm-tests change

Two options are proposed, both using a trailer at the end of the pull request
description.

- **Select a rocm-tests change.** The author names a rocm-tests pull request that
  contains the matching test update:

  > `Rocm-Tests-PR: ROCm/rocm-tests#123`

  For a pull request that is tested directly, the job runs that rocm-tests
  revision instead of the pinned one, so the change and its test update are
  validated together.

- **Note the possible failures.** The author of the source pull request lists
  the tests the change may fail, with a link to the tracking issue or the
  rocm-tests pull request:

  > `Rocm-Tests-Expect-Fail: <test id>, <test id>`

  The bump automation already resolves the upstream pull requests contained in
  each bump ([`post_bump_breadcrumbs.py`][post-bump-breadcrumbs]). It can copy
  these notes into the bump pull request, and the job summary then lists a
  matching failure as expected and links it to the pull request that noted it.
  Other failures are reported as usual.

Where possible, the preferred approach is to merge the rocm-tests change first,
verified to pass both before and after the source change, so that nothing needs
to be noted. The trailers cover the remaining cases. A noted failure that no
longer occurs is reported, so that stale notes are removed.

In Phase 1 these notes only change how failures are reported, and they do not
affect blocking. Before Phase 2, the following needs to be confirmed: whether
`rocm-libraries` and `rocm-systems` merges keep the pull request description,
and whether the bump automation can write to the bump pull request description.

## Revision History

- 2026-12-09: Madhan Kumar - Initial draft.

[adding-tests]: https://github.com/ROCm/TheRock/blob/main/docs/development/adding_tests.md
[ci-behavior]: https://github.com/ROCm/TheRock/blob/main/docs/development/ci_behavior_manipulation.md
[consumer-graph]: https://github.com/ROCm/TheRock/blob/main/test_tools/therock_consumer_graph.json
[contributing-issues]: https://github.com/ROCm/TheRock/blob/main/CONTRIBUTING.md#using-github-issues-for-feature-development
[determine-deps]: https://github.com/ROCm/TheRock/blob/main/test_tools/determine_rocm_test_dependencies.py
[fetch-test-config]: https://github.com/ROCm/TheRock/blob/main/build_tools/github_actions/fetch_test_configurations.py
[machine-bring-up]: https://github.com/ROCm/TheRock/blob/main/docs/development/machine_bring_up.md
[post-bump-breadcrumbs]: https://github.com/ROCm/TheRock/blob/main/build_tools/github_actions/post_bump_breadcrumbs.py
[rfc0002]: https://github.com/ROCm/TheRock/blob/main/docs/rfcs/RFC0002-MonoRepo-Gardener-Rotations.md
[rfc0013]: https://github.com/ROCm/TheRock/blob/main/docs/rfcs/RFC0013-Consumer-Based-Test-Selection.md
[rockrel]: https://github.com/ROCm/rockrel
[rocm-tests]: https://github.com/ROCm/rocm-tests
[test-filtering]: https://github.com/ROCm/TheRock/blob/main/docs/development/test_filtering.md
[test-policies]: https://github.com/ROCm/TheRock/blob/main/test_tools/test_policies.toml
[test-reproduction]: https://github.com/ROCm/TheRock/blob/main/docs/development/test_environment_reproduction.md
