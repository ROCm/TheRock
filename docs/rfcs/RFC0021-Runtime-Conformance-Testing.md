---
author: Zachary Garvey (zjgarvey)
created: 2026-11-06
modified: 2026-12-09
status: draft
---

# Runtime Conformance Testing in TheRock

## Summary

This RFC proposes developing a conformance test suite (CTS) in rocm-systems and
adding a TheRock CI job that applies it to the implementations in
[rocm-systems/runtimes/][runtime-build] and their kernel-driver environment.

These components include [rocddi], the Rust device-interface layer used by the
AMDF and HSA frontends. It owns hardware discovery, driver contexts, and GPU
memory and queue resources. [libamdf] and [libhsa] implement the AMDF and HSA C
APIs over rocddi. On Linux, the [`amdgpu` kernel driver][amdgpu-driver] includes
Kernel Fusion Driver (KFD) compute interfaces and Direct Rendering Manager (DRM)
render-node interfaces used by the runtime.

The CTS has three independently selectable contract groups:

- **Kernel-driver interfaces:** selected driver and firmware contracts relied
  upon by the runtime. Each case identifies the interface and requirement it
  checks against a native or modeled implementation.
- **Direct DDI:** rocddi's Rust interface consumed by the API frontends.
- **Runtime API:** the public AMDF/HSA C API and ABI contracts.

The job should report conformance whenever these components or their test
dependencies change. The recommended first delivery is a bounded set of host and
native GPU cases spanning all three groups. The roadmap expands contract
coverage and the architecture/platform matrix. The initial test set and
configuration, execution budgets, change-trigger integration, and enforcement
policy are [decisions for review](#decisions-for-review).

## Motivation and scope

The runtime depends on contracts at each boundary: what a driver guarantees
about a mapping or queue, what rocddi promises its frontend consumers, and what
an API promises an application. A regression at any boundary can affect the
stack above it. The CTS should document those obligations and evaluate them
directly, providing a foundation for bottom-up diagnosis.

This proposal has two deliverables:

1. A reusable CTS for the three groups, owned in rocm-systems alongside the
   interfaces and implementations it evaluates.
1. TheRock CI integration that builds or obtains the required artifacts,
   supplies the execution environment, runs the CTS, and reports results for the
   selected `runtimes/` implementations and kernel-driver environment.

The HSA CTS should be capable of evaluating both the implementation in
`runtimes/` and ROCr against their common HSA contracts. Automated ROCr testing
is outside this proposal; ROCr maintainers can use the CTS if they find it
helpful.

The [runtime tree][runtime-build] already has a standalone CMake/Cargo build and
component tests. Existing smoke tests, device probes, and legacy KFD tests can
supply useful assertions or fixtures after review against the CTS contracts.
Implementation-specific unit tests remain with their components. This RFC
focuses on the CTS and its execution through TheRock.

## The conformance test suite

A CTS run evaluates a selected implementation and device or execution
environment against a defined set of interface contracts. It returns per-test
pass, fail, or skipped results. The CTS revision, contract versions, and
selected test set establish what those results mean.

A small readiness subset can serve as a sanity check of the selected runtime
and execution environment through initialization, discovery, and a checked
device workload. Broader selections evaluate memory, queue, resource-lifetime,
and API guarantees. TheRock should select these cases using its
[existing test tiers](#test-tiers-and-runner-budget).

Each case identifies its requirement and authority, preconditions, actions,
expected results, and cleanup obligations. Authority can come from a versioned
specification, API header, or agreed interface guarantee. Requirements that are
currently implicit need to be documented and agreed by interface owners as they
enter the CTS. Expectations remain independent of the particular implementation
selected for a run.

Host-only and device-required cases belong in the same CTS. Each case declares
the capabilities and environment it needs, including conditions for testing
specified rejection behavior.

### Contract groups, subjects, and dependencies

```mermaid
---
config:
  flowchart:
    wrappingWidth: 300
    rankSpacing: 30
    nodeSpacing: 35
    subGraphTitleMargin:
      top: 8
      bottom: 8
---
flowchart TB
    CLIENTS["Applications and runtime API clients"]
    subgraph RUNTIMES_CG["<div style='text-align:center'>Runtime API contract group</div>"]
        HSA_API["HSA API contracts"]
        AMDF_API["AMDF API contracts"]
        ROCR_IMPL["ROCr"]
        HSA_IMPL["runtimes/ libhsa"]
        AMDF_IMPL["runtimes/ libamdf"]
    end
    HSAKMT_IMPL["libhsakmt (ROCt)"]
    subgraph DDI_CG["Direct DDI contract group"]
        DDI_API["<div style='font-weight:bold'>rocddi API contracts</div>Discovery, memory, queues, ownership and errors"]
        DDI_IMPL["runtimes/ rocddi"]
    end
    subgraph KERNEL_DRIVER_CG["Kernel-driver interfaces contract group"]
      KERNEL_API["KFD UAPI contracts<br/>DRM UAPI contracts<br/>selected packet and execution contracts"]
      MODEL_IMPL["emulator (e.g., rocjitsu)"]
      NATIVE_IMPL["Linux amdgpu, GPU and firmware"]
    end

    CLIENTS --> HSA_API
    CLIENTS --> AMDF_API
    HSA_API -. implemented by .-> ROCR_IMPL
    HSA_API -. implemented by .-> HSA_IMPL
    AMDF_API -. implemented by .-> AMDF_IMPL
    ROCR_IMPL --> HSAKMT_IMPL
    HSA_IMPL --> DDI_API
    AMDF_IMPL --> DDI_API
    DDI_API -. implemented by .-> DDI_IMPL
    HSAKMT_IMPL --> KERNEL_API
    DDI_IMPL --> KERNEL_API
    KERNEL_API -. implemented by .-> MODEL_IMPL
    KERNEL_API -. implemented by .-> NATIVE_IMPL

    classDef api fill:#eff6ff,stroke:#2563eb,color:#1e3a8a;
    classDef ddi fill:#f5f3ff,stroke:#7c3aed,color:#4c1d95;
    classDef driver fill:#fff7ed,stroke:#b45309,color:#7c2d12;
    classDef implementation fill:#ffffff,stroke:#64748b,color:#0f172a;
    classDef comparison fill:#d1d5db,stroke:#6b7280,color:#374151,stroke-dasharray:8 6;
    class HSA_API,AMDF_API api;
    class DDI_API ddi;
    class KERNEL_API driver;
    class CLIENTS,HSA_IMPL,AMDF_IMPL,DDI_IMPL,NATIVE_IMPL,MODEL_IMPL implementation;
    class ROCR_IMPL,HSAKMT_IMPL comparison;

```

| Contract group           | Subject under test                                                                                         | Dependency boundary and implementation selection                                                                                                                |
| ------------------------ | ---------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Kernel-driver interfaces | Selected driver/firmware contracts relied upon by the runtime, identified by interface and requirement.    | Test-owned, versioned kernel userspace API (UAPI) expectations and declared support. The prepared OS/device or modeled environment supplies the implementation. |
| Direct DDI               | rocddi's frontend-facing Rust interface, including device, memory, queue, and resource-lifetime contracts. | Build and link the tests against the selected rocddi revision and its dependencies. Record that revision with the executable.                                   |
| Runtime API              | Public AMDF/HSA API and ABI contracts.                                                                     | Build against versioned public headers and test support; select a compatible runtime library at execution.                                                      |

Each group should be independently buildable and executable. Kernel-driver
selection resolves its headers and declared support; DDI selection resolves
rocddi's build dependencies; API consumers identify the runtime they load. The
[rocddi interface][rocddi] is a Rust library linked into its consumers;
selecting a different revision requires rebuilding the DDI tests.

Kernel-driver cases may use a fixed thunk or other support library. Each case
records that dependency and the driver behavior it observes. The support
revision and linkage are part of the test artifact's identity. The expected UAPI
contract remains separately versioned from the driver or model under test.

Native and modeled configurations must satisfy the same applicable contracts.
Setup selects the implementation and device before launching tests. Native
results identify the kernel/driver, firmware, hardware, and applicable interface
capabilities; modeled results identify the model, configuration, and supported
interfaces and capabilities. A KFD-only model establishes coverage for the
applicable KFD contracts it executes.

Related operations provide complementary evidence: kernel-driver assertions
check driver contracts, DDI assertions check rocddi's frontend-facing
obligations, and API assertions check application-visible behavior. Each group
reports its own results. Cross-layer cases declare the interfaces they combine.

### Ownership and delivery

The proposed ownership split is:

- **rocm-systems:** contracts, CTS cases, contract-group selection, test
  build/packaging, and the suite execution entry point. Interface maintainers
  resolve contract ambiguities and own the expected behavior.
- **TheRock:** CI orchestration, candidate artifact selection, runner and
  environment preparation, change-trigger integration, and result publication.

This follows the ownership direction of TheRock's
[test-script migration RFC][test-ownership]. CTS directory layout and helper
APIs can be settled in rocm-systems. The integration needs identifiable test
artifacts, declared dependencies, and an execution entry point usable by
developers and CI.

## Local development

Developers should be able to build selected CTS groups from a rocm-systems
checkout, run them locally, edit the implementation, and repeat. Completed
API test artifacts can be
reused across compatible runtime implementations or revisions; rocddi tests
must be rebuilt with the selected rocddi source.

CMake/Cargo and CTest provide the initial build and execution support. The CTS
should document each test program's build dependencies, execution inputs, and
result conventions so other build and test systems can reuse the same
assertions. Alternative runners must preserve implementation/environment
identity and required-test accounting.

Build dependencies are group-specific. Runtime API tests require a C toolchain
and public API headers. rocddi tests require Rust/Cargo and the selected rocddi
source and dependencies. Kernel-driver tests require a C toolchain, versioned
UAPI headers, and any declared support libraries. Toolchains and dependency
inputs are prepared before building.
Building test artifacts does not require GPU access.

Execution uses prebuilt test executables containing the contract assertions.
`ctest -S <script>` runs an orchestration script that selects a suite, sets
execution parameters, runs the selected test executables, and writes reports to
a separate, fresh results directory.
It neither builds tests nor downloads dependencies. API suites load the selected
compatible runtime library; DDI suites use their linked rocddi; driver suites
use the prepared native or modeled environment.

## Applying the CTS in TheRock CI

Register the CTS with TheRock's existing [subproject test flow][adding-tests]
and [build/artifact/test pipeline][ci-overview]. The integration supplies test
artifacts and their dependencies, a component test registration, and an adapter
that calls the same CTest entry point used locally. Contract-group selections
remain within the CTS.

Ordinary CI builds the runtime and CTS from the same rocm-systems revision.
Separate artifact identities support reproduction and compatible API-provider
comparisons without requiring CI to build two source revisions in one run.

The integration maps onto the existing pipeline:

1. Resolve the rocm-systems revision, contract/test set, build configuration,
   and required execution configurations.
1. Build or reuse runtime and CTS packages through the existing
   [artifact system][artifacts], including each group's fixtures and support.
1. Prepare the selected host, native GPU, or modeled configuration using
   TheRock's [test environments][test-environments]. Record the environment
   actually used, including native driver/firmware identities.
1. Run the selected CTS suites through the component adapter, passing the
   runtime selection and separate results location.
1. Reconcile required execution, stream diagnostics to the CI logs, and
   retain the reports under the agreed CI artifact policy.

Environment preparation owns hardware reservation or simulation sessions, access
setup, and cleanup. The CTS owns assertions and execution requirements.
Execution consumes prepared artifacts with a separate writable results location,
allowing reproduction against the same inputs.

### Test tiers and runner budget

The CTS integration should use TheRock's [test-filtering policy][test-filtering]
and its cumulative selections:

| Tier            | CTS selection and intended use                                                          | Serial test execution per shard |
| --------------- | --------------------------------------------------------------------------------------- | ------------------------------- |
| `quick`         | Readiness and critical-path checks for build/CI changes.                                | Less than 5 minutes             |
| `standard`      | The agreed core contract baseline for runtime component changes.                        | Less than 30 minutes            |
| `comprehensive` | Deeper contract cases and additional combinations for nightly or scheduled runs.        | Less than 2 hours               |
| `full`          | The broadest contract, stress, and configuration sets for prerelease or on-demand runs. | 2 hours or more                 |

These budgets apply to total serial execution of the selected tests on one
shard, excluding environment setup. CTS owners maintain cumulative category
selections and CTest wrappers that accept TheRock's `TEST_TYPE`. Measure each
selection on its intended configuration and report setup cost, shard count, and
GPU occupancy separately. Per-test timeouts bound individual executions;
TheRock supplies runner routing, scheduling, and CI step limits through its
existing infrastructure. Host-only and native cases use its CPU and GPU routing.

### Change-driven execution

The objective is conformance feedback on every relevant candidate change.
TheRock owns change-driven component selection and the
[test-filtering policy][test-filtering]. CI-only changes normally use `quick`
and component changes normally use `standard`, subject to scheduled, explicit,
and GPU-family-specific selections. CTS supplies the corresponding cumulative
category selections. The initial `standard` selection should contain the agreed
core contracts for the affected runtime components.

| Change                                                                                      | Required CTS execution                                                                                                                                    |
| ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `runtimes/` implementation, interface/header, or CTS changes                                | Run selected contract groups against artifacts from the exact candidate, including the agreed host and native cases.                                      |
| TheRock changes to runtime build inputs, packaging, CTS invocation, or runner configuration | Run affected CTS sets and verify artifact/environment selection and result collection.                                                                    |
| Kernel, GPU driver, or firmware update to a test environment                                | Validate the candidate environment with selected kernel-driver contracts and applicable DDI/API device cases through the environment owner's entry point. |
| Simulated KFD implementation or configuration change                                        | Run applicable KFD contracts against the candidate model, plus runtime cases assigned to that configuration.                                              |

These relationships identify affected contracts; TheRock selects the effective
tiers and execution configurations under its existing policy.

Register the CTS in the existing rocm-systems/TheRock pull-request, push, and
dependency-update CI paths. The initial integration uses existing component
selection to run the bounded CTS baseline. Finer selection within runtimes/
can follow the [changed-path selection work][path-selection] and
[subproject test controls][test-controls].

Use the standard runner pools for the initial configuration. Cases declare
required capabilities and any minimum driver/firmware versions; special runner
labels require an identified requirement and agreement with CI maintainers.
Validation of candidate kernel, driver, firmware, or model updates needs an
entry point owned by the corresponding environment maintainers.

Runtime libraries selected at execution and installed drivers need declared
test-selection relationships. TheRock's [consumer-selection RFC][test-selection]
discusses explicit policies for test relationships absent from build dependency
edges; the CTS integration must account for these consumers in the selection
mechanism it adopts.

Scheduled runs extend architecture, platform, and stress coverage beyond the
per-change set. Reports show which required configurations actually ran. Runner
shortages or failed setup leave required execution incomplete.

### Results and required coverage

Each case reports **pass**, **fail**, or **skipped**, with a reason and
diagnostics. The run also reports whether its required inventory completed.
Missing binaries, empty required suites, missing reports, and unavailable
required environments are execution/infrastructure failures. They prevent the
job from reporting successful required coverage.

Declare required tests, configurations, and expected capabilities before
execution. A skipped required case leaves coverage incomplete. An optional
capability may make a positive case inapplicable, with a recorded skip reason;
its specified rejection behavior remains testable. Unexpected loss of a required
capability is a failed expectation. An expected-rejection test passes when it
observes the specified rejection.

The report should retain:

- CTS and contract revisions, selected tests, per-case outcomes, and gaps.
- Candidate source and tested artifact identities, including the loaded API
  implementation or linked rocddi revision and declared test support.
- Device, CPU/OS, observed capabilities, kernel/driver, firmware identifiers,
  and model/configuration where used.
- Logs, fixtures or generated-input seeds, and information to reproduce a
  failure.

A conformance result applies to the named contracts and configurations executed.
Reports distinguish buildability, implemented operations, availability on the
selected device/driver, and conformance established by the executed set. CI
should publish failed assertions and incomplete execution from the first
integration; making the check a required merge condition is a
[policy decision](#decisions-for-review).

## Recommended first milestone

Deliver a working CTS slice and its TheRock job on one Linux CPU/build
configuration and one native GPU/driver baseline. Combine host-only contract
cases with native GPU cases spanning all three groups. The exact subset and
configuration need maintainer review; these are starting candidates:

| Contract group           | Initial contract examples                                                                                                                                                           |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Kernel-driver interfaces | Memory mapping and release; queue creation, submitted work, completion, a checked memory-visible result, and teardown. Version/capability queries establish prerequisites.          |
| Direct DDI               | A corresponding memory/queue operation through rocddi, asserting ownership, lifetime, and cleanup obligations. Include an applicable host-only contract.                            |
| Runtime API              | [AMDF API negotiation][amdf-contract], including specified output preservation on rejection; an HSA dispatch or AMDF device operation with checked completion, output, and cleanup. |

The initial cases should exercise meaningful device work and its observable
result. Existing tests can supply reviewed workloads and assertions; new cases
cover the selected contracts' remaining requirements.

Completion requires:

1. Independently selectable contract-group artifacts and a documented execution
   entry point, with identified subjects and support dependencies.
1. An automated run on the chosen host/native configurations, reporting the
   required inventory and each group's results.
1. A relevant rocm-systems candidate change selecting the job, exercising the
   exact candidate, and receiving its CI status.
1. Demonstrations that a contract failure produces a failing result and that
   missing required execution or reports prevent successful coverage.
1. A reproducible failure using retained artifacts and configuration.

The bounded core selection should fit the `standard` budget and run under
TheRock's existing selection policy. Native merge enforcement and expansion of
the required matrix depend on the agreed initial configuration, measured
execution costs, and ownership. Simulated configurations receive their own
applicable contract sets and retained environment identities when added.

## Coverage roadmap

The long-term goal is comprehensive conformance coverage across all three
contract groups and every supported architecture/platform configuration.
Maintain an inventory mapping requirements to cases, applicability, execution
results, and owners of gaps. Expose untested contracts and configurations as it
grows.

| Coverage area                                   | Expansion and completion evidence                                                                                                                                                                                                                                             |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Interface coverage                              | Inventory kernel-driver/firmware contracts relied upon by the runtime, rocddi frontend-facing obligations, and public API/ABI requirements. Identify driver contracts by interface and map valid inputs, errors, capability conditions, and resource lifetimes to assertions. |
| Execution semantics                             | Cover loading and dispatch, memory allocation/mapping/sharing, queues, events, synchronization, completion, visibility/ordering, images, and applicable extensions through their specifying interfaces.                                                                       |
| Failure and concurrency                         | Cover specified failures, partial construction and cleanup, resource pressure, overlapping operations, callbacks, initialization/shutdown, and process/device interactions. Retain reproducible inputs and checked lifetime/ordering outcomes.                                |
| Architecture and platform matrix                | Extend to every supported GPU architecture/revision, CPU ABI, kernel/firmware combination, memory configuration, and topology, including multiple devices and peer operations. Record required and executed combinations and gaps.                                            |
| Native and simulated implementations            | Apply common contracts to each applicable production/model configuration. Record modeled capabilities, implementation identity, and which configurations have native evidence.                                                                                                |
| Systematic exploration and continuous execution | Add generated inputs, lifecycle/concurrency exploration, stress runs, and replayable regressions with contract-based assertions. Expand per-change and scheduled sets while tracking coverage and execution cost.                                                             |

New capabilities and contract revisions should add test requirements with the
implementation change. Sampling configurations or input/state spaces needs an
explicit rationale and a record of what ran. Implementation coverage can help
component maintainers identify additional cases; the CTS roadmap tracks the
interface obligations those cases establish.

## Decisions for review

The proposed defaults are a rocm-systems-owned CTS, TheRock orchestration, three
independent contract groups, and a host/native first delivery with per-change
execution. Four decisions shape the initial integration:

1. **Contract slice and configurations.** Which contracts and native GPU/driver
   baseline provide the most useful first coverage? Confirm the required set and
   capability expectations. Which architectures and simulated configurations
   should follow?
1. **CI registration and enforcement.** Confirm the CTS artifact/component
   registration and report retention in the existing test flow. When should
   the check become required for merging? Identify owners and entry points for
   driver/model environment-update validation.
1. **Ownership and integration.** Confirm the CTS/interface-contract maintainers
   and TheRock integration maintainers. TheRock supplies runner access, routing,
   and environment operation through its existing CI infrastructure; CTS owners
   declare each selection's execution requirements.
1. **Initial selections and execution budgets.** Which cases fit the cumulative
   `quick` and `standard` selections on the chosen configurations? Establish
   their measured serial execution time, setup cost, GPU occupancy, and CI step
   limits. Which expensive or disruptive contract sets belong in broader
   selections or require additional isolation or recovery arrangements with
   TheRock maintainers?

Detailed CTS layout, result schema, retention, and exact CI stage can follow
these decisions using the owning repositories' conventions.

[adding-tests]: ../development/adding_tests.md
[amdf-contract]: https://github.com/ROCm/rocm-systems/blob/b21309d8249bacf94ebb2d8c1ebc51316314432c/runtimes/api-headers/include/amdf/api.h
[amdgpu-driver]: https://docs.kernel.org/gpu/amdgpu/index.html
[artifacts]: ../development/artifacts.md
[ci-overview]: ../development/ci_overview.md
[libamdf]: https://github.com/ROCm/rocm-systems/blob/b21309d8249bacf94ebb2d8c1ebc51316314432c/runtimes/ddi/libamdf/README.md
[libhsa]: https://github.com/ROCm/rocm-systems/blob/b21309d8249bacf94ebb2d8c1ebc51316314432c/runtimes/ddi/libhsa/README.md
[path-selection]: https://github.com/ROCm/TheRock/issues/10230
[rocddi]: https://github.com/ROCm/rocm-systems/blob/b21309d8249bacf94ebb2d8c1ebc51316314432c/runtimes/ddi/rocddi/README.md
[runtime-build]: https://github.com/ROCm/rocm-systems/blob/b21309d8249bacf94ebb2d8c1ebc51316314432c/runtimes/README.md
[test-controls]: https://github.com/ROCm/TheRock/issues/8985
[test-environments]: ../development/test_environment_reproduction.md
[test-filtering]: ../development/test_filtering.md
[test-ownership]: https://github.com/ROCm/TheRock/blob/4e484fa197f342e5d1e1495a0fbdb0947b5507ed/docs/rfcs/RFC0010-Test-Scripts-Migration.md
[test-selection]: https://github.com/ROCm/TheRock/blob/4e484fa197f342e5d1e1495a0fbdb0947b5507ed/docs/rfcs/RFC0013-Consumer-Based-Test-Selection.md
