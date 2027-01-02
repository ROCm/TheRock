# Enabling a New AMDGPU Target in TheRock

This guide describes how support for a new GPU architecture (a new `gfx`
target) moves from private New Product Introduction (NPI) branches into the
public repositories and is then enabled in TheRock builds, CI, packaging, and
frameworks.

The process is written around two bring-ups as worked examples:

- **gfx1250** (CDNA5, MI450/MI455X): code was upstreamed from NPI branches to
  the public `develop` branches between April and June 2026, the target was
  registered in TheRock in June 2026
  ([TheRock#5744](https://github.com/ROCm/TheRock/pull/5744)), and CI coverage
  was widened in stages through October 2026.
- **gfx117x** (gfx1170 and gfx1171, RDNA APUs): code was upstreamed in October
  2026, the target was registered in TheRock on October 18
  ([TheRock#8840](https://github.com/ROCm/TheRock/pull/8840)), and nightly
  builds, packaging, and PyTorch followed through December 2026. This is the
  more recent and more complete example of the flow below, including the
  mistakes to avoid.

Table of contents:

- [Terminology](#terminology)
- [Overview of the flow](#overview-of-the-flow)
- [Upstreaming order](#upstreaming-order)
- [Enabling the target in TheRock](#enabling-the-target-in-therock)
- [Ramping up CI, testing, and packaging](#ramping-up-ci-testing-and-packaging)
- [Frameworks](#frameworks)
- [Reference: gfx1250 timeline](#reference-gfx1250-timeline)
- [Reference: gfx117x timeline](#reference-gfx117x-timeline)
- [Checklist](#checklist)

## Terminology

| Term                | Meaning                                                                                                                                                                                                                                                                                                                                                                |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Target              | An LLVM offload architecture such as `gfx1250`. Passed to subprojects as `GPU_TARGETS` / `AMDGPU_TARGETS`.                                                                                                                                                                                                                                                             |
| Family              | A named group of targets used to select builds, such as `gfx125X-dcgpu`, `gfx125X-all`, or `dcgpu-all`. Every target is also a family of one.                                                                                                                                                                                                                          |
| NPI branch          | The private development branch for an unreleased product, mirrored on the internal GitHub Enterprise (EMU) instance. See the "NPI and NTI Development" section of the [rocm-systems](https://github.com/ROCm/rocm-systems/blob/develop/CONTRIBUTING.md) and [rocm-libraries](https://github.com/ROCm/rocm-libraries/blob/develop/CONTRIBUTING.md) contributing guides. |
| Upstreaming         | Moving changes that are cleared for public release from the NPI branch to the public `develop` branch.                                                                                                                                                                                                                                                                 |
| Build-only bring-up | A target that TheRock builds but does not test, because there is no CI hardware yet.                                                                                                                                                                                                                                                                                   |

> [!WARNING]
> Do not leak unreleased products. Until a product is cleared for public
> release, its target name, product names, and internal ticket links must not
> appear in public PRs, commit messages, issues, or CI logs.

## Overview of the flow

TheRock does not contain component source code. It pins the source trees as git
submodules (see [`.gitmodules`](/.gitmodules) and the `source_sets` in
[`BUILD_TOPOLOGY.toml`](/BUILD_TOPOLOGY.toml)) and builds them in dependency
order. The ones that matter for a new GPU target are:

- `compiler/amd-llvm` (ROCm/llvm-project): compiler, device libraries, comgr.
- `rocm-systems` (ROCm/rocm-systems): ROCr, HIP/CLR, ROCdbgapi, profilers, RCCL,
  rocSHMEM, and other runtime and tools projects.
- `rocm-libraries` (ROCm/rocm-libraries): math, primitives, and ML libraries.
- `debug-tools/rocgdb/source` (ROCm/rocgdb): the ROCgdb debugger, which lives in
  its own repository and is not part of rocm-systems.

Other, smaller submodules (HIPIFY, the SPIR-V translator, libhipcxx, and so on)
rarely need target-specific changes.

A new target therefore lands in three layers:

1. **Component support**, upstreamed into ROCm/llvm-project, rocm-systems,
   rocm-libraries, and ROCm/rocgdb. Each component must accept the new target
   name in its CMake, compile device code for it, and handle it in any
   architecture switches.
1. **Submodule bumps** in TheRock that pick up those changes. rocm-systems,
   rocm-libraries, and ROCgdb are bumped by scheduled automation
   ([`bump_submodules.yml`](/.github/workflows/bump_submodules.yml)), which
   opens pull requests in TheRock. The compiler pin is not covered by that
   automation. The compiler team's
   [`compiler_bump.yml`](/.github/workflows/compiler_bump.yml) creates a dated
   `amd-compiler-*` branch, and the pin must be moved onto `main` separately.
1. **TheRock enablement**: registering the target and family, adding it to the
   CI matrix, and then progressively enabling tests, sanitizer variants,
   packaging, and framework builds.

The upstreaming order follows the build dependency graph in
[`BUILD_TOPOLOGY.toml`](/BUILD_TOPOLOGY.toml). A component cannot be built for a
new target until everything below it in the graph supports that target:

```mermaid
graph TD
    compiler[compiler: amd-llvm, device-libs, comgr]
    base[base and core-runtime: libhsakmt, ROCr]
    hip[hip-runtime: CLR, HIP headers]
    dbg[debug-tools: ROCdbgapi, ROCgdb]
    prof[profiler-core: aqlprofile, rocprofiler-sdk]
    comm[comm-libs: RCCL, rocSHMEM]
    math[math-libs: Tensile, hipBLASLt, rocBLAS, rocPRIM, rocFFT, ...]
    ml[ml-libs: composable_kernel, MIOpen, hipDNN]
    fw[frameworks: PyTorch, JAX]

    compiler --> base --> hip
    compiler --> dbg
    base --> prof
    hip --> comm
    hip --> math
    prof --> math
    math --> ml
    ml --> fw
    comm --> fw
```

TheRock passes the selected targets to every subproject. A subproject that does
not yet support the target breaks the build. The temporary workaround is to
filter the target out for that subproject with `EXCLUDE_TARGET_PROJECTS` (see
[Register the target](#1-register-the-target)).

## Upstreaming order

The phases below are listed in the order they must land. Phases 3 to 6 can
proceed in parallel once phase 2 is public, as long as the internal dependency
order within each phase is respected.

### Phase 0: Prepare in the NPI branches

NPI code is **not** pushed to public `develop` as it is written. It stays on the
private NPI branches (EMU mirrors of ROCm/llvm-project, rocm-systems,
rocm-libraries, and ROCm/rocgdb) until it is cleared for release. In the other
direction, public `develop` is regularly merged back into the NPI branches, so
that they do not diverge much and merge conflicts stay small when changes are
finally upstreamed.

- Group changes by component so each can become a focused public PR. For
  gfx1250, large runtime changes were split into a header PR and a
  runtime PR
  ([rocm-systems#5084](https://github.com/ROCm/rocm-systems/pull/5084) and
  [rocm-systems#5020](https://github.com/ROCm/rocm-systems/pull/5020)).
- Optionally, try the target in TheRock before it is public by adding it in a
  local, untracked `cmake/therock_custom_amdgpu_targets.cmake`. The target
  registry includes this file when it exists (see the end of
  [`cmake/therock_amdgpu_targets.cmake`](/cmake/therock_amdgpu_targets.cmake)).
  Never commit that file to the public repository.

General process for component tech leads, once it is time to upstream:

- Each team opens "true mock" PRs in the NPI GitHub EMU repositories.
  - A true mock PR must be exactly what will later be opened on the
    corresponding public GitHub repository in the phases below.
  - Each team code reviews and IP reviews its own true mock PRs.
    - Code review is done by component leads and peers.
    - IP review is conducted against the approved-to-release list and the
      general IP review guidelines of the open-source upstreaming program.
    - Inspect the individual commits and commit messages for IP as well, not
      only the final diff.
    - Run an internal KWS scan on the changes. DevOps can help with this.
    - Whether to use a single squash commit or preserve history is at the
      discretion of the team.
  - **Do not merge the internal mock PRs.**
- When the program gives the green light and code review, IP review, and the
  KWS scan are complete, open the corresponding PR on the public GitHub
  repository.
- Label each public upstreaming PR with one shared label for the target, such
  as `gfx117x-upstreaming`, so the whole set can be found in one search. The
  gfx117x PRs use that label:
  [rocm-systems](https://github.com/ROCm/rocm-systems/issues?q=state%3Amerged+label%3Agfx117x-upstreaming)
  and
  [rocm-libraries](https://github.com/ROCm/rocm-libraries/issues?q=state%3Amerged+label%3Agfx117x-upstreaming).
- Do not push any NPI code to public forks or branches until the green light is
  given.

### Phase 1: Compiler (ROCm/llvm-project, then TheRock `compiler/amd-llvm`)

Everything else compiles device code with the in-tree compiler, so it must
recognize the target first.

- LLVM AMDGPU backend: processor definition, ELF machine value, and
  `--offload-arch` handling.
- Device libraries and comgr, including target ID features (`xnack`,
  `sramecc`).
- `amdgpu-arch` / `offload-arch` detection so tooling can discover the GPU.
- Bump `compiler/amd-llvm` in TheRock. For gfx1250, the compiler support was
  already in the pinned compiler months before the target was registered
  (stepping defaults in March 2026), and fixes kept arriving through targeted
  compiler bumps such as
  [TheRock#5839](https://github.com/ROCm/TheRock/pull/5839) (a spill fix that
  unblocked rocWMMA on the same day the target was registered).
- For gfx117x, no compiler bump in TheRock was made specifically for the new
  target. The pinned compiler could already target gfx1170 and gfx1171, so the
  bring-up started with the runtime in phase 2. Check this first for your
  target; it saves a phase when the compiler is already ahead.

### Phase 2: Kernel interface, runtime, and HIP (rocm-systems)

These are dependencies of every GPU-using component.

1. **libhsakmt and kfdtest** (`projects/rocr-runtime/libhsakmt`,
   `projects/rocr-runtime/libhsakmt/tests/kfdtest`): device IDs, topology, address-space
   and scratch handling. kfdtest needs shader binaries for the new ISA.
1. **ROCr** (`projects/rocr-runtime`): ISA registration in `isa.cpp`, ELF
   machine values in `amd_hsa_elf.h`, the trap handler, SDMA paths, and scratch
   handling. Register the generic code object family too, if the target has one
   ([rocm-systems#7300](https://github.com/ROCm/rocm-systems/pull/7300) added
   `gfx12-5-generic`; the gfx117x ROCr change maps the target to
   `gfx11-7-generic`).
1. **CLR and HIP** (`projects/clr`, `projects/hip`, `projects/hip-tests`): HIP
   device headers and intrinsics, `hipDeviceProp` and the device architecture
   name, module loading, and any new runtime APIs. gfx1250 used
   [rocm-systems#5084](https://github.com/ROCm/rocm-systems/pull/5084) for
   headers and
   [rocm-systems#5020](https://github.com/ROCm/rocm-systems/pull/5020) for the
   runtime.
1. **rocminfo and amdsmi**: product and model reporting
   ([rocm-systems#5697](https://github.com/ROCm/rocm-systems/pull/5697) ported
   the gfx1250 rocminfo model fix from the NPI branch).
1. **Target metadata** in `python/rocm-bootstrap` and `shared/kpack`: add a
   `GfxTarget` entry to `rocm_bootstrap/targets.py`. Do this **before**
   enabling packaging or PyTorch wheels for the target: for gfx117x it was
   missed, and
   `rocm-kpack` failed on otherwise valid Windows PyTorch wheels with
   `Unknown bundle key` until
   [rocm-systems#13969](https://github.com/ROCm/rocm-systems/pull/13969)
   registered gfx1170 and gfx1171 and the `gfx11-7-generic` assignment.

gfx117x examples for this phase:

- [rocm-systems#11977](https://github.com/ROCm/rocm-systems/pull/11977): ROCr
  and CLR in a single PR (ISA and ELF IDs, blit objects, addrlib family, OCP FP8,
  `gfx11-7-generic` fatbin and comgr mapping, PAL device tables).
- [rocm-systems#12795](https://github.com/ROCm/rocm-systems/pull/12795): kfdtest
  platform filters, so that `run_kfdtest.sh` accepts the new ASICs. The PR notes
  that the same entries already existed on the internal NPI branch, which is
  the expected shape of an upstreaming PR.

### Phase 3: Debug tools (rocm-systems and ROCm/rocgdb)

The `debug-tools` group in the topology depends on the compiler and sysdeps.
Within the group, ROCgdb depends on ROCdbgapi (`artifact_deps` of
`artifacts.rocgdb`), so land them in this order:

1. **ROCdbgapi** (`projects/rocdbgapi` in rocm-systems): ELF machine values and
   architecture definitions, in `include/amd-dbgapi.h.in` and
   `src/architecture.cpp`. gfx117x:
   [rocm-systems#12805](https://github.com/ROCm/rocm-systems/pull/12805), merged
   the day before the ROCr and CLR change. The ROCr debug agent
   (`projects/rocr-debug-agent`) lives in the same group.
1. **ROCgdb** (separate repository, ROCm/rocgdb, branch
   `amd-staging-rocgdb-18` at the time of writing): bfd, binutils, and gdb
   support for the new target, plus `gdb.rocm` testsuite updates. ROCgdb PRs are
   made in that repository, not in rocm-systems, and build on ROCdbgapi, so
   land the ROCdbgapi change first. For gfx1250, "Add support for gfx1250" was part of
   the ROCgdb range picked up by
   [`Bump rocgdb to c0a785c918a7`](https://github.com/ROCm/TheRock/commit/06d2a7661)
   (April 29, 2026), and `gfx12-5-generic` support followed in
   [`Bump rocgdb to 7cc599ff77b3`](https://github.com/ROCm/TheRock/commit/ca3049ec1).

TheRock does not need a topology or CMake change for debug tools when a target
is added: ROCgdb and ROCdbgapi are target-neutral artifacts that are built
whenever `DEBUG_TOOLS` is enabled. The only TheRock change is the submodule
pointer, which `bump_automation.py` updates automatically for ROCgdb
([TheRock#6290](https://github.com/ROCm/TheRock/pull/6290)). Tests that must be
skipped on the new hardware go in the debugger test configuration (see
[TheRock#7449](https://github.com/ROCm/TheRock/pull/7449) for how
`rocgdb-corefile` tests are restricted to a family).

### Phase 4: Profilers and tools (rocm-systems)

Math libraries depend on `profiler-core` in the topology, so these land before
or alongside the libraries.

- aqlprofile: counter blocks, PM4 programming, SQTT
  ([rocm-systems#5435](https://github.com/ROCm/rocm-systems/pull/5435)).
- rocprofiler-sdk: PC sampling, ATT decoding, counter definitions
  ([rocm-systems#5436](https://github.com/ROCm/rocm-systems/pull/5436)).
- rocprof-trace-decoder, rocprofiler-compute, rocprofiler-systems
  ([rocm-systems#5509](https://github.com/ROCm/rocm-systems/pull/5509),
  [#5372](https://github.com/ROCm/rocm-systems/pull/5372),
  [#5189](https://github.com/ROCm/rocm-systems/pull/5189)).

gfx117x examples:

- [rocm-systems#11995](https://github.com/ROCm/rocm-systems/pull/11995):
  rocprofiler-sdk and its embedded aqlprofile. gfx117x needs its own PM4 factory
  instead of the generic GFX11 one; without it, a gfx117x agent resolves zero
  counters. Check the ordering of prefix-matched architecture tables.
- [rocm-systems#13921](https://github.com/ROCm/rocm-systems/pull/13921):
  rocprof-trace-decoder encodings.
- [rocm-systems#13343](https://github.com/ROCm/rocm-systems/pull/13343):
  rocprofiler-systems classifies the new targets as APUs.

### Phase 5: Communication and media libraries (rocm-systems)

- RCCL and rccl-tests: add the target to the default target list and update
  device-code guards
  ([rocm-systems#5033](https://github.com/ROCm/rocm-systems/pull/5033)).
- rocSHMEM: add the target and update inline assembly
  ([rocm-systems#6548](https://github.com/ROCm/rocm-systems/pull/6548)).
- rocDecode and rocJPEG: add the target to default target lists and samples.

gfx117x examples:

- [rocm-systems#13289](https://github.com/ROCm/rocm-systems/pull/13289):
  rocDecode and rocJPEG targets.
- [rocm-systems#15006](https://github.com/ROCm/rocm-systems/pull/15006): RCCL
  and rccl-tests, including tuning-map entries and a separate placeholder tuning
  table. This landed on December 1, six weeks after the target was registered in
  TheRock, which is why `rccl` and `rccl-tests` are still in
  `EXCLUDE_TARGET_PROJECTS` for gfx1170 and gfx1171. A component that is not
  ready does not block registering the target.

After the rocm-systems and ROCgdb changes are on the public branches:

- Update the internal NPI pipeline to build from those public branches instead
  of the NPI branches.

### Phase 6: Math and ML libraries (rocm-libraries)

Land the shared code generators before the libraries that use them. Within the
libraries, follow the `artifact_deps` order in
[`BUILD_TOPOLOGY.toml`](/BUILD_TOPOLOGY.toml).

1. **Shared code generators and helpers** (`shared/`): Tensile
   ([rocm-libraries#6438](https://github.com/ROCm/rocm-libraries/pull/6438)),
   TensileLite and its assembler backends, origami
   ([#6971](https://github.com/ROCm/rocm-libraries/pull/6971)),
   mxDataGenerator
   ([#6598](https://github.com/ROCm/rocm-libraries/pull/6598)), and rocRoller
   ([#6401](https://github.com/ROCm/rocm-libraries/pull/6401)).
1. **BLAS stack**: rocBLAS
   ([#6391](https://github.com/ROCm/rocm-libraries/pull/6391)), hipBLASLt
   (StreamK [#6432](https://github.com/ROCm/rocm-libraries/pull/6432) and many
   kernel PRs), hipBLAS clients
   ([#6883](https://github.com/ROCm/rocm-libraries/pull/6883)), and
   hipSPARSELt.
1. **Primitives and RAND**: rocPRIM, hipCUB, rocThrust, rocRAND, and hipRAND
   together
   ([#7867](https://github.com/ROCm/rocm-libraries/pull/7867)).
1. **Solver, sparse, FFT**: rocSOLVER
   ([#7784](https://github.com/ROCm/rocm-libraries/pull/7784)), rocSPARSE
   ([#7870](https://github.com/ROCm/rocm-libraries/pull/7870)), rocFFT and
   hipFFT (default GPU targets), and rocALUTION.
1. **Matrix cores and tensors**: rocWMMA
   ([#7602](https://github.com/ROCm/rocm-libraries/pull/7602)) and hipTensor
   ([#7518](https://github.com/ROCm/rocm-libraries/pull/7518)).
1. **ML libraries** (topology group `ml-libs`, which depends on `math-libs`):
   composable_kernel
   ([#6978](https://github.com/ROCm/rocm-libraries/pull/6978)), then MIOpen
   ([#7587](https://github.com/ROCm/rocm-libraries/pull/7587)), then hipDNN
   and its providers.
1. **CV libraries**: rpp (topology group `cv-libs`).

Most initial library PRs are small. They add the target to the project's
default `GPU_TARGETS` list in `CMakeLists.txt`, update architecture checks in
headers (for example `rocprim/config.hpp` or the rocBLAS handle), and add a
`CHANGELOG.md` entry. Performance work such as tuned kernels and logic files
follows in later PRs and does not block TheRock enablement.

gfx117x examples, all merged between October 13 and 27, 2026, with one PR per
component or per closely related group:

| Component                                                     | PR                                                                                                                                                 |
| ------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| hipBLASLt and origami                                         | [rocm-libraries#12369](https://github.com/ROCm/rocm-libraries/pull/12369)                                                                          |
| rocBLAS, hipBLAS clients, and Tensile                         | [rocm-libraries#13378](https://github.com/ROCm/rocm-libraries/pull/13378)                                                                          |
| rocRoller                                                     | [rocm-libraries#13322](https://github.com/ROCm/rocm-libraries/pull/13322) (a six line change to the architecture target enum)                      |
| rocRAND                                                       | [rocm-libraries#13324](https://github.com/ROCm/rocm-libraries/pull/13324)                                                                          |
| rocWMMA                                                       | [rocm-libraries#13317](https://github.com/ROCm/rocm-libraries/pull/13317)                                                                          |
| MIOpen                                                        | [rocm-libraries#13321](https://github.com/ROCm/rocm-libraries/pull/13321)                                                                          |
| composable_kernel                                             | [rocm-libraries#13696](https://github.com/ROCm/rocm-libraries/pull/13696), finished in [#14262](https://github.com/ROCm/rocm-libraries/pull/14262) |
| rocPRIM, hipCUB, rocThrust, hipRAND, rocSOLVER, and rocSPARSE | [rocm-libraries#13325](https://github.com/ROCm/rocm-libraries/pull/13325)                                                                          |
| hipTensor                                                     | [rocm-libraries#14061](https://github.com/ROCm/rocm-libraries/pull/14061)                                                                          |

hipSPARSELt was not part of the initial gfx117x set and stayed in
`EXCLUDE_TARGET_PROJECTS`. Follow-up work landed after TheRock enabled the
target, for example CK Tile FMHA
([#15173](https://github.com/ROCm/rocm-libraries/pull/15173)), CK grouped
convolution in MIOpen
([#17304](https://github.com/ROCm/rocm-libraries/pull/17304)), and tuned origami
constants ([#16716](https://github.com/ROCm/rocm-libraries/pull/16716)).

- Once the rocm-libraries changes are on the public branch, update the
  manifest so rocm-libraries also comes from public.

### Phase 7: Pick up the changes in TheRock

- rocm-systems and rocm-libraries changes reach TheRock through the automated
  daily "Bump rocm-systems" / "Bump rocm-libraries" PRs, and ROCgdb through its
  own "Bump debug-tools/rocgdb/source" PRs. Before registering the
  target, check that the pinned submodule commits contain the component PRs
  for every subproject you are not excluding. For gfx117x, the debugger,
  runtime, rocprofiler-sdk, and most library PRs above were merged between
  October 6 and 16, and TheRock registered the target on October 18. The
  trace decoder, hipTensor, and the CK completion landed over the following
  two weeks; they were not needed for the first build-only registration.
- If a fix is needed before the next bump, it can be carried temporarily as a
  patch under `patches/amd-mainline/<project>/`, as
  [TheRock#7007](https://github.com/ROCm/TheRock/pull/7007) did for two
  accepted rocm-systems fixes. New patches are strongly discouraged; see
  [`patches/README.md`](/patches/README.md). Remove the patch once the
  submodule pin includes the fix.
- During this validation, QA can vet the internal build before the target is
  enabled in public CI.

## Enabling the target in TheRock

The first TheRock PR should be **build-only**. For gfx1250 that was
[TheRock#5744](https://github.com/ROCm/TheRock/pull/5744); for gfx117x it was
[TheRock#8840](https://github.com/ROCm/TheRock/pull/8840), a smaller PR that
touched only four files: `cmake/therock_amdgpu_targets.cmake`,
`amdgpu_family_matrix.py`, `configure_ci_labels.py`, and `SUPPORTED_GPUS.md`.
Use it as the minimal template.

### 1. Register the target

Add a `therock_add_amdgpu_target()` call to
[`cmake/therock_amdgpu_targets.cmake`](/cmake/therock_amdgpu_targets.cmake).
This file is the source of truth for valid targets and families. All
`THEROCK_AMDGPU_FAMILIES` and `THEROCK_AMDGPU_TARGETS` validation, per-project
target filtering, and the default test target list derive from it.

```cmake
# gfx125X family
therock_add_amdgpu_target(gfx1250 "AMD Instinct MI450/MI450X/MI455X CDNA" FAMILY dcgpu-all gfx125X-all gfx125X-dcgpu)
```

- Follow the existing family naming: `gfx<major><minor>X-all` plus a class
  family (`-dcgpu`, `-dgpu`, or `-igpu`), and the matching broad family
  (`dcgpu-all`, `dgpu-all`, or `igpu-all`).

- Use `EXCLUDE_TARGET_PROJECTS` for each subproject that does not build for the
  target yet. Link a tracking issue for every entry; the list is for bring-up
  workarounds and should be empty for a fully supported target. gfx1170 and
  gfx1171 were registered excluding hipSPARSELt, rccl, and rccl-tests:

  ```cmake
  therock_add_amdgpu_target(gfx1170 "AMD gfx1170 iGPU" FAMILY igpu-all gfx117X-all gfx117X-igpu
    EXCLUDE_TARGET_PROJECTS
      hipSPARSELt # https://github.com/ROCm/TheRock/issues/2042
      rccl # https://github.com/ROCm/TheRock/issues/150
      rccl-tests
  )
  ```

- Validate locally:

  ```bash
  cmake -B build -GNinja . -DTHEROCK_AMDGPU_FAMILIES=gfx125X-dcgpu
  cmake --build build
  python -m pytest build_tools/tests/cmake_amdgpu_targets_test.py
  ```

### 2. Add the family to the CI matrix

Add an entry to
[`build_tools/github_actions/amdgpu_family_matrix.py`](/build_tools/github_actions/amdgpu_family_matrix.py).
There are two common starting points:

- **Explicit-only** (`amdgpu_family_info_matrix_explicit_only`): never built
  automatically; only when requested by `workflow_dispatch`. Use this when
  upstreaming is not finished or the monorepo bumps have not caught up yet.
  gfx117X started here with the comment "To be moved to nightly once
  upstreaming is complete and R-S, R-L is bumped". PR labels cannot select an
  explicit-only family; see [Add CI labels](#3-add-ci-labels) for how to
  validate it at each stage.
- **Nightly build-only** (`amdgpu_family_info_matrix` with
  `builds_on_trigger: ["nightly"]`): built on the nightly schedule with no
  per-PR cost. gfx1250 started here.

A build-only entry has no test runner and fetches no test targets:

```python
"gfx125x": {
    "linux": {
        # No hardware available for testing yet; build-only.
        "test-runs-on": "",
        "family": "gfx125X-dcgpu",
        "fetch-gfx-targets": [],
        "build_variants": ["release"],
        "bypass_tests_for_releases": True,
        "builds_on_trigger": ["nightly"],
        "tests_on_trigger": [],
    },
},
```

Leave out the `windows` key unless Windows builds are wanted. Run the matrix
tests after editing:

```bash
python -m pytest build_tools/github_actions/tests/amdgpu_family_matrix_test.py \
  build_tools/github_actions/tests/configure_multi_arch_ci_test.py
```

To build the new family on demand, dispatch the `multi_arch_ci.yml` workflow
from the PR branch, so that it uses the matrix entry from the branch. Set
`linux_amdgpu_families` (for example `gfx125x`), and `windows_amdgpu_families`
if the entry has a `windows` key. This is the way to run CI for an explicit-only
family, and it works for families in the main matrix too. Other labels can be
passed through the `pr_labels` input as a comma-separated list, for example
`ci:skip-pytorch`.

gfx117x followed the explicit-only path and was promoted in two small PRs:

1. [TheRock#8840](https://github.com/ROCm/TheRock/pull/8840) added the family to
   `amdgpu_family_info_matrix_explicit_only` for Linux and Windows, with empty
   `test-runs-on` and `builds_on_trigger: []`.
1. [TheRock#9404](https://github.com/ROCm/TheRock/pull/9404), two days later,
   moved it into the main `amdgpu_family_info_matrix` with
   `builds_on_trigger: ["submodule_bump", "nightly"]`, no automatic tests, and
   PyTorch and JAX tests disabled through `disabled_framework_tests`, and wired
   in the runner labels for later manual test runs.

Promote an explicit-only family as soon as the component PRs are merged and the
build is green, so that submodule bumps start catching regressions for the new
target.

### 3. Add CI labels

Add opt-in labels for the family in
[`build_tools/github_actions/configure_ci_labels.py`](/build_tools/github_actions/configure_ci_labels.py):
`ci:<family>` for build and test, plus `ci:build:<family>` and
`ci:test:<family>` for build-only or test-only opt-in. See
[CI Behavior Manipulation](./ci_behavior_manipulation.md) for how the labels
are used. gfx117x added `ci:gfx117X-all` in
[TheRock#8840](https://github.com/ROCm/TheRock/pull/8840).

The labels must also exist in the GitHub repository before they can be applied
to a PR. `configure_ci_labels.py` defines them, and its `--create` option
creates the missing ones.

CI turns a label into a matrix key by lowercasing it and dropping the `ci:`
prefix and everything from the first `-`, so `ci:gfx117X-all` selects the
`gfx117x` entry in `amdgpu_family_matrix.py`. The name has to match the key.

Whether a label works on a PR depends on where the family's matrix entry is:

| Matrix entry                                  | `ci:<family>` on a PR                                                                                                                                                                                                                                              | How to validate                                                                                               |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| `amdgpu_family_info_matrix_explicit_only`     | Not usable. The setup job fails with `Unknown GPU families`, because only `workflow_dispatch` runs know about explicit-only families.                                                                                                                              | Dispatch `multi_arch_ci.yml` from the PR branch with `linux_amdgpu_families` (and `windows_amdgpu_families`). |
| `amdgpu_family_info_matrix`, no test runner   | Usable, even if the family is not built on presubmit. The label adds the family to the PR's builds. `ci:build:<family>` gives the same build-only result. `ci:test:<family>` still needs a build label, and is then ignored with a warning, as there is no runner. | Add the label to the PR.                                                                                      |
| `amdgpu_family_info_matrix`, with test runner | `ci:<family>` builds and tests, even if `tests_on_trigger` does not include presubmit. `ci:test:<family>` also needs a build label (`ci:<family>` or `ci:build:<family>`), otherwise the setup job fails.                                                          | Add the label to the PR.                                                                                      |

For gfx117x, `ci:gfx117X-all` was added together with the explicit-only entry in
[TheRock#8840](https://github.com/ROCm/TheRock/pull/8840). With the current CI
code it could not select the family on a PR until
[TheRock#9404](https://github.com/ROCm/TheRock/pull/9404) moved the entry into
the main matrix. Promoting the entry early, as recommended above, is what makes
the labels usable.

### 4. Update supporting metadata

- [`SUPPORTED_GPUS.md`](/SUPPORTED_GPUS.md): add a row with "Build Passing".
  Mark "Sanity Tested" only after a target-specific test job or manual QA
  passes ([TheRock#8523](https://github.com/ROCm/TheRock/pull/8523)).
- PyTorch: if upstream PyTorch does not support the target yet, exclude the
  family in
  [`build_tools/github_actions/configure_pytorch_release_matrix.py`](/build_tools/github_actions/configure_pytorch_release_matrix.py)
  using `UNSUPPORTED_AMDGPU_FAMILIES` (family level) or
  `EXCLUDED_IMPLICIT_TARGETS` (keeps a target out of family expansion while
  still allowing explicit selection). See [Frameworks](#frameworks). gfx117x did
  not do this in its first PR, and the Linux PyTorch wheel nightlies failed
  after it joined the nightly matrix, because PyTorch's bundled
  composable_kernel had no gfx117 support
  ([TheRock#9414](https://github.com/ROCm/TheRock/pull/9414) added the
  exclusion). Add the exclusion in the same change that adds the family to a
  nightly or submodule-bump build.
- Python package indexes: add the per-target device packages to
  [`build_tools/packaging/python/rocm_whl_next_ownership.yaml`](/build_tools/packaging/python/rocm_whl_next_ownership.yaml)
  (`rocm-sdk-device-<target>`, and `amd-torch-device-<target>` and
  `amd-torchvision-device-<target>` once PyTorch is enabled). Without these
  entries the aggregate `/rocm/whl-next/` index returns 404 for the new device
  packages and `pip install rocm[device-all]` breaks
  ([TheRock#9439](https://github.com/ROCm/TheRock/pull/9439)).

## Ramping up CI, testing, and packaging

After the build-only PR, coverage is widened in steps. Each step is a separate,
small PR. The gfx1250 order is shown as the reference.

### Build coverage

1. Nightly builds only (at registration). gfx117x added `submodule_bump` to
   nightly two days after registration
   ([TheRock#9404](https://github.com/ROCm/TheRock/pull/9404)).
1. Presubmit and postsubmit builds once the build is stable
   ([TheRock#7924](https://github.com/ROCm/TheRock/pull/7924) for gfx1250): add
   `presubmit`, `postsubmit`, and `submodule_bump` to `builds_on_trigger`.
1. Sanitizer variants
   ([TheRock#7925](https://github.com/ROCm/TheRock/pull/7925),
   [#8614](https://github.com/ROCm/TheRock/pull/8614)): add `host-asan`
   variants to `build_variants`. If the target needs `:xnack+` for device
   ASAN, add it to the target list in
   [`cmake/therock_sanitizers.cmake`](/cmake/therock_sanitizers.cmake).
   gfx1250 has xnack on by default and kept host-only ASAN.

### Test coverage

Tests need hardware runners. Runner labels come from the external
[therock-ci-config](https://github.com/ROCm/therock-ci-config) and are overlaid
on the local matrix entry.

1. Set `test-runs-on` to the runner label and `fetch-gfx-targets` to the
   concrete targets (for example `["gfx1250"]`).
1. Exclude component tests that are known to fail, before turning tests on.
   This "layered" approach keeps the signal green
   ([TheRock#8601](https://github.com/ROCm/TheRock/pull/8601)). The places to
   update are:
   - [`build_tools/github_actions/fetch_test_configurations.py`](/build_tools/github_actions/fetch_test_configurations.py):
     add the family to a component's `exclude_family`, with a comment
     explaining the failure.
   - Per-test ignore lists in
     [`test_executable_scripts/`](/build_tools/github_actions/test_executable_scripts/),
     such as `test_hiptests.py` and `test_runner.py`.
   - Sanity tests in [`tests/test_rocm_sanity.py`](/tests/test_rocm_sanity.py)
     and tool output in
     [`build_tools/print_driver_gpu_info.py`](/build_tools/print_driver_gpu_info.py).
   - Link a tracking issue from each exclusion and keep test exclusions
     consistent with `EXCLUDE_TARGET_PROJECTS`
     ([TheRock#6894](https://github.com/ROCm/TheRock/pull/6894)).
1. Enable tests on a limited trigger first. gfx1250 used
   `tests_on_trigger: ["nightly"]` with `test_type_for_family: "quick"`
   because runner supply was limited
   ([TheRock#8772](https://github.com/ROCm/TheRock/pull/8772)). A PR that
   re-enabled a large batch of component tests at once was reverted the same
   day ([TheRock#8773](https://github.com/ROCm/TheRock/pull/8773),
   [#8814](https://github.com/ROCm/TheRock/pull/8814)), which is why enabling
   component tests a few at a time is recommended.
1. Burn down the exclusions as component fixes land, then update
   `SUPPORTED_GPUS.md`.

gfx117x test bring-up, for comparison, after the build-only registration:

- [TheRock#9396](https://github.com/ROCm/TheRock/pull/9396): keep gfx117X (and
  gfx125X) out of the `ci:run-all-archs` test runs, because their runners are a
  controlled, nightly-only environment.
- [TheRock#9917](https://github.com/ROCm/TheRock/pull/9917) and
  [#10128](https://github.com/ROCm/TheRock/pull/10128): skip hipSPARSELt and
  rocRoller tests on gfx117X.
- [TheRock#10151](https://github.com/ROCm/TheRock/pull/10151): force the quick
  test tier on the gfx117X runners (`test_type_for_family: "quick"`), instead of
  stretching timeouts. Memory-heavy suites were being killed on the limited
  runners, which gave a timeout rather than a signal.

Monorepo CI: rocm-systems and rocm-libraries run TheRock's pipeline at a pinned
TheRock commit (see the `TheRock ref` comment at the top of their
`.github/workflows/therock-multi-arch-ci.yml`). Their CI cannot build or test
the new family until that pin is bumped past the TheRock enablement PR. During
the MI455 bring-up, an external family override let rocm-systems run the
gfx125X family before TheRock enabled it by default
([TheRock#6227](https://github.com/ROCm/TheRock/pull/6227)).

### Packaging

For a new target, per-target packages, Python device extras, and tarballs are
named after the target automatically. Two pieces of metadata still need to
know about the target, and both were missed at first for gfx117x:

- `rocm_bootstrap/targets.py` in rocm-systems
  ([rocm-systems#13969](https://github.com/ROCm/rocm-systems/pull/13969)), see
  phase 2.
- `rocm_whl_next_ownership.yaml` in TheRock
  ([TheRock#9439](https://github.com/ROCm/TheRock/pull/9439), then
  [#10532](https://github.com/ROCm/TheRock/pull/10532) to publish the packages
  to the remaining release streams). New device packages are limited to the dev
  and nightly streams at first.

## Frameworks

Framework support depends on upstream framework repositories, so it trails
ROCm enablement.

- **PyTorch**: upstream the target to the ROCm/pytorch release branches, then
  remove the family from the exclusions in
  `configure_pytorch_release_matrix.py`, one PyTorch ref at a time. For
  gfx1250: ROCm/pytorch#3346, then
  [TheRock#6122](https://github.com/ROCm/TheRock/pull/6122) (release/2.11),
  [#6735](https://github.com/ROCm/TheRock/pull/6735) (release/2.12 and
  nightly), and [#7160](https://github.com/ROCm/TheRock/pull/7160)
  (release/2.13). For gfx117x, the family was excluded from PyTorch builds
  first ([#9414](https://github.com/ROCm/TheRock/pull/9414), on October 21),
  then PyTorch builds and tests were enabled for release/2.13, 2.14, 2.15, and
  nightly on Linux and Windows
  ([#9691](https://github.com/ROCm/TheRock/pull/9691), on November 17), which
  also added the `amd-torch-device-*` packages to the aggregate index.
- **JAX**: disable per family with `disabled_framework_tests` in the matrix
  entry until supported. gfx117x still has JAX disabled.

## Reference: gfx1250 timeline

| Date (2026)  | Repository     | Change                                                                                                                                                                                                              |
| ------------ | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Mar 18       | TheRock        | Compiler bump with gfx1250 stepping defaults                                                                                                                                                                        |
| Apr 14 to 22 | rocm-libraries | rocBLAS, Tensile, TensileLite StreamK, mxDataGenerator                                                                                                                                                              |
| Apr 16 to 17 | rocm-systems   | HIP headers and CLR runtime ([#5084](https://github.com/ROCm/rocm-systems/pull/5084), [#5020](https://github.com/ROCm/rocm-systems/pull/5020)); RCCL ([#5033](https://github.com/ROCm/rocm-systems/pull/5033))      |
| Apr 20 to 29 | rocm-systems   | rocprofiler-systems, rocprofiler-compute, trace decoder, aqlprofile, rocprofiler-sdk                                                                                                                                |
| May 1        | rocm-systems   | rocminfo model fix ported from NPI                                                                                                                                                                                  |
| May 15 to 31 | rocm-libraries | composable_kernel, hipTensor, MIOpen, rocWMMA, rocPRIM family, rocSOLVER, rocSPARSE                                                                                                                                 |
| May 29       | rocm-systems   | rocSHMEM                                                                                                                                                                                                            |
| Jun 1 to 10  | rocm-libraries | rocFFT and hipFFT default targets; rocRoller                                                                                                                                                                        |
| Jun 16       | TheRock        | Target registered, nightly build-only ([#5744](https://github.com/ROCm/TheRock/pull/5744)); compiler fix for rocWMMA ([#5839](https://github.com/ROCm/TheRock/pull/5839))                                           |
| Jun 25       | TheRock        | PyTorch release/2.11 enabled ([#6122](https://github.com/ROCm/TheRock/pull/6122))                                                                                                                                   |
| Sep 8 to 10  | TheRock        | Presubmit builds ([#7924](https://github.com/ROCm/TheRock/pull/7924)); ASAN variants ([#7925](https://github.com/ROCm/TheRock/pull/7925))                                                                           |
| Sep 18 to 23 | TheRock        | `gfx1250-strict` explicit builds and package ownership ([#8280](https://github.com/ROCm/TheRock/pull/8280), [#8281](https://github.com/ROCm/TheRock/pull/8281), [#8377](https://github.com/ROCm/TheRock/pull/8377)) |
| Sep 28 to 29 | TheRock        | `SUPPORTED_GPUS.md` updated; layered test exclusions ([#8601](https://github.com/ROCm/TheRock/pull/8601))                                                                                                           |
| Oct 6        | TheRock        | Nightly tests enabled ([#8772](https://github.com/ROCm/TheRock/pull/8772))                                                                                                                                          |
| Oct 30       | TheRock        | `gfx1250-strict` added to broad families ([#8350](https://github.com/ROCm/TheRock/pull/8350))                                                                                                                       |

## Reference: gfx117x timeline

The component PRs for this bring-up are labeled `gfx117x-upstreaming`. Merged
PRs:
[rocm-systems](https://github.com/ROCm/rocm-systems/issues?q=state%3Amerged+label%3Agfx117x-upstreaming)
and
[rocm-libraries](https://github.com/ROCm/rocm-libraries/issues?q=state%3Amerged+label%3Agfx117x-upstreaming).

| Date (2026)  | Repository     | Change                                                                                                                                                                                                                                                                  |
| ------------ | -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Oct 6 to 7   | rocm-systems   | ROCdbgapi ([#12805](https://github.com/ROCm/rocm-systems/pull/12805)); ROCr and CLR ([#11977](https://github.com/ROCm/rocm-systems/pull/11977))                                                                                                                         |
| Oct 12 to 13 | rocm-systems   | rocDecode and rocJPEG ([#13289](https://github.com/ROCm/rocm-systems/pull/13289)); rocprofiler-sdk and aqlprofile ([#11995](https://github.com/ROCm/rocm-systems/pull/11995)); rocprofiler-systems ([#13343](https://github.com/ROCm/rocm-systems/pull/13343))          |
| Oct 13 to 16 | rocm-libraries | hipBLASLt, rocBLAS, Tensile, origami, rocRoller, rocRAND, rocWMMA, MIOpen, composable_kernel, and the primitives, solver, and sparse libraries                                                                                                                          |
| Oct 15       | rocm-systems   | kfdtest platform filters ([#12795](https://github.com/ROCm/rocm-systems/pull/12795))                                                                                                                                                                                    |
| Oct 18       | TheRock        | Target registered, explicit-only builds, labels, `SUPPORTED_GPUS.md` ([#8840](https://github.com/ROCm/TheRock/pull/8840))                                                                                                                                               |
| Oct 20       | TheRock        | Moved to nightly and submodule-bump builds ([#9404](https://github.com/ROCm/TheRock/pull/9404))                                                                                                                                                                         |
| Oct 21 to 23 | TheRock        | PyTorch wheel builds excluded ([#9414](https://github.com/ROCm/TheRock/pull/9414)); aggregate index entries ([#9439](https://github.com/ROCm/TheRock/pull/9439)); test runs controlled ([#9396](https://github.com/ROCm/TheRock/pull/9396))                             |
| Oct 21 to 27 | both monorepos | Trace decoder ([rocm-systems#13921](https://github.com/ROCm/rocm-systems/pull/13921)), hipTensor ([rocm-libraries#14061](https://github.com/ROCm/rocm-libraries/pull/14061)), CK completion ([rocm-libraries#14262](https://github.com/ROCm/rocm-libraries/pull/14262)) |
| Nov 9        | rocm-systems   | rocm-bootstrap targets ([#13969](https://github.com/ROCm/rocm-systems/pull/13969)), after Windows PyTorch wheel splitting failed                                                                                                                                        |
| Nov 17       | TheRock        | PyTorch builds and tests enabled on release/2.13 to 2.15 and nightly ([#9691](https://github.com/ROCm/TheRock/pull/9691))                                                                                                                                               |
| Nov 25       | TheRock        | Quick test tier forced on the runners ([#10151](https://github.com/ROCm/TheRock/pull/10151))                                                                                                                                                                            |
| Dec 1        | rocm-systems   | RCCL and rccl-tests ([#15006](https://github.com/ROCm/rocm-systems/pull/15006))                                                                                                                                                                                         |
| Dec 7        | TheRock        | Device packages published to the remaining streams ([#10532](https://github.com/ROCm/TheRock/pull/10532))                                                                                                                                                               |

## Checklist

Upstreaming (in order):

- [ ] Internal true mock PRs reviewed (code, IP, and an internal KWS scan) in
  the NPI EMU repositories, not merged, and the program green light received
  before anything is pushed to a public repository.
- [ ] Public upstreaming PRs labeled with one shared target label (for example
  `gfx117x-upstreaming`) so the set can be tracked.
- [ ] Compiler support in ROCm/llvm-project, bumped into TheRock
  `compiler/amd-llvm` (skip if the pinned compiler already supports the
  target).
- [ ] rocm-systems: libhsakmt, kfdtest, ROCr, CLR/HIP, rocminfo, amdsmi,
  `rocm_bootstrap/targets.py`.
- [ ] Debug tools: ROCdbgapi (rocm-systems), then ROCgdb (ROCm/rocgdb).
- [ ] rocm-systems: aqlprofile, rocprofiler-sdk and related profiler tools.
- [ ] rocm-systems: RCCL, rccl-tests, rocSHMEM, rocDecode, rocJPEG.
- [ ] Internal NPI pipeline switched to the public rocm-systems and ROCgdb
  branches.
- [ ] rocm-libraries: shared generators (Tensile, TensileLite, origami,
  mxDataGenerator, rocRoller), then BLAS, primitives, RAND, solver, sparse,
  FFT, rocWMMA, hipTensor, then composable_kernel, MIOpen, hipDNN, then rpp.
- [ ] Manifest updated so rocm-libraries also comes from the public branch.
- [ ] QA vets the internal build before the target is enabled in public CI.
- [ ] TheRock rocm-systems, rocm-libraries, and ROCgdb pins include all of the
  above, or the remaining subprojects are listed in `EXCLUDE_TARGET_PROJECTS`.

TheRock build-only enablement (one PR):

- [ ] `cmake/therock_amdgpu_targets.cmake`: `therock_add_amdgpu_target()` with
  families and any `EXCLUDE_TARGET_PROJECTS`, each linked to an issue.
- [ ] `build_tools/github_actions/amdgpu_family_matrix.py`: explicit-only or
  nightly build-only entry.
- [ ] `build_tools/github_actions/configure_ci_labels.py`: `ci:` labels, created
  in the repository. They select the family on a PR only once its entry is in
  the main matrix; until then, validate with `workflow_dispatch`.
- [ ] `SUPPORTED_GPUS.md`: "Build Passing".
- [ ] `build_tools/github_actions/configure_pytorch_release_matrix.py`:
  exclusions if PyTorch support is not upstream.
- [ ] `build_tools/packaging/python/rocm_whl_next_ownership.yaml`: device
  package entries.
- [ ] Local configure and build with `-DTHEROCK_AMDGPU_FAMILIES=<family>`, and
  the matrix and target unit tests pass.

Follow-up PRs:

- [ ] Move builds to presubmit, postsubmit, and submodule bumps.
- [ ] Sanitizer build variants, and `therock_sanitizers.cmake` if xnack+ is
  required.
- [ ] Test runner label, test exclusions, then enable `tests_on_trigger`.
- [ ] Remove `EXCLUDE_TARGET_PROJECTS` and test exclusions as fixes land.
- [ ] PyTorch per-ref enablement; JAX when supported.
- [ ] Promote an explicit-only family to nightly and submodule-bump builds.
- [ ] Bump the TheRock pin in rocm-systems and rocm-libraries CI.
- [ ] `SUPPORTED_GPUS.md`: "Sanity Tested", then "Release Ready".
