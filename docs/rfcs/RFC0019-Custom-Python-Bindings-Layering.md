---
author: Brian Harrison (bharriso)
created: 2026-06-23
modified: 2026-11-30
status: draft
discussion: https://github.com/ROCm/TheRock/issues/6048
---

# Custom Python Bindings: Layering, Packaging, and Validation

This RFC defines where custom Python bindings for ROCm components live, how they build against the ROCm SDK, and how TheRock packages, validates, and releases them. A custom binding here is a Python package that depends on ROCm's native libraries and that no native library needs in order to build. It applies to any ROCm component with a hand-written Python API, starting with Origami, hipDNN, rocSHMEM, and rocjitsu.

## Summary

- **Where.** Each binding is a standalone Python project in its component's super-repo, at `bindings/python/<package-name>/`, beside the `bindings/fortran/` tree proposed in the RFC0015 update ([TheRock#9433](https://github.com/ROCm/TheRock/pull/9433)). There is no separate bindings repository.
- **What it is.** A canonical Python project that builds on top of its component's installed native library. It is not part of that library's build.
- **How it builds.** `python -m pip install ./bindings/python/<package-name>` builds the binding against an installed ROCm. The binding never rebuilds, bundles, or replaces a ROCm library.
- **How it ships.** TheRock builds the wheel in a separate job after the SDK wheels, from the same source revision, and publishes it to the SDK's Python index. Each wheel depends on the SDK build it was built and validated with, relaxed to a patch-compatible range once promoted to stable. Users install the published wheel; source builds are for developers and system ROCm installs.
- **How it is validated.** Before publishing, TheRock installs the wheel into a fresh environment as a consumer would and checks that it loads the shipped SDK libraries. GPU tests run after publication and gate promotion to stable. Each run records the SDK build, package versions, source revisions, and test inputs.
- **Python versions.** Bindings support every released Python minor version still in the Python Software Foundation release lifecycle. Native extensions use the CPython Stable ABI; where its floor is above the oldest non-end-of-life version, the package covers the gap with per-minor builds, or records an agreed exception for the versions it drops.
- **Rollout.** `bindings/python/` READMEs first, then an Origami pilot behind a feature flag that is off by default, then hipDNN and rocSHMEM independently.

## Background

### ROCm Python packages

| Kind                      | Examples                                                                 | What it is                                                                                    |
| :------------------------ | :----------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------- |
| ROCm SDK wheels           | `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-devel`          | Native ROCm libraries, plus the `rocm_sdk` helper that locates and preloads them.             |
| Generated C API bindings  | `hip-python` ([TheRock#5609](https://github.com/ROCm/TheRock/pull/5609)) | 1:1 wrappers generated from ROCm C headers.                                                   |
| Custom component bindings | `hipdnn-frontend`, `rocm-origami`                                        | Hand-written Python APIs over a component's C++ or higher-level API. The subject of this RFC. |

### Where this fits

ROCm's Python packages take one of four shapes, which set where each builds (adapted from the [staging discussion on TheRock#6050](https://github.com/ROCm/TheRock/pull/6050#discussion_r4648795045)):

1. **Build-time Python packages** that native library builds or later packaging steps use, such as kpack's Python tools, `rocm-bootstrap`, TensileLite's kernel generator, and its `rocisa` extension. They must be available before the step that uses them. Some, such as `rocisa`, are native extensions built against lower-level ROCm libraries.
1. **Native libraries**, built with the build-time packages they need.
1. **Python packages built after the native libraries**: the ROCm SDK wheels that package them, and packages that wrap or load them, such as `hip-python` and custom component bindings.
1. **Standalone Python packages** that nothing in this sequence uses and that use no native ROCm library. They build independently of it.

For each native library, the first three form a sequence: the build-time packages its build and packaging use, then the library, then the Python packages built after it. This RFC covers the custom component bindings in the third shape.

### Why this matters

Today each component builds and ships its Python package its own way, and nothing ties that package to the native libraries ROCm ships. Two defects show the cost:

- **Two copies of Origami in one process.** The Origami Python package compiled its own copy of the Origami library while ROCm shipped `liborigami` separately. A process that loaded both could call into the wrong copy and corrupt its heap. TheRock's tests did not install that Python package, so release-candidate testing found the crash instead.
- **A Python extension inside an SDK wheel.** Building hipDNN's extension as part of the native build ([TheRock#5429](https://github.com/ROCm/TheRock/pull/5429)) shipped a Python-3.12-only extension with a build-machine RPATH in `rocm-sdk-devel`, which broke `rocm-sdk test` on Python 3.13 ([TheRock#5678](https://github.com/ROCm/TheRock/issues/5678)). [TheRock#6425](https://github.com/ROCm/TheRock/pull/6425) removed that build.

The first is a binding that replaces the library under test; the second is a binding commingled with the native build. This RFC rules out both.

### Current state

- **hipDNN:** `projects/hipdnn/python/` has a nanobind extension project (Stable ABI, Python 3.12+) and a separate wheel project with a custom packer. The wheel declares no SDK dependency. TheRock does not build it.
- **Origami:** `shared/origami/python/` is a scikit-build-core project that compiles its own copy of the library by default. [rocm-libraries#10975](https://github.com/ROCm/rocm-libraries/pull/10975) (open) links it against the installed shared `liborigami` instead and renames the package to `rocm-origami`.
- **rocSHMEM:** `python/rocshmem/` in rocm-systems is a standalone Python project (`rocshmem4py`, [rocm-systems#9471](https://github.com/ROCm/rocm-systems/pull/9471)). [TheRock#5638](https://github.com/ROCm/TheRock/pull/5638) (open) packages it inside TheRock's native build, with one wheel per Python minor version.
- Neither super-repo has a `bindings/` directory yet.

## Design principles

**P1. A binding is a canonical Python project.** A standard build backend builds it from its `pyproject.toml`, and it installs with `pip` from its own directory.

**P2. The binding builds on its component; it is not part of it.** The native library builds, installs, and tests without the binding, and has no Python build options. The binding uses only the component's installed headers, CMake packages, and shared libraries.

**P3. ROCm supplies every native library.** The binding links and loads the ROCm it was built against. It never compiles, embeds, or vendors its own copy of a ROCm library.

**P4. Bindings sit next to their component.** Same super-repo and owners, so an API change and its binding update land in the same pull request.

**P5. Release what was tested.** TheRock publishes the wheel it validated, against the SDK it validated, promotes to stable only wheels whose GPU tests passed, and records the evidence.

## Non-goals

- Build-time Python packages, such as kpack's Python tools, `rocm-bootstrap`, TensileLite's kernel generator, and `rocisa`. They can be covered in a follow-up separate from this RFC. This RFC does not change how they build or ship today, including `rocisa` in `rocm-sdk-libraries` ([TheRock#5701](https://github.com/ROCm/TheRock/issues/5701)).
- Standalone Python packages.
- Generated C API bindings (`hip-python`) and Fortran bindings ([RFC0015](./RFC0015-Fortran-Bindings-Split.md)). Generated bindings can use the same `bindings/` tree if [TheRock#5609](https://github.com/ROCm/TheRock/pull/5609) adopts it.
- Bindings in other languages.
- Mandating one binding framework. The choice is the component's, within the Python version policy below.
- A release cadence separate from the SDK.

## Layout and ownership

```text
rocm-libraries/                     # rocm-systems uses the same layout
  projects/hipdnn/                  # native libraries
  shared/origami/
  bindings/
    fortran/<lib>/                  # RFC0015 update
    python/
      README.md                     # points to this RFC
      rocm-origami/
      hipdnn-frontend/
        pyproject.toml
        README.md                   # user documentation
        CMakeLists.txt              # extension build: find_package() against installed ROCm
        src/                        # extension sources and the hipdnn_frontend import package
        tests/
```

- The directory name is the package's `pip install` name (`[project] name`); the import package uses underscores.
- A component may ship several packages, each in its own directory. One project builds both the extension and the wheel.
- The extension finds its component with `find_package(<package> CONFIG REQUIRED)`, never through `add_subdirectory()` or relative paths into the native project.
- The component team owns `bindings/python/<package-name>/` through CODEOWNERS, including its user documentation. TheRock maintainers own the packaging and validation workflows.

### Mixing generated and custom bindings

A custom binding may depend on `hip-python`. When a component needs behavior the generated wrappers lack, in order of preference:

1. Extend `hip-python`, through its generator or override mechanism, if the behavior is general and its owners agree. hipFile did this: its hand-written `rocm.hipfile` wrapper is packaged with its generated bindings in `hip-python`'s `rocm-bindings-systems` wheel.
1. Add a narrow custom extension for only the functions that need it, re-exporting the generated bindings for the rest.
1. Write a full custom binding only when the API is not a C API wrapper, as with hipDNN's graph API.

The custom package owns the user-facing import and ROCm initialization, and follows the same validation.

## Building and loading

### Source builds

Developers, and users with a system ROCm, build from the checkout. The build finds ROCm through `CMAKE_PREFIX_PATH`, which `pip` passes into its isolated build:

```sh
# Against ROCm SDK wheels (indexes and device extras: RELEASES.md)
python -m pip install "rocm[libraries,devel]"
ROCM_SDK_VERSION="$(rocm-sdk version)" CMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  python -m pip install ./bindings/python/hipdnn-frontend

# Against a system ROCm
CMAKE_PREFIX_PATH=/opt/rocm python -m pip install ./bindings/python/hipdnn-frontend
```

The build fails if the component, or a compatible version of it, is missing.

### ROCm metadata and loading

A build against SDK wheels receives the SDK version through `ROCM_SDK_VERSION`, set from `rocm-sdk version`, as in the example above; TheRock's binding wheel job (see [Build](#build)) always sets it. With it, the build adds:

- an install requirement on that SDK (see [Release](#release)), following [`python_packaging.md`](../packaging/python_packaging.md);
- `device-<target>` extras that forward to the matching `rocm` device wheels, so users select device code the same way as for the SDK;
- a generated `_rocm_init.py` that calls `rocm_sdk.initialize_process()` before the extension is imported, preloading every SDK library the extension links or loads at runtime, because SDK wheel libraries are not on the loader's search path.

Without it, the build adds none of these, and the package loads ROCm from the system loader path, which for a tarball install means setting `LD_LIBRARY_PATH`.

In both cases, extensions carry only `$ORIGIN`-relative RPATHs, and wheel repair tools must not copy ROCm libraries into the wheel. Library-resolution problems, such as [TheRock#10078](https://github.com/ROCm/TheRock/issues/10078), are fixed in shared TheRock tooling, not in per-package wheel repair scripts such as the PyTorch one proposed in [TheRock#10094](https://github.com/ROCm/TheRock/pull/10094). The Origami pilot is where these fixes get tested.

### Python versions

- Bindings support every released Python minor that has not reached end of life in the [Python release lifecycle](https://devguide.python.org/versions/). At this revision that is 3.11 through 3.15; 3.11 reaches end of life in 2027-10.
- Native extensions use the CPython Stable ABI (`abi3`): one wheel per platform covers every minor at or above the extension's Stable ABI floor. Where the floor is above the oldest supported minor, as nanobind's 3.12 floor is today, the package adds a per-minor wheel for each supported minor below the floor until that minor reaches end of life, unless it has an exception.
- A package that drops a supported minor records an exception agreed with TheRock maintainers. Pure-Python packages need no per-minor builds.
- `Requires-Python` states the oldest minor the package ships, and the wheel tags match the extension. CI tests each supported minor from that version up.

## Packaging and validation in TheRock

```text
super-repo revision + patches
  └─► native build ─► SDK wheels ─► binding wheel build ─► CPU checks ─► publish
                                                                         └─► GPU tests ─► promote to stable
```

Build-time Python packages do not go through the binding wheel build; they build and ship as they do today (see [Non-goals](#non-goals)).

### Build

- Binding wheel jobs use the SDK wheels built in the same run, from native artifacts of the same revision or reused ones whose native inputs are unchanged ([TheRock#7782](https://github.com/ROCm/TheRock/issues/7782), [TheRock#8651](https://github.com/ROCm/TheRock/issues/8651)); reuse records both revisions. A binding job can be rerun without rerunning the native build.
- There is one job per binding package and ABI tag: `abi3`, plus one per supported Python minor below the Stable ABI floor that the package ships. Job selection runs only the jobs whose component or binding sources changed, except in nightly and prerelease builds, which run every enabled binding job because each wheel pins the exact SDK build.
- Binding wheels carry no device code of their own. ROCm device code reaches users through the `rocm-sdk-device-*` wheels and the binding's `device-<target>` extras. A binding that needs to ship its own device code requires kpack splitting for binding wheels, which TheRock adds when the first such binding needs it.
- A feature flag ([`flags.md`](../development/flags.md)), off by default, gates the jobs during rollout. Once it is on, super-repo pull request CI runs the binding jobs for changed components, and a failure blocks the merge.

### Validate

Validation follows the timing of TheRock's multi-arch PyTorch releases ([gating releases](https://github.com/ROCm/TheRock/tree/main/external-builds/pytorch#gating-releases-with-pytorch-tests)): wheels publish without a staging step, and GPU tests run after publication, because GPU runner queues can be long and host and device wheels publish as one unit. CPU checks run before publishing. Unlike PyTorch, where post-publish tests are only a signal, GPU results here gate promotion to stable.

Before publishing, on CPU runners, for every platform and Python version the wheel claims:

1. **Consumer install.** In a fresh environment with no system ROCm on the loader path, install the wheel with a device extra and let `pip` resolve the SDK wheels. The resolved SDK must be the one the run built or selected.
1. **No conflicts.** The binding wheel installs no file an SDK wheel owns, no SDK wheel contains a copy of the binding, and the binding wheel contains no device code.
1. **Shipped libraries.** Import the package and confirm the loaded native libraries come from the SDK wheels. A bundled or substituted copy fails.
1. **CPU tests.** Run the binding's tests that need no GPU.

After publication, GPU runners run the binding's GPU tests for the targets that TheRock's release testing covers, following [`amdgpu_family_matrix.py`](../../build_tools/github_actions/amdgpu_family_matrix.py), including its release-test bypasses. Their results are reported with the run and gate promotion to stable.

Each run records the SDK build, SDK and binding package versions, source revisions with patches, wheel digests, Python version and environment, loaded library paths and versions, test inputs, and results. The record is stored with the run's artifacts.

### Release

- **Version.** The binding's version plus a local label for its SDK build, from TheRock's version scripts ([`versioning.md`](../packaging/versioning.md)), for example `0.2.0+rocm10.1.0a20261119`.
- **Dependency.** Nightly and prerelease wheels pin the exact SDK build they were built and validated with, `rocm[libraries]==<SDK version>`, and check the same version at import. Installing one installs the matching SDK wheels, or moves an existing install to that build, so two packages install together only when they share an SDK build.
- **Stable releases.** Promotion to stable rewrites the pin to a patch-compatible range (`~=X.Y.Z`) and the import check to `X.Y.*`, as TheRock's promotion tooling already does for some SDK-dependent wheels, so later SDK patch and post releases work without a rebuild. Because promotion rewrites the wheel's metadata, the release records the validated wheel's digest next to the promoted one.
- **Index.** Binding wheels publish as separate wheels to the same per-channel Python index as the SDK wheels ([`RELEASES.md`](../../RELEASES.md)), after passing the CPU checks, in the same release as the SDK wheels they depend on.
- **Cadence.** Every SDK build ships its bindings, rebuilt for it. TheRock releases continuously, so a native change that breaks its binding is a build break, fixed by the component team in the same pull request.

## Rollout

1. **Directory setup.** Add `bindings/python/README.md`, pointing to this RFC, in `rocm-libraries` and `rocm-systems`.

1. **Origami pilot.** Move Origami's Python package to `bindings/python/rocm-origami/` as its own project that finds the installed shared `liborigami` with `find_package()`, rejects a static one, and loads ROCm as described above. It takes the installed-library path from rocm-libraries#10975; Origami's build-from-source mode stays out of the binding. Then take the wheel through TheRock's release path, adding the `ROCM_SDK_VERSION` build input and `device-*` extras first:

   1. Build the wheel locally.
   1. Build it in CI and upload it to the run's artifact bucket, following [`workflow_outputs.md`](../development/workflow_outputs.md).
   1. Publish nightlies to the central release indexes with [`publish_rocm_to_release_buckets.py`](../../build_tools/github_actions/publish_rocm_to_release_buckets.py), with the package added to [`rocm_whl_next_ownership.yaml`](../../build_tools/packaging/python/rocm_whl_next_ownership.yaml). This needs a package classification for binding wheels in TheRock's upload and release tooling, which today accepts only core, PyTorch, and JAX packages and files any `rocm`-prefixed name, such as `rocm-origami`, as core.
   1. Promote from prerelease to stable with [`promote_packages.py`](../../build_tools/packaging/promote_packages.py) and [`upload_release_packages.py`](../../build_tools/packaging/upload_release_packages.py), extended to support binding wheels and their device extras.

   The pilot is done when:

   - Origami installs with `pip` from its directory against an installed SDK without rebuilding or replacing `liborigami`;
   - TheRock builds, validates, and publishes its wheel with the matching SDK, with provenance recorded, and promotes it to stable after its GPU tests pass;
   - Origami's coverage of supported Python minors below its Stable ABI floor is decided: per-minor wheels, or an exception for the minors it drops; and
   - the [Building Python Based Projects](../packaging/python_packaging.md#building-python-based-projects) section of `python_packaging.md` covers ROCm subprojects with bindings as well as frameworks, links back to this RFC, and lets the next component follow without new design work.

After the pilot, these proceed independently:

- **hipDNN** moves `projects/hipdnn/python/` to `bindings/python/hipdnn-frontend/` as one project and retires its custom packer.
- **rocSHMEM** moves `python/rocshmem/` to `bindings/python/rocshmem4py/`, and [TheRock#5638](https://github.com/ROCm/TheRock/pull/5638) moves its wheel build out of the native build into the binding job, building one `abi3` wheel plus a `cp311` wheel until Python 3.11 reaches end of life, unless an exception to drop 3.11 is agreed.
- **Other components** adopt the layout as they add bindings. Maintainers review the first layouts closely in code review.

## Stakeholders

Agreement is needed from the owners of Origami, hipDNN, rocSHMEM, rocjitsu, and `hip-python`; ROCm Core; and TheRock build, CI, and release.

## Open questions

- **Import namespace.** Whether custom bindings use their own top-level import packages or the shared `rocm.*` namespace that `hip-python` keeps open is settled with the `hip-python` owners.

## Alternatives considered

**A separate `rocm-bindings` repository.** Binding updates would land after the native change, in another repository, and an independent release channel would validate bindings against past SDK releases rather than the SDK they ship with, which is the gap the Origami defect fell through.

**Bindings in the native build.** It puts Python version policy in the native build, and it leaked an extension into an SDK wheel (see [Why this matters](#why-this-matters)).

**Self-contained wheels.** Bundling the native library loads a second copy beside the SDK's, which is the Origami defect.

**Other SDK dependency modes.** An environment variable that points a published wheel at a system ROCm adds a second, unvalidated loading path. A wheel with no declared SDK dependency hides the requirement from `pip` until import. System-ROCm users build from source instead.

**Stable ABI only, with its floor as the minimum Python version.** One wheel per platform, but it drops supported Python versions that frameworks still support, such as 3.11 for PyTorch, wherever the binding framework's Stable ABI floor is higher, as nanobind's 3.12 floor is.

**Separate extension and wheel projects.** With `pip` building the extension and the wheel from one project, a split adds a handoff for no benefit.

## Related documents

- [RFC0008: Multi-Arch Packaging](./RFC0008-Multi-Arch-Packaging.md) and [RFC0012: Repo Structure](./RFC0012-Repo-Structure.md): device wheels and Python indexes.
- [RFC0015](./RFC0015-Fortran-Bindings-Split.md) and its update [TheRock#9433](https://github.com/ROCm/TheRock/pull/9433): Fortran bindings and the `bindings/` tree.
- [`python_packaging.md`](../packaging/python_packaging.md) and [`versioning.md`](../packaging/versioning.md): SDK wheels, `rocm-sdk`, and version formats.

## Revision history

- 2026-06-23: Initial draft (Brian Harrison).
- 2026-08-06: Address review feedback: Python package background, release channel, mixing generated and custom bindings (Brian Harrison).
- 2026-10-01: Merge `main`; number as RFC0017 (Brian Harrison).
- 2026-11-19: Replace the `rocm-bindings` repository with `bindings/python/<package-name>/` in each super-repo, per review on [TheRock#6050](https://github.com/ROCm/TheRock/pull/6050). TheRock builds, validates, and publishes binding wheels after the SDK, following its SDK-dependent wheel versioning and promotion. Add validation, provenance, and the Stable ABI policy. Name Origami as the pilot (Brian Harrison).
- 2026-11-19: Merge `main`; renumber as RFC0019, since RFC0017 is claimed by another open pull request and RFC0019 is not on `main` or claimed by one (Brian Harrison).
- 2026-11-20: Address review on [TheRock#6050](https://github.com/ROCm/TheRock/pull/6050): CPU checks gate publication and GPU tests gate promotion to stable, for the targets TheRock's release testing covers; binding wheels carry no device code of their own; the Stable ABI floor is the minimum Python version, with per-minor builds below it only by exception, closing the Python open question; release tooling sequence for the pilot; shared library-resolution fixes; `_rocm_init.py` preloads every SDK library the extension uses; packaging guidance in `python_packaging.md` as a pilot exit criterion; generated bindings may use `bindings/` if TheRock#5609 adopts it (Brian Harrison).
- 2026-11-22: Address review on [TheRock#6050](https://github.com/ROCm/TheRock/pull/6050): narrow the scope to Python packages that depend on ROCm's native libraries and that no native library needs in order to build; describe the four shapes of ROCm Python packages; move TensileLite and `rocisa` out of scope, leaving build-time Python packages to a separate follow-up; nightly and prerelease builds run every enabled binding job; update the hipFile example to its wrapper in `hip-python` (Brian Harrison).
- 2026-11-30: Address review on [TheRock#6050](https://github.com/ROCm/TheRock/pull/6050): bindings support every released, non-end-of-life Python minor; the Stable ABI covers what its floor reaches, per-minor wheels cover supported minors below it, and dropping a supported minor is the exception; record Stable ABI only as a rejected alternative (Brian Harrison).
