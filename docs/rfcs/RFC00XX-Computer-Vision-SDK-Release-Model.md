---
author: Marco Grond (marco-grond)
created: 2026-06-04
modified: 2026-12-03
status: draft
---

# RFC00XX: AMD Computer Vision SDK release model

## Related RFCs

- **RFC0009** — OS packaging requirements: `amdrocm-<package>` naming,
  the `standard`/`asan` package types, and supported distros.
- **RFC0012** — repository structure: stream subdomains, the per-stream
  `rocm/` tree, and the artifact set each expansion publishes. Names
  `computer-vision-sdk/` as a top-level peer of `core/`.
- **RFC00XX (Repository Package)** — the `amdrocm-repo-*` tier packages
  and the repo configuration they install.
- **RFC00XX (ROCm SDK archive packaging)** — not yet landed. CV tarball
  names follow the currently published Core tarball names and will be
  realigned if that RFC lands with a different scheme.
- **RFC00XX (HPC SDK)** — also built on the ROCm Core SDK; the CV SDK
  follows the same structure.

## Overview

The AMD Computer Vision (CV) SDK is a ROCm expansion built **against a
released ROCm Core SDK** from its own repository, `rocm-vision`. It
consumes a published Core SDK (tarball, packages, or wheels) and never
rebuilds or re-publishes Core content. It is opt-in: the default
`amdrocm` meta-package does not pull it in.

Anything not specified here (stream definitions, install prefixes,
package naming, repo layout) is inherited from the Core SDK via RFC0009
and RFC0012.

## 1. Release policy

- **Cadence.** CV releases once per Core `<major.minor>` line on
  `stable`. `dev`, `nightly`, and `rc` CV builds track Core builds as
  defined below. CV does not share Core's schedule, promotion flow, or
  GA date.
- **Streams.** CV publishes to the streams Core currently publishes
  (`dev`, `nightly`, `rc`, `stable`) with Core's retention rules. No
  CV-specific streams. `weekly` is deferred in Core; CV adds it when
  Core does.
- **Versioning.** CV packages carry the version of the Core release they
  are built against. On `stable` that is the line's `X.Y.0` (e.g.
  `10.2.0`). There is no separate CV version. Component API/ABI versions
  stay independent and are tracked in library SONAMEs.
- **Core build selection per stream.**

  | CV stream | Built against                                              | Core dependency            |
  | --------- | ---------------------------------------------------------- | -------------------------- |
  | `dev`     | The Core `dev` build named by the triggering CI run        | Exact Core build version   |
  | `nightly` | The latest Core `nightly` published when the CV run starts | Exact Core build version   |
  | `rc`      | A Core `rc` build (never an unreleased Core)               | Exact Core build version   |
  | `stable`  | The published GA Core `X.Y.0`                              | `>= X.Y.0, < X.(Y+1)` line |

  Each CV build records the exact Core version it consumed (the full
  PEP 440 version, including any `a<date>` or `rc<N>` segment, and the
  Core `therock_manifest.json` commit) in its package metadata, wheel
  metadata, and overlay manifest (section 4).

- **Stable is rebuilt, not promoted.** Stable CV is rebuilt and
  retested against the published GA Core `X.Y.0`. CV `rc` builds gate
  quality only; their binaries are never promoted. Because stable is a
  fresh build, its line-wide Core dependency range is written at build
  time and promotion never rewrites dependency metadata.
- **Compatible Core versions.**
  - `stable`: one CV release, built against Core `X.Y.0`, covers every
    Core patch `X.Y.N` without a rebuild. This requires Core patch
    releases to stay ABI-compatible within a `<major.minor>` line
    (section 6).
  - `dev`/`nightly`/`rc`: CV is valid only against the exact Core build
    it was built against, and its package and wheel dependencies pin
    that build.
  - A new Core `<major.minor>` requires a new CV release.
  - CV-only fixes keep the `X.Y.0` build base and bump the package
    revision (native `<pkgrel>`, wheel and tarball `.postN`).

## 2. Deliverables

Linux only, for the same targets, distros, and streams as the Core SDK.
There is no CV-specific matrix. Only the `standard` package type
(RFC0009) is produced.

| Format                     | First release           |
| -------------------------- | ----------------------- |
| Native packages (deb, rpm) | Required                |
| Overlay tarball            | Required (sections 4–6) |
| Python wheels              | Required                |
| Windows zip / installers   | Deferred (section 6)    |
| Linux installers           | Deferred (section 6)    |
| ASAN variant               | Deferred (section 6)    |

## 3. Contents and dependencies

**Components** (first release, ROCm 10.2): MiVisionX, rocAL, rocCV,
rocPyDecode. The CV SDK team owns this list and reviews it each release.

**Meta-packages.** Mirroring Core's runtime/devel/test split (as
`amdrocm-hpc`, `amdrocm-hpc-sdk`, `amdrocm-hpc-tests` do):

- `amdrocm-vision<X.Y>` — all CV runtime components.
- `amdrocm-vision-sdk<X.Y>` — development content (headers, CMake
  config).
- `amdrocm-vision-tests<X.Y>` — test content.

Each has an unversioned alias (e.g. `amdrocm-vision`) that depends on
the newest versioned package, following Core's convention
(`amdrocm-blas` → `amdrocm-blas8.2`). None is a dependency of the
default `amdrocm` meta-package.

**Component packages** use Core's naming. The suffix is the ROCm
`<major.minor>`, not the component's API version:

```
amdrocm-<component><major.minor>-<version>-<pkgrel>.<arch>.<ext>
e.g. amdrocm-rocal10.2-10.2.0-1.x86_64.rpm
```

They are architecture-agnostic fat binaries carrying code objects for
every supported gfx target, with no per-target package split (section
6).

**Core dependencies (native).** CV packages declare versioned
dependencies on the Core packages they use, e.g. `amdrocm-runtime10.2`,
`amdrocm-rpp10.2`, `amdrocm-decode10.2`. On `stable` the bound is
`>= X.Y.0`, and the `<major.minor>` name suffix keeps resolution within
the line. On `dev`/`nightly`/`rc` the bound is `=` the exact Core build.

**Core dependencies (wheels).** The CV wheels (rocAL, rocCV,
rocPyDecode) take their native dependencies from Core's `rocm-sdk-*`
wheels (`rocm-sdk-core` for rocDecode/rocJPEG, `rocm-sdk-libraries` for
RPP), not from a system ROCm install. All of these Core libraries are
target-neutral, so CV wheels do not need any `rocm-sdk-device-<target>`
wheel. On `stable` the CV wheels require `>= X.Y.0, < X.(Y+1)` on those
wheels. That range is what CV *accepts*; which Core versions are
actually installed is decided by the Core `rocm` selector the user
installs. CV makes no assumption about `.postN` releases of individual
Core wheels: if the selector pins `rocm-sdk-libraries==X.Y.N` (as
`rocm==7.14.0.post1` kept its pins at `7.14.0`), CV uses exactly that.
Whether CV wheels should additionally pick up post-releases that a
selector does not pin is left to the implementation.

**Bundled system dependencies.** Runtime deps the CV libraries need but
Core does not ship (e.g. protobuf, libjpeg-turbo, lmdb, libsndfile,
libtar) ship in a dedicated `amdrocm-vision-sysdeps<X.Y>` package with
private SONAMEs, so they do not collide with host copies. They install
into a CV-owned subdirectory, `lib/rocm_sysdeps/vision/lib/`, never into
Core's `lib/rocm_sysdeps/lib/`. The CV wheels bundle the same deps with
the same private SONAMEs inside the CV wheel's own tree.

**File ownership.** CV shares Core's install prefix (section 4), so the
two must never ship the same path. CV packages and the overlay tarball
may only install:

- CV component libraries, binaries, and their versioned/linker symlinks
  (e.g. `lib/librocal.so*`, `bin/mivisionx_*`).
- CV component include, CMake, and share subdirectories
  (`include/rocal/`, `lib/cmake/rocal/`, `share/rocal/`, …).
- `lib/rocm_sysdeps/vision/`.
- The overlay manifest `share/rocm-vision/manifest.json` (section 4).

CI enforces this: every CV build compares the file list of each CV
package and the overlay tarball against the file list of the Core
packages and Core tarball it was built against, and fails on any
overlapping path, including symlinks. If a later Core starts shipping a
library CV bundles (e.g. libjpeg-turbo), the two copies still live at
distinct paths.

**Library search paths (RPATH).**

- Native packages and overlay tarball (shared prefix):
  - Libraries: `$ORIGIN:$ORIGIN/rocm_sysdeps/lib:$ORIGIN/rocm_sysdeps/vision/lib`
  - Binaries: `$ORIGIN/../lib:$ORIGIN/../lib/rocm_sysdeps/lib:$ORIGIN/../lib/rocm_sysdeps/vision/lib`
- Wheels: Core libraries live in separate `rocm-sdk-*` directories under
  site-packages, so the prefix RPATHs above do not apply. CV Python
  modules locate Core libraries by calling
  `rocm_sdk.initialize_process(preload_shortnames=[...])` (e.g. `rpp`,
  `rocdecode`, `rocjpeg`) before loading their native extensions, and
  locate bundled sysdeps through an `$ORIGIN`-relative RPATH inside the
  CV wheel.
- Verification: CV CI must import every shipped CV Python module in a
  clean Linux environment (fresh container, no `/opt/rocm`, no
  `LD_LIBRARY_PATH`) where the documented wheels are the only ROCm
  installation. A release is blocked if any import fails.

## 4. Installation

- **Native packages.** CV installs into the standard Core prefix (the
  `/opt/rocm/core-<major.minor>` tree). This keeps one ROCm prefix for
  users and build systems, and matches the overlay tarball layout, so
  the same RPATHs serve both. Collisions are prevented by the file
  ownership rules in section 3. Use the version-qualified name to match
  the installed Core:

  ```
  apt install amdrocm-vision10.2
  dnf install amdrocm-vision10.2
  ```

- **Overlay tarball.** Contains only CV content, laid out like the Core
  SDK. Extract the Core SDK tarball first, then extract the CV overlay
  into the same prefix; without Core, the CV libraries have unresolved
  dependencies. On `stable`, the overlay for a `<major.minor>` line
  works with every Core patch tarball in that line.

  **Compatibility metadata.** Every overlay ships
  `share/rocm-vision/manifest.json`, also published next to the tarball
  as `<tarball-name>.json` so it can be checked before extracting:

  ```json
  {
    "cv_version": "10.2.0.post1",
    "stream": "stable",
    "core_version_range": ">=10.2.0,<10.3",
    "core_build": null,
    "targets": ["gfx942", "gfx950", "gfx1100"]
  }
  ```

  For `dev`/`nightly`/`rc` overlays, `core_version_range` is `null` and
  `core_build` holds the exact Core version and manifest commit. Users
  compare it with the installed Core's
  `share/therock/therock_manifest.json`; the CV SDK ships a small check
  script for this:

  ```
  curl -sO https://repo.amd.com/rocm/computer-vision-sdk/tarball/<tarball-name>.json
  python3 check_vision_overlay.py <tarball-name>.json /path/to/core
  ```

- **Python.** CV wheels are fat binaries and are published only in
  `computer-vision-sdk/whl/` (section 5). Install Core from the stream's
  `whl-next/` index and the CV wheels from the CV index:

  ```
  pip install \
    --index-url https://<stream>.repo.amd.com/rocm/whl-next/ \
    --extra-index-url https://<stream>.repo.amd.com/rocm/computer-vision-sdk/whl/ \
    "rocm[libraries]" <cv-wheels>
  ```

  No device extra is needed for CV (section 3). Wheels are the supported
  Python import path; native packages do not add CV modules to the host
  interpreter.

## 5. Publication

- **Location.** Packages, the overlay tarball
  (`computer-vision-sdk/tarball/`), and wheels
  (`computer-vision-sdk/whl/`) are published under the top-level
  `computer-vision-sdk/` folder of each stream subdomain's `rocm/` tree
  (RFC0012), a peer of `core/` and not under `core/` or `extras/`.

- **Wheel indices.** CV wheels are fat binaries, so they are not
  published to `whl-next/`, which is reserved for device-split wheels.
  Once the central backward-compatible `whl/` index is rolled out
  (tracked in #5289), it may reference the CV wheels; that rollout is
  not a prerequisite for the first CV release. CV adds `whl-next/`
  publication if it later provides device-selectable artifacts.

- **Repo access.** Installing the standard `amdrocm-repo-<tier>` package
  must be enough to install `amdrocm-vision<X.Y>` and its Core
  dependencies. How the tier packages expose `computer-vision-sdk/` is
  defined by the Repository Package RFC.

- **Tarball naming.** The Core tarball name plus a `vision`
  discriminator. Because CV binaries cover every supported target,
  overlays for different `<target>` names carry the same CV code; the
  name pairs each overlay with its Core tarball.

  ```
  therock-dist-vision-linux-<target>-<version>.tar.gz   # CV overlay
  therock-dist-linux-<target>-<version>.tar.gz          # Core SDK
  ```

## 6. Exceptions and deferred support

Explicit departures from RFC0012 and Core packaging policy, and
deliverables deferred from the first release:

- **Compatibility across Core patches.** `docs/packaging/versioning.md`
  treats versions that differ by patch (e.g. `7.14.0` and `7.14.1`) as
  incompatible. CV deliberately depends on any Core patch in its
  `<major.minor>` line so one CV release covers `X.Y.x` without a
  rebuild. This requires the Core components CV links against to
  preserve ABI compatibility across stable patch releases within a
  line. **Required sign-off:** owners of the HIP runtime, RPP,
  rocDecode, and rocJPEG must approve this RFC to confirm that
  commitment. Without it, stable CV falls back to the `rc` model: one
  rebuild per Core patch with an exact Core pin.
- **Shared install prefix.** RFC0009 allows an expansion its own
  `/opt/rocm/<expansion>-X.Y` tree. CV instead installs into Core's
  prefix (section 4), with the file ownership rules and CI overlap check
  in section 3.
- **Overlay instead of a self-contained tarball.** RFC0012 gives each
  expansion the same artifact set as `core/`, whose tarball is a
  complete install. The CV tarball is an overlay instead. A
  self-contained Core+CV tarball could be produced without rebuilding
  Core (unpack Core, add CV, repack), but it would pin one exact Core
  patch: it would need re-publishing for every Core patch and would
  duplicate Core's storage for every target and stream. The overlay
  avoids both and is what lets one CV release cover every Core patch
  (section 1). A self-contained tarball can be added later if a
  single-archive install is needed.
- **Fat binaries instead of a per-target split.** Core builds split
  device code into per-target packages and wheels (kpack) by default.
  CV ships fat binaries covering all targets for now, and therefore
  publishes wheels only to `computer-vision-sdk/whl/` (section 5). If CV
  adopts the split later, it follows Core's naming
  (`docs/packaging/nativepackage_dependency_tree.md`) and publishes to
  `whl-next/`.
- **Windows.** RFC0012 expects Windows zip and installer artifacts. CV
  is Linux-only today; Windows artifacts and their target matrix will be
  specified when Windows support lands.
- **Linux installers.** No `.run` installer in the first release; users
  install via native packages, the overlay tarball, or wheels.
- **ASAN.** Not produced in the first release. When added, ASAN builds
  are built against Core's ASAN SDK and kept separate from standard
  builds as RFC0012 requires.
- **`weekly` stream.** Deferred, following Core.
