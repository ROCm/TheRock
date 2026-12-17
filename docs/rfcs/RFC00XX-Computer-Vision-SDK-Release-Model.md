---
author: Marco Grond (marco-grond)
created: 2026-06-04
modified: 2026-12-16
status: draft
---

# RFC00XX: AMD Computer Vision SDK release model

## Related RFCs

- **RFC0012** — repository structure: stream subdomains, the per-stream
  `rocm/` tree, retention, and the artifact set each expansion
  publishes. Names `computer-vision-sdk/` as a top-level peer of
  `core/` and leaves cadence and pinning to the per-expansion RFC; this
  is that RFC.

## Overview

The AMD Computer Vision (CV) SDK is a ROCm expansion built **against a
released ROCm Core SDK** from its own build repository, `rocm-vision`,
which builds the CV components and generates the `amdrocm-vision`
meta-packages (section 3); `rocm-vision` is not itself a package. It
consumes a published Core SDK (tarball, packages, or wheels) and never
rebuilds or re-publishes Core content. It is opt-in: the default
`amdrocm` meta-package does not pull it in.

The CV SDK team is responsible for defining and maintaining its
release cadence, compatibility policy, build, packaging, validation,
and release promotion processes.

This RFC is the source of truth for CV SDK artifact names, versions,
contents, and publication; `rocm-vision` build and publish tooling must
conform to it. Anything not specified here (stream definitions, install
prefixes, package naming, repo layout, retention, checksums, and
signing) is inherited from the Core SDK via RFC0009 and RFC0012.

## 1. Release policy

- **Cadence.** CV releases on `stable` for each Core release in a line,
  `X.Y.0` and every patch `X.Y.N`, with the same version; CV-only fixes
  use `<pkgrel>`/`.postN`. CV manages its release schedule independently
  of Core and promotes its own `rc` to `stable` at or after the
  corresponding Core GA, including patch releases. New features and

  components ship with the next Core `<X.Y>`.

- **Streams.** The same streams as Core (`dev`, `nightly`, `rc`, `stable`)
  with Core's retention rules. `weekly` is deferred until Core publishes
  it, per Core maintainers.

- **Versioning.** CV artifacts follow Core's per-stream versioning
  conventions (`docs/packaging/versioning.md`), e.g. stable `10.3.0`,
  nightly `10.3.0a20261203` (wheel, tarball) and `10.3.0~20261203`
  (deb, rpm). For `dev`, CV ensures that artifacts from distinct
  builds against the same Core nightly are uniquely versioned.
  There is no separate CV release version.

- **Core build per stream.**

  | CV stream | Triggered by                              | Built against                             | Core dependency                                              |
  | --------- | ----------------------------------------- | ----------------------------------------- | ------------------------------------------------------------ |
  | `dev`     | `rocm-vision` commit                      | Latest Core `nightly`                     | Exact Core build                                             |
  | `nightly` | Core `nightly`                            | That Core `nightly`                       | Exact Core build                                             |
  | `rc`      | Each Core `rc`                            | That Core `rc`                            | Exact Core build                                             |
  | `stable`  | CV promotion, at or after Core GA `X.Y.N` | Final Core `rc` of `X.Y.N` (the GA build) | Matching stable Core patch, including re-spins of that patch |

## 2. Deliverables

Linux only, for the same targets, distros, and streams as the Core SDK
(except `weekly`). Wheels with Python extension modules (rocAL, rocCV,
rocPyDecode) are built for the CPython versions in TheRock's PyTorch
release matrix, so CV and PyTorch wheels install
into the same environments; the others are `py3-none-<platform>`, like
Core's. Only the `standard` package type (RFC0009) is produced.

| Format                     | First release           |
| -------------------------- | ----------------------- |
| Native packages (deb, rpm) | Required                |
| Overlay tarball            | Required (sections 4–6) |
| Python wheels              | Required                |
| Windows zip / installers   | Deferred (section 6)    |
| Linux installers           | Deferred (section 6)    |
| ASAN variant               | Deferred (section 6)    |
| `rpath` variant (RFC0012)  | Deferred (section 6)    |

## 3. Contents and dependencies

**Components**: MIVisionX, rocAL, and rocCV.

**Meta-packages**: `amdrocm-vision<X.Y>`, `amdrocm-vision-sdk<X.Y>`,
`amdrocm-vision-tests<X.Y>`, each with an unversioned alias (e.g.
`amdrocm-vision`), like Core's.

**Component packages**: `amdrocm-mivisionx`, `amdrocm-rocal`, and
`amdrocm-roccv`, with Core's runtime/`-devel`/`-test` split
(where applicable), the ROCm `<X.Y>` suffix, and an unversioned
alias each, as in Core (`<pkgrel>` shown as `1`):

```
amdrocm-<component>[-devel|-test]<X.Y>   # package name
amdrocm-rocal10.3_10.3.0-1_amd64.deb     # deb file
amdrocm-rocal10.3-10.3.0-1.x86_64.rpm    # rpm file
```

**Core dependencies.** CV links only against the HIP runtime, RPP,
rocDecode, rocJPEG, and hipFile.

**Bundled system dependencies** (e.g. protobuf, libjpeg-turbo, lmdb,
libsndfile, libtar) ship in `amdrocm-vision-sysdeps<X.Y>`, built like
Core's sysdeps (`docs/development/dependencies.md`) but with the SONAME
prefix `rocm_vision_sysdeps_` and symbol version
`AMDROCM_VISION_SYSDEPS_1.0` (Core: `rocm_sysdeps_`,
`AMDROCM_SYSDEPS_1.0`), installed under
`lib/rocm_sysdeps/vision/lib/`. A distinct SONAME is required, not just
a distinct path, so a library later bundled by Core cannot be confused
with CV's copy at load time.

**RPATH.**

- Packages and overlay: libraries
  `$ORIGIN:$ORIGIN/rocm_sysdeps/lib:$ORIGIN/rocm_sysdeps/vision/lib`;
  binaries and other files outside `lib/` use the same paths relative to
  their location; CV sysdeps use `$ORIGIN:$ORIGIN/../../lib` to reach
  Core's sysdeps.
- Wheels: CV modules load Core libraries via
  `rocm_sdk.initialize_process(preload_shortnames=[...])`. Libraries in
  other CV wheels (`rocm-rocal` depends on `rocm-mivisionx` at the exact
  same version) and in `rocm-vision-sysdeps` are found via
  `$ORIGIN`-relative RPATHs into the sibling package directories in
  site-packages, the mechanism Core's `rocm-sdk-libraries` uses to reach
  `rocm-sdk-core`. In wheels, CV sysdeps must not link against Core
  sysdeps, most of which Core wheels do not expose for preloading. CI
  imports every CV module in a clean environment where the documented
  wheels are the only ROCm install.

## 4. Installation

- **Native packages.** CV installs into Core's
  `/opt/rocm/core-<X.Y>` prefix, reusing Core's `/opt/rocm`
  compatibility symlinks. Install the version-qualified name matching
  the installed Core, e.g. `apt install amdrocm-vision10.3`.

- **Overlay tarball.** Contains only CV content, laid out like the Core
  SDK; extract it over an unpacked Core SDK. The CV SDK is responsible
  for providing a mechanism to verify compatibility with the
  corresponding ROCm Core SDK before extracting the overlay. This
  mechanism should rely on information available in existing Core SDK
  artifacts. Any additional metadata requirements must be discussed and
  agreed upon separately with the Core SDK maintainers.

- **Python.** CV wheels come from `computer-vision-sdk/whl/`.

## 5. Publication

- **Location.** CV SDK artifacts are published under the corresponding
  stream's `rocm/computer-vision-sdk/` directory, following RFC0012:
  - `packages/` for native packages (deb, rpm).
  - `tarball/` for overlay tarballs.
  - `whl/` for Python wheels.
- **Wheel index.** `computer-vision-sdk/whl/` is served as a dedicated
  PEP 503 index for CV wheels (section 6).
- **Repository access.** The CV SDK team provides installation
  instructions for configuring the required CV and Core repositories.
  Integration with the standard ROCm repository setup package may be
  considered separately.

## 6. Exceptions and deferred support

- **Shared install prefix.** RFC0009 says expansions must use their own
  `/opt/rocm/<expansion>-<version>` tree (e.g. `/opt/rocm/hpc-25.12.0`).
  CV instead uses Core's prefix so native packages and the overlay share
  one layout and one set of RPATHs, and CV reuses Core's `/opt/rocm`
  compatibility symlinks. Collisions with Core's bundled libraries are
  prevented by the distinct sysdeps SONAME prefix and install path in
  section 3. CV is responsible for ensuring that its native packages
  and overlay tarballs do not introduce file ownership conflicts with
  the corresponding Core SDK.
- **Overlay instead of a self-contained tarball.** RFC0012 gives each
  expansion a complete tarball like `core/`; the CV overlay does not
  match that. A self-contained Core+CV tarball needs no Core rebuild
  (unpack Core, add CV, repack), and both forms are published once per
  Core patch. The overlay is chosen because CV never re-publishes Core
  content (Overview), so `computer-vision-sdk/` holds no second copy of
  each Core tarball. A self-contained tarball can be added later if
  needed.
- **Separate wheel index.** RFC0012 serves expansion wheels only through
  the central `whl/` and `whl-next/` indices, with per-area `whl/`
  folders as storage. Fat CV wheels would defeat `whl-next/`'s
  per-device downloads, and the central `whl/` index (#5289) is not yet
  rolled out, so CV exposes `computer-vision-sdk/whl/` as its own index.
  CV wheels move to the central `whl/` index once it is available, and
  to `whl-next/` if CV adopts the per-target split.
- **Windows.** Deferred; artifacts and target matrix to be specified
  when Windows support lands.
- **Linux installers.** No `.run` installer in the first release.
- **ASAN and `rpath` variants.** Deferred; when added, built against
  the matching Core variant and kept separate per RFC0012.
- **`weekly` stream.** Deferred until Core publishes it (section 1).
