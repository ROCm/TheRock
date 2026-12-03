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
  `rocm/` tree, retention, and the artifact set each expansion
  publishes. Names `computer-vision-sdk/` as a top-level peer of
  `core/`.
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
package naming, repo layout, retention, checksums and signing) is
inherited from the Core SDK via RFC0009 and RFC0012.

## 1. Release policy

- **Cadence.** CV releases once per Core `<major.minor>` line on
  `stable`. CV does not share Core's schedule, promotion flow, or GA
  date. New features and components ship with the next Core
  `<major.minor>`; a stable line only receives fixes.
- **Streams.** `dev`, `nightly`, `rc`, `stable`, as Core. `weekly` is
  deferred in Core; CV adds it when Core does.
- **Versioning.** CV packages carry the version of the Core release they
  are built against (on `stable`, the line's `X.Y.0`). There is no
  separate CV version. CV-only fixes bump the package revision (native
  `<pkgrel>`, wheel and tarball `.postN`).
- **Core build per stream.**

  | CV stream | Triggered by          | Built against             | Core dependency       |
  | --------- | --------------------- | ------------------------- | --------------------- |
  | `dev`     | `rocm-vision` commit  | Latest Core `nightly`     | Exact Core build      |
  | `nightly` | Core `nightly`        | That Core `nightly`       | Exact Core build      |
  | `rc`      | Each Core `rc`        | That Core `rc`            | Exact Core build      |
  | `stable`  | Core GA `X.Y.0`       | Published GA Core `X.Y.0` | `>= X.Y.0, < X.(Y+1)` |

  Each build records the exact Core version it used. Stable CV is
  rebuilt against GA Core, not promoted from an RC, so promotion never
  rewrites dependency pins. Pinned CV builds are pruned no later than
  the Core build they pin.
- **Core patches.** One stable CV release covers every Core patch
  `X.Y.N` without a rebuild (requires Core ABI stability, section 6).

## 2. Deliverables

Linux only, for the same targets, distros, streams, and (for wheels)
Python versions as the Core SDK. Only the `standard` package type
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

**Components** (first release, ROCm 10.2): MIVisionX (without its
neural-network extensions), rocAL, rocCV, rocPyDecode. OpenCV and FFmpeg
are not dependencies. The CV SDK team owns this list.

**Meta-packages**, mirroring Core's runtime/devel/test split:
`amdrocm-vision<X.Y>`, `amdrocm-vision-sdk<X.Y>`,
`amdrocm-vision-tests<X.Y>`, each with an unversioned alias (e.g.
`amdrocm-vision`) pointing at the newest line. None is a dependency of
the default `amdrocm` meta-package.

**Component packages** follow Core's naming and runtime/`-devel`/`-test`
split; the suffix is the ROCm `<major.minor>`:

```
amdrocm-<component>[-devel|-test]<major.minor>-<version>-<pkgrel>.<arch>.<ext>
e.g. amdrocm-rocal10.2-10.2.0-1.x86_64.rpm
```

They are fat binaries for every supported gfx target (section 6).

**Core dependencies.** CV links only against the HIP runtime, RPP,
rocDecode, and rocJPEG, all target-neutral.

- Native: `amdrocm-runtime<X.Y>`, `amdrocm-rpp<X.Y>`,
  `amdrocm-decode<X.Y>`, `amdrocm-jpeg<X.Y>`; `>= X.Y.0` on `stable`,
  exact build otherwise.
- Wheels: `rocm-sdk-core` and `rocm-sdk-libraries`; `>= X.Y.0, < X.(Y+1)`
  on `stable`, exact build otherwise. No `rocm-sdk-device-<target>`
  wheel is needed. The installed Core version is decided by the user's
  `rocm` selector; CV does not rely on `.postN` releases of individual
  Core wheels that the selector does not pin.
- Wheel names use an AMD-owned prefix and are reserved on PyPI.

**Bundled system dependencies** (e.g. protobuf, libjpeg-turbo, lmdb,
libsndfile, libtar) ship in `amdrocm-vision-sysdeps<X.Y>`, built like
Core's sysdeps (`docs/development/dependencies.md`) but with a
CV-specific SONAME prefix and symbol version, installed under
`lib/rocm_sysdeps/vision/lib/`. A distinct SONAME is required, not just
a distinct path, so a library later bundled by Core cannot be confused
with CV's copy at load time. Wheels bundle the same builds. Each goes
through license review, and its notices ship with the CV artifacts.

**File ownership.** CV shares Core's prefix (section 4) and must never
ship a path Core ships. CV CI compares CV package and overlay file
lists against the Core build they target and fails on any overlap.

**RPATH.**

- Packages and overlay: libraries
  `$ORIGIN:$ORIGIN/rocm_sysdeps/lib:$ORIGIN/rocm_sysdeps/vision/lib`;
  binaries use the same paths relative to `$ORIGIN/../lib`.
- Wheels: CV modules load Core libraries via
  `rocm_sdk.initialize_process(preload_shortnames=[...])` and bundled
  sysdeps via `$ORIGIN`-relative RPATH. CI imports every CV module in a
  clean environment where the documented wheels are the only ROCm
  install.

## 4. Installation

- **Native packages.** CV installs into Core's
  `/opt/rocm/core-<major.minor>` prefix, reusing Core's `/opt/rocm`
  compatibility symlinks. Install the version-qualified name matching
  the installed Core, e.g. `apt install amdrocm-vision10.2`.

- **Overlay tarball.** Contains only CV content, laid out like the Core
  SDK; extract it into an extracted Core SDK. On `stable`, one overlay
  works with every Core patch tarball in the line and every target. A
  manifest (`share/rocm-vision/manifest.json`, also published next to
  the tarball) lists the compatible Core version range or exact build
  and the supported targets, so users can check it against Core's
  `share/therock/therock_manifest.json` before extracting.

- **Python.** Install Core from the stream's `whl-next/` index and CV
  wheels from `computer-vision-sdk/whl/` (add `--pre` for non-stable
  streams):

  ```
  pip install \
    --index-url https://<stream>.repo.amd.com/rocm/whl-next/ \
    --extra-index-url https://<stream>.repo.amd.com/rocm/computer-vision-sdk/whl/ \
    "rocm[libraries]" <cv-wheels>
  ```

## 5. Publication

- **Location.** Packages, the overlay tarball and manifest, and wheels
  are published under the top-level `computer-vision-sdk/` folder of
  each stream's `rocm/` tree (RFC0012), a peer of `core/`.
- **Wheel indices.** CV wheels are fat binaries, so they are not
  published to `whl-next/` (device-split only). The central `whl/` index
  (#5289) may reference them once rolled out, but is not a prerequisite
  for the first release.
- **Repo access.** Installing the standard `amdrocm-repo-<tier>` package
  must be enough to install `amdrocm-vision<X.Y>` and its Core
  dependencies (Repository Package RFC).
- **Tarball naming.** One overlay per CV version, covering all targets:
  `therock-dist-vision-linux-<version>.tar.gz`.

## 6. Exceptions and deferred support

- **Compatibility across Core patches.** `docs/packaging/versioning.md`
  treats patch versions as incompatible; CV depends on any Core patch in
  its line. This requires the HIP runtime, RPP, rocDecode, and rocJPEG
  owners to approve this RFC, committing to ABI compatibility across
  stable patches. Otherwise stable CV is rebuilt per Core patch with an
  exact pin.
- **Shared install prefix.** RFC0009 allows an expansion its own
  `/opt/rocm/<expansion>-X.Y` tree; CV uses Core's prefix with the rules
  in section 3.
- **Overlay instead of a self-contained tarball.** RFC0012 gives each
  expansion a complete tarball like `core/`. A self-contained Core+CV
  tarball would pin one Core patch and duplicate Core's storage per
  target and stream; the overlay avoids both. It can be added later if
  needed.
- **Fat binaries.** No per-target (kpack) split for now; if adopted
  later, CV follows Core's naming and publishes to `whl-next/`.
- **Windows.** Deferred; artifacts and target matrix to be specified
  when Windows support lands.
- **Linux installers.** No `.run` installer in the first release.
- **ASAN.** Deferred; when added, built against Core's ASAN SDK and kept
  separate per RFC0012.
- **`weekly` stream.** Deferred, following Core.
