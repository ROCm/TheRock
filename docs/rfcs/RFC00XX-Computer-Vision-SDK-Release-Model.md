---
author: Marco Grond (marco-grond)
created: 2026-06-04
modified: 2026-12-03
status: draft
---

# RFC00XX: AMD Computer Vision SDK release model

## Related RFCs

- **RFC0008** — multi-arch packaging (kpack per-target split), which CV
  does not adopt yet (section 6).
- **RFC0009** — OS packaging requirements: `amdrocm-<package>` naming,
  the `standard`/`asan` package types, and supported distros.
- **RFC0012** — repository structure: stream subdomains, the per-stream
  `rocm/` tree, retention, and the artifact set each expansion
  publishes. Names `computer-vision-sdk/` as a top-level peer of
  `core/` and leaves cadence and pinning to the per-expansion RFC; this
  is that RFC.
- **RFC0016** — independent release lifecycle for end-user projects
  (`extras/`). It defers expansion SDKs to a parallel RFC; this is that
  RFC. Unlike RFC0016 projects, CV carries the Core version, installs
  into `core-<X.Y>`, and uses the `<X.Y>` package suffix.
- **RFC00XX (Repository Package)** — not yet landed. The repo-setup
  packages and the repo configuration they install (today
  `amd-repo-setup`).
- **RFC00XX (ROCm SDK archive packaging)** — not yet landed. CV tarball
  names follow the currently published Core tarball pattern and will be
  realigned if that RFC lands with a different scheme.
- **RFC00XX (HPC SDK)** — not yet landed. CV follows the HPC
  meta-package naming (`-sdk`/`-tests`) already in
  `build_tools/packaging/linux/package.json`.

## Overview

The AMD Computer Vision (CV) SDK is a ROCm expansion built **against a
released ROCm Core SDK** from its own repository, `rocm-vision`. It
consumes a published Core SDK (tarball, packages, or wheels) and never
rebuilds or re-publishes Core content. It is opt-in: the default
`amdrocm` meta-package does not pull it in.

This RFC is the source of truth for CV SDK artifact names, versions,
contents, and publication; `rocm-vision` build and publish tooling must
conform to it. Anything not specified here (stream definitions, install
prefixes, package naming, repo layout, retention, checksums and signing)
is inherited from the Core SDK via RFC0009 and RFC0012.

## 1. Release policy

- **Cadence.** CV releases once per Core `<X.Y>` line on `stable` (one
  `X.Y.0` version; fixes via `<pkgrel>`/`.postN`). CV does not share
  Core's schedule or GA date; it promotes its own `rc` to `stable` at or
  after Core GA (below). New features and
  components ship with the next Core `<X.Y>`.

- **Streams.** The same streams as Core (`dev`, `nightly`, `rc`, `stable`)
  with Core's retention rules. `weekly` is deferred until Core publishes
  it, per Core maintainers.

- **Versioning.** CV artifacts carry the version of the Core build they
  are built against, in Core's per-stream wheel and native formats
  (`docs/packaging/versioning.md`) except `dev` (below), e.g. stable
  `10.3.0`, nightly `10.3.0a20261203` (wheel, tarball) and
  `10.3.0~20261203` (deb, rpm). There is no separate CV version.
  `<pkgrel>` and `.dev<N>` are the CV CI run ID. On `stable` and `rc`,
  CV-only fixes bump `<pkgrel>` natively and `.postN` for wheels and
  tarballs. `dev` uses the Core nightly version it builds against:
  deb/rpm as-is (`<pkgrel>` keeps builds unique), and wheels and
  tarballs append `.dev<N>`, e.g. `10.3.0a20261203.dev42`; wheels also
  add `+<rocm-vision sha>`. CV publishes at most one `nightly` per Core
  nightly.

- **Core build per stream.**

  | CV stream | Triggered by                              | Built against                                                | Core dependency                      |
  | --------- | ----------------------------------------- | ------------------------------------------------------------ | ------------------------------------ |
  | `dev`     | `rocm-vision` commit                      | Latest Core `nightly`                                        | Exact Core build                     |
  | `nightly` | Core `nightly`                            | That Core `nightly`                                          | Exact Core build                     |
  | `rc`      | Each Core `rc`                            | That Core `rc`                                               | Exact Core build                     |
  | `stable`  | CV promotion, at or after Core GA `X.Y.0` | Final Core `rc` (the GA build; or `X.Y.N`, see Core patches) | `>=` Core built against, `< X.(Y+1)` |

  Each build records the exact Core version it used in its package and
  wheel metadata and in the overlay manifest (`core_build`, section 4).
  Stable CV is the CV `rc` built against Core's final `rc`, promoted
  without a rebuild, so the shipped binaries are the ones validated in
  RC. Promotion rewrites the version, as Core's does, and relaxes the
  exact Core `rc` pin to the stable range, as Core's promotion tooling
  (`build_tools/packaging/promote_packages.py`) already does for
  PyTorch wheels. Pinned CV builds are pruned no later than the Core
  build they pin. `dev` CV pins a Core
  `nightly`, so installing it requires that Core nightly build's repo
  or index alongside `dev`; natively, that replaces any other Core build
  of the same line already installed.

- **Core patches.** A stable CV build covers every later Core patch in
  its line without a rebuild (Core commitments, section 6). The only
  rebuild is when a Core patch `X.Y.N` adds a target: CV rebuilds
  against `X.Y.N` to add it and publishes the result as a CV-only fix
  (`<pkgrel>` / `.postN`) whose Core dependency floor is raised to
  `>= X.Y.N`, so no build relies on compatibility with an older Core
  patch. Earlier CV builds keep their range.

## 2. Deliverables

Linux only, for the same targets, distros, and streams as the Core SDK
(except `weekly`). Wheels with Python extension modules (rocAL, rocCV,
rocPyDecode) are built for the CPython versions in TheRock's PyTorch
release matrix (currently 3.11–3.15), so CV and PyTorch wheels install
into the same environments; the others are
`py3-none-<platform>`, like Core's. Only the `standard` package type
(RFC0009) is produced.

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

**Components** (first release, ROCm 10.3): MIVisionX (without its
neural-network extensions), rocAL, rocCV, rocPyDecode. The CV SDK team
owns this list.

**Optional plugins.** OpenCV and FFmpeg are not build or package
dependencies; they are target-machine requirements for optional
features. MIVisionX's OpenCV support, rocAL's video decode, and
rocPyDecode's demuxer and host decoder ship as plugin source, which
users build against their own OpenCV or FFmpeg and install in a
location of their choice on the dynamic loader search path (e.g.
`LD_LIBRARY_PATH` or an `ldconfig` path). CV loads a plugin at runtime
if it is found and otherwise reports the feature as unavailable. Built
plugins are not owned by any CV or Core package, so they are outside
the file-ownership check below, and CV redistributes no OpenCV or
FFmpeg binaries.

**Meta-packages**, mirroring the HPC SDK meta-packages (`amdrocm-hpc`,
`amdrocm-hpc-sdk`, `amdrocm-hpc-tests`):
`amdrocm-vision<X.Y>`, `amdrocm-vision-sdk<X.Y>`,
`amdrocm-vision-tests<X.Y>`, each with an unversioned alias (e.g.
`amdrocm-vision`) that, like Core's aliases, follows the newest line
and pulls that line's Core dependencies, side by side with any older
Core line. To add CV to an existing Core install, use the
version-qualified name matching it (section 4). None is a dependency of
the default `amdrocm` meta-package.

**Component packages**: `amdrocm-mivisionx`, `amdrocm-rocal`,
`amdrocm-roccv` (rocPyDecode is wheel-only), with Core's
runtime/`-devel`/`-test` split (where applicable), the ROCm `<X.Y>`
suffix, and an unversioned alias each, as Core (`<pkgrel>` shown as
`1`):

```
amdrocm-<component>[-devel|-test]<X.Y>   # package name
amdrocm-rocal10.3_10.3.0-1_amd64.deb     # deb file
amdrocm-rocal10.3-10.3.0-1.x86_64.rpm    # rpm file
```

They are fat binaries for every supported gfx target (section 6).
Native packages contain no Python modules; CV Python modules ship only
as wheels.

**Core dependencies.** CV links only against the HIP runtime, RPP,
rocDecode, rocJPEG, and hipFile (rocAL), all target-neutral.

- Native: `amdrocm-runtime<X.Y>`, `amdrocm-rpp<X.Y>`,
  `amdrocm-decode<X.Y>`, `amdrocm-jpeg<X.Y>`,
  `amdrocm-hipfile<X.Y>`; `>=` the Core version built against
  (normally `X.Y.0`, section 1) on `stable`
  (the `<X.Y>` name suffix supplies the `< X.(Y+1)` bound), exact build
  otherwise. CV `-devel` packages depend on the matching Core `-devel`
  packages.
- Wheels: `rocm[libraries]`, which provides `rocm_sdk` (used for
  preloading, below) and pulls `rocm-sdk-core` (which includes hipFile)
  and `rocm-sdk-libraries`;
  the same floor and `< X.(Y+1)` on `stable`, exact build otherwise. No
  `rocm-sdk-device-<target>` wheel is needed. The `rocm` selector pins
  the Core wheels; CV does not rely on `.postN` releases of individual
  Core wheels that the selector does not pin.
- Wheel names: `rocm-mivisionx`, `rocm-rocal`, `rocm-roccv`,
  `rocm-rocpydecode`, each with a `-tests` companion, plus
  `rocm-vision-sysdeps` (below). All are reserved on PyPI before the
  first release.

**Bundled system dependencies** (e.g. protobuf, libjpeg-turbo, lmdb,
libsndfile, libtar) ship in `amdrocm-vision-sysdeps<X.Y>`, built like
Core's sysdeps (`docs/development/dependencies.md`) but with the SONAME
prefix `rocm_vision_sysdeps_` and symbol version
`AMDROCM_VISION_SYSDEPS_1.0` (Core: `rocm_sysdeps_`,
`AMDROCM_SYSDEPS_1.0`), installed under
`lib/rocm_sysdeps/vision/lib/`. A distinct SONAME is required, not just
a distinct path, so a library later bundled by Core cannot be confused
with CV's copy at load time. The `rocm-vision-sysdeps` wheel ships the
same builds once, and every CV wheel that needs them depends on it at
the exact same version. Each goes
through license review, and its notices ship with the CV artifacts.

**File ownership.** CV shares Core's prefix (section 4) and must never
ship a path Core ships. CV CI compares CV package and overlay file
lists against the Core build they target and fails on any overlap. Core
patch release CI runs the same check against the published CV file lists
for its line (Core commitments, section 6).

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
  `rocm-sdk-core`. In wheels, CV sysdeps must not
  link against Core sysdeps, most of which Core wheels do not expose
  for preloading. CI imports every CV module in a clean environment where
  the documented wheels are the only ROCm install.

## 4. Installation

- **Native packages.** CV installs into Core's
  `/opt/rocm/core-<X.Y>` prefix, reusing Core's `/opt/rocm`
  compatibility symlinks. Install the version-qualified name matching
  the installed Core, e.g. `apt install amdrocm-vision10.3`.

- **Overlay tarball.** Contains only CV content, laid out like the Core
  SDK; extract it into an extracted Core SDK. On `stable`, one overlay
  works with every Core patch tarball in its `core_version_range` and
  every target in its manifest. The `-tests` overlay contains the overlay plus CV tests,
  as Core's `-tests` tarballs do. A manifest
  (`share/rocm-vision/manifest.json`, also published next to the tarball
  as `<tarball>.json`) has the keys `version` (the artifact version),
  `core_build` (all streams), `core_version_range` (`stable` only), and
  `targets`. Before extracting, users run the check script published
  alongside the tarballs:
  `python3 check_vision_overlay.py <tarball>.json <core-prefix>`. It
  passes if Core's `rocm_package_version`
  (`share/therock/therock_manifest.json`) equals `core_build` or is in
  `core_version_range`, and every `dist_amdgpu_targets` entry
  (`share/therock/dist_info.json`) is in `targets` (Core commitments,
  section 6).

- **Python.** Install Core from the stream's `whl-next/` index and CV
  wheels from `computer-vision-sdk/whl/`:

  ```
  pip install \
    --index-url https://<stream>.repo.amd.com/rocm/whl-next/ \
    --extra-index-url https://<stream>.repo.amd.com/rocm/computer-vision-sdk/whl/ \
    rocm-rocal==<version> rocm-roccv==<version> rocm-rocpydecode==<version>
  ```

  Third-party dependencies such as NumPy come from the ROCm mirror in
  `whl-next/`, not PyPI. Non-stable installs pin the exact CV version
  instead of using `--pre`, so only those ROCm prereleases are admitted.
  For `dev`, the Core index is `nightly`'s: use
  `https://nightly.repo.amd.com/rocm/whl-next/` as `--index-url` with
  the `dev` CV index.

## 5. Publication

- **Location.** Under each stream's `rocm/computer-vision-sdk/`
  (RFC0012), a peer of `core/`: `packages/` (deb, rpm), `tarball/`
  (overlays, manifests, check script), and `whl/` (wheels).
- **Wheel index.** `computer-vision-sdk/whl/` is served as a PEP 503
  index for CV wheels (exception, section 6).
- **Repo access.** Installing the standard repo-setup package must be
  enough to install `amdrocm-vision<X.Y>` and its Core dependencies
  (Repository Package RFC; Core commitments, section 6).
- **Tarball naming.** One overlay per CV version, covering all targets.
  CV uses Core's `multiarch` name (in Core, KPACK-split builds only)
  for its all-target fat overlay:
  `therock-dist-vision-linux-multiarch-<version>.tar.gz` and
  `therock-dist-vision-linux-multiarch-tests-<version>.tar.gz`.
  `<version>` never includes a `+local` segment.

## 6. Exceptions and deferred support

- **Core commitments.** `docs/packaging/versioning.md` treats patch
  versions as incompatible; CV depends on any Core patch in its line.
  Accepting this RFC requires Core owners to approve:
  - ABI compatibility across stable patches within a line for the HIP
    runtime, RPP, rocDecode, rocJPEG, and hipFile (consistent with RFC0016's
    stable-ABI assumption).
  - Core patch release CI checking for path overlaps against the
    published CV file lists for its line (section 3).
  - Always populating `rocm_package_version` in `therock_manifest.json`
    (optional today), used by the overlay check (section 4).
  - The repo-setup package configuring `computer-vision-sdk/packages`
    and, for `dev`, the Core nightly build CV pins; today
    `amd-repo-setup` configures only `core/packages` for the stream it
    is built for (section 5).
- **Shared install prefix.** RFC0009 says expansions must use their own
  `/opt/rocm/<expansion>-<version>` tree (e.g. `/opt/rocm/hpc-25.12.0`).
  CV instead uses Core's prefix so native packages and the overlay share
  one layout and one set of RPATHs, and CV reuses Core's `/opt/rocm`
  compatibility symlinks. Collisions are prevented by the sysdeps,
  ownership, and overlap-check rules in section 3.
- **Overlay instead of a self-contained tarball.** RFC0012 gives each
  expansion a complete tarball like `core/`; the CV overlay does not
  match that. A self-contained Core+CV tarball needs no Core rebuild
  (unpack Core, add CV, repack), but it pins a single Core patch, so it
  must be re-published for every Core patch in the line. One overlay
  covers every later patch (section 1). A self-contained tarball can be added later if
  needed.
- **Separate wheel index.** RFC0012 serves expansion wheels only through
  the central `whl/` and `whl-next/` indices, with per-area `whl/`
  folders as storage. Fat CV wheels would defeat `whl-next/`'s
  per-device downloads, and the central `whl/` index (#5289) is not yet
  rolled out, so CV exposes `computer-vision-sdk/whl/` as its own index.
  CV wheels move to the central `whl/` index once it is available, and
  to `whl-next/` if CV adopts the per-target split.
- **Fat binaries.** No per-target (kpack, RFC0008) split for now; if
  adopted later, CV follows Core's naming.
- **Windows.** Deferred; artifacts and target matrix to be specified
  when Windows support lands.
- **Linux installers.** No `.run` installer in the first release.
- **ASAN and `rpath` variants.** Deferred; when added, built against
  the matching Core variant and kept separate per RFC0012.
- **`weekly` stream.** Deferred until Core publishes it (section 1).
