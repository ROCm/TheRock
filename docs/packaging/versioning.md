# TheRock package versioning

We build and distribute packages for a variety of projects across multiple
packaging systems, release channels, and operating systems.

This document describes the version schemes we use for those packages.

Table of contents:

- [Overview](#overview)
  - [Constraints and design guidelines](#constraints-and-design-guidelines)
  - [Distribution channels (dev, nightly, release)](#distribution-channels-dev-nightly-release)
- [Release branch metadata](#release-branch-metadata)
- [Python package versions](#python-package-versions)
- [Native Linux package versions](#native-linux-package-versions)
- [Native Windows package versions](#native-windows-package-versions)

## Overview

Generally we use semantic versioning (SemVer) for most projects, e.g. `X.Y.Z`
where

- `X` is the "major version"
- `Y` is the "minor version"
- `Z` is the "patch version"

The [`version.json`](/version.json) file at the root of TheRock defines the
base version used for packages:

```json
{
  "rocm-version": "10.1.0"
}
```

> [!NOTE]
> Subprojects may have their own independent
> library versions (for example `HIPBLASLT_PROJECT_VERSION` in
> [`rocm-libraries/projects/hipblaslt/CMakeLists.txt`](https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipblaslt/CMakeLists.txt)):
>
> ```cmake
> set(HIPBLASLT_PROJECT_VERSION "1.4.1" CACHE STRING "Semantic version string.")
> ```

<!-- TODO: touch on ABI versions in libraries (.so/.dll) -->

<!-- TODO: mention manifest files? (data about subproject commits used in builds) -->

### Constraints and design guidelines

We are limited by what each packaging system accepts as valid versions.

For Python packages see:

- https://packaging.python.org/en/latest/discussions/versioning/
- https://packaging.python.org/en/latest/specifications/version-specifiers/

For Debain packages see:

- https://www.debian.org/doc/debian-policy/ch-controlfields.html#version

For Fedora packages see:

- https://docs.fedoraproject.org/en-US/packaging-guidelines/Versioning/

### Distribution channels (dev, nightly, release)

Most users are expected to use stable releases, but several other distribution
channels are also available and may be of interest to project developers,
users who want early previews of upcoming releases, and QA/test team members.

| Distribution channel | Base URL                           | Source of builds                                                                                                                                                                                             |
| -------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| stable releases      | https://stable.repo.amd.com/rocm/  | Manually promoted prereleases                                                                                                                                                                                |
| prereleases          | https://rc.repo.amd.com/rocm/      | Manually triggered workflows in [rockrel](https://github.com/ROCm/rockrel)                                                                                                                                   |
| nightly releases     | https://nightly.repo.amd.com/rocm/ | Scheduled workflows in [rockrel](https://github.com/ROCm/rockrel)                                                                                                                                            |
| BKC releases         | https://bkc.repo.amd.com/rocm/     | Workflows in [rockrel](https://github.com/ROCm/rockrel)                                                                                                                                                      |
| dev releases         | https://dev.repo.amd.com/rocm/     | Manually triggered test workflows in [TheRock](https://github.com/ROCm/TheRock) and [rockrel](https://github.com/ROCm/rockrel)                                                                               |
| dev builds           | No central index                   | Local builds and per-commit workflows in [TheRock](https://github.com/ROCm/TheRock),<br>[rocm-libraries](https://github.com/ROCm/rocm-libraries), [rocm-systems](https://github.com/ROCm/rocm-systems), etc. |

Each distribution channel has an aggregate Python index that can be passed to
package managers like `pip` (see
[RELEASES.md - Installing multi-arch Python packages](../../RELEASES.md#installing-multi-arch-python-packages)
for details). For example:

```bash
pip install --index-url=https://nightly.repo.amd.com/rocm/whl-next/ rocm
pip install --index-url=https://dev.repo.amd.com/rocm/whl-next/ rocm
```

The new layout starts with ROCm 10.1 nightlies and ROCm 10.0 stable releases.
Earlier releases remain in the
[legacy multi-arch release locations](legacy_multi_arch_releases.md).

With the exception of "dev releases", each distribution channel only contains
release artifacts of the matching release type. The "dev releases" channel
_can_ contain any type of release.

## Release branch metadata

The `version.json` file also contains a generic `release-metadata` object
hosting fields that release types can interpret as needed. These fields should
be empty on the base branch and may be populated by commits on release branches:

```jsonc
{
  "rocm-version": "10.1.0",
  "release-metadata": {
    // Empty on the base branch.
    "base-date": ""
    // A BKC release branch could set base-date to 20260811 for a package
    // version like 10.1.0a20260811+bkc.20260813 where
    //   * 20260811 is fixed to when the release branch forked from mainline
    //   * 20260813 is the current date
  }
}
```

## Python package versions

Python package versions are handled by scripts:

- [`build_tools/compute_rocm_package_version.py`](/build_tools/compute_rocm_package_version.py)
  - [`build_tools/tests/compute_rocm_package_version_test.py`](/build_tools/tests/compute_rocm_package_version_test.py)

The script produces these versions for each release type:

| Release type | Version format                             | Version example                                                                                                                                                     |
| ------------ | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| stable       | `X.Y.Z`                                    | `7.10.0`                                                                                                                                                            |
| prerelease   | `X.Y.ZrcN`                                 | `7.10.0rc0`<br>(The first release candidate for that stable release)                                                                                                |
| nightly      | `X.Y.ZaYYYYMMDD`                           | `7.10.0a20251124`<br>(The nightly release on 2025-11-24)                                                                                                            |
| nightly-bkc  | `X.Y.ZaBASEDATE+bkc.YYYYMMDD`              | `10.1.0a20260811+bkc.20260814`                                                                                                                                      |
| dev          | `X.Y.Z.dev0+NNNN`                          | `7.10.0.dev0+efed3c3b10a5cce8578f58f8eb288582c26d18c4`<br>(For commit [`efed3c3`](https://github.com/ROCm/TheRock/commit/efed3c3b10a5cce8578f58f8eb288582c26d18c4)) |
| dev-bkc      | `X.Y.Z.dev0+NNNN`<br>(same as regular dev) | `10.1.0.dev0+efed3c3b10a5cce8578f58f8eb288582c26d18c4`                                                                                                              |

### Build variant suffixes

For instrumented builds like ASAN (AddressSanitizer) or TSAN (ThreadSanitizer),
wheel package versions include a build variant suffix to distinguish them from
standard builds. The suffix is appended to the local version segment following
[PEP 440](https://packaging.python.org/en/latest/specifications/version-specifiers/#local-version-identifiers).

The build variant name is normalized into a PEP 440 local version label before
appending: `-`, `_` and `.` separators all normalize to `.`, and the label is
lowercased. See
[local version segments](https://packaging.python.org/en/latest/specifications/version-specifiers/#local-version-segments).

| Build variant | Normalized suffix |
| ------------- | ----------------- |
| `asan`        | `asan`            |
| `host-asan`   | `host.asan`       |
| `asan-debug`  | `asan.debug`      |
| `tsan`        | `tsan`            |

Example versions with ASAN variant:

| Release type | Standard version        | ASAN variant version         |
| ------------ | ----------------------- | ---------------------------- |
| stable       | `10.0.0`                | `10.0.0+asan`                |
| nightly      | `10.1.0a20261007`       | `10.1.0a20261007+asan`       |
| nightly-bkc  | `10.1.0a20260811+bkc.x` | `10.1.0a20260811+bkc.x.asan` |
| dev          | `10.1.0.dev0+sha`       | `10.1.0.dev0+sha.asan`       |

The suffix is added as:

- `+<variant>` when no local version segment exists (stable, nightly, prerelease)
- `.<variant>` appended to the existing local version segment (dev, nightly-bkc)

Build variants with value `release` or empty string use default behavior (no suffix).

ASAN wheel packages are published to a separate index (`whl-next-asan`) to keep
them isolated from standard builds. This allows users to explicitly opt into
instrumented builds for memory error detection during development and testing.

### Post releases

A post release is a follow-up release of an existing package version, written
in canonical form with a `.postN` segment. PEP 440 orders it after its base
version and before the next patch: `7.14.0 < 7.14.0.post1 < 7.14.1`. TheRock's
scripts do not generate these versions, but we may create one manually in
exceptional cases to patch an individual Python package. See the official
[Python packaging guidance](https://packaging.python.org/en/latest/specifications/version-specifiers/#post-releases)
for what qualifies as a post release.

Version comparisons in TheRock scripts and published packages should tolerate
versions that differ only by a post-release segment. For example, `7.14.0` and
`7.14.0.post1` should be compatible, while `7.14.0` and `7.14.1` should not.
This lets us patch one package without republishing the entire package set.

### BKC versions

For `nightly-bkc`, `BASEDATE` comes from `release-metadata.base-date` in
`version.json` and identifies the regular nightly used to create the BKC
branch. The date in the `bkc.YYYYMMDD` local version identifier is the BKC
build date. This makes a BKC build sort newer than its base nightly but older
than the next regular nightly:

```text
10.1.0a20260811 < 10.1.0a20260811+bkc.20260814 < 10.1.0a20260812
```

### External Python package versions

When we build external projects like
[PyTorch](https://github.com/pytorch/pytorch) we sometimes extend the base
package version with our own
[local version identifier](https://packaging.python.org/en/latest/specifications/version-specifiers/#local-version-identifiers).

For example, for torch version `2.9.0` built with ROCm version `7.10.0` we
generate a composite torch version `2.9.0+rocm7.10.0`. See this table for more
possible version combinations:

| ROCm release type | ROCm version example           | Composite torch version example                                                    |
| ----------------- | ------------------------------ | ---------------------------------------------------------------------------------- |
| stable            | `7.10.0`                       | `2.9.0+rocm7.10.0`                                                                 |
| nightly           | `7.10.0a20251124`              | `2.9.0+rocm7.10.0a20251124`                                                        |
| nightly-bkc       | `10.1.0a20260811+bkc.20260813` | `2.13.0+rocm10.1.0a20260811.bkc.20260813`                                          |
| dev               | `7.10.0.dev0+efed3c`           | `2.9.0+devrocm7.10.0.dev0-efed3c`<br>_(Note the `devrocm` and `-` instead of `+`)_ |

These local version identifiers are specially constructed such that the expected
version sorting of `stable > nightly > dev` is preserved. Note that per the
["Local version identifiers" specification](https://packaging.python.org/en/latest/specifications/version-specifiers/#local-version-identifiers),
comparison and ordering of local version identifiers goes segment by segment
with special rules _different from the rules used for base versions_. This
ordering can be tested like so:

```python
>>> from packaging.version import Version
>>> stable = Version("2.9.0+rocm7.10.0")
>>> nightly = Version("2.9.0+rocm7.10.0a20251124")
>>> dev = Version("2.9.0+devrocm7.10.0.dev0-efed3c")
>>> stable > nightly
True
>>> nightly > dev
True
```

> [!WARNING]
> Known issue: https://github.com/ROCm/TheRock/issues/7183.
>
> Package versions using ROCm version 10.0.0+ sort as _older_ than previous
> versions using this schema:
>
> ```python
> >>> from packaging.version import Version
> >>> Version("2.12.0+rocm10.0") > Version("2.12.0+rocm7.0")
> False
> ```
>
> We plan on publishing 10.0.0+ packages to a new index to avoid this issue for
> future installs.

#### PyTorch versions

PyTorch packages versions are handled via scripts:

- [`build_tools/github_actions/determine_version.py`](/build_tools/github_actions/determine_version.py) (this generates e.g. `--version-suffix +rocm7.10.0`)
  - [`build_tools/github_actions/tests/determine_version_test.py`](/build_tools/github_actions/tests/determine_version_test.py)
- [`external-builds/pytorch/build_prod_wheels.py`](/external-builds/pytorch/build_prod_wheels.py) (this appends the version suffix to each build version)
- [`build_tools/github_actions/write_pytorch_versions.py`](/build_tools/github_actions/write_pytorch_versions.py)
  (this finds the versions in built packages)
- [`build_tools/github_actions/generate_pytorch_source_manifest.py`](/build_tools/github_actions/generate_pytorch_source_manifest.py)
  (this computes expected PyTorch ecosystem package versions and records them
  with pinned source commits for checkout/build jobs)
- [`external-builds/pytorch/checkout_from_manifest.py`](/external-builds/pytorch/checkout_from_manifest.py)
  (this checks out the exact source commits recorded in the manifest)

The scripts produce these versions for each distribution channel:

| Package name | Example release version (stable x stable) | Example nightly version (nightly x nightly) |
| ------------ | ----------------------------------------- | ------------------------------------------- |
| torch        | `2.9.1+rocm7.10.0`                        | `2.10.0a0+rocm7.10.0a20251024`              |
| torchaudio   | `2.9.0+rocm7.10.0`                        | `2.10.0a0+rocm7.10.0a20251024`              |
| torchvision  | `0.24.0+rocm7.10.0`                       | `0.24.0+rocm7.11.0a20251124`                |
| triton       | `3.3.1+rocm7.10.0`                        | `3.5.1+rocm7.11.0a20251124`                 |

For manually dispatched `dev` PyTorch builds (`build_prod_wheels.py --release-type dev`), each wheel version is additionally tagged with its own 8-character source commit in the PEP 440 local version segment, e.g. `2.12.0a0+git1a2b3c4d.rocm7.10.0`. This applies to the `torch`, `torchaudio`, and `torchvision` wheels, so each records exactly which source commit produced it.

#### JAX versions

JAX packages versions are handled via scripts:

- [`build_tools/github_actions/determine_version.py`](/build_tools/github_actions/determine_version.py) (this generates e.g. `--version-suffix +rocm7.10.0`)
  - [`build_tools/github_actions/tests/determine_version_test.py`](/build_tools/github_actions/tests/determine_version_test.py)
- [`build_tools/github_actions/write_jax_versions.py`](/build_tools/github_actions/write_jax_versions.py)
  (this finds the versions in built packages)
- [`build_tools/github_actions/generate_jax_manifest.py`](/build_tools/github_actions/generate_jax_manifest.py)
  (this records versions into a manifest file)
  - [`build_tools/github_actions/tests/generate_jax_manifest_test.py`](/build_tools/github_actions/tests/generate_jax_manifest_test.py)
- In the [ROCm/rocm-jax repository](https://github.com/ROCm/rocm-jax): [`build/ci_build`](https://github.com/ROCm/rocm-jax/blob/rocm-jax-infra/build/ci_build) (see the `--rocm-version` and `--no-rocm-version-extra` flags)

Versions for each distribution channel:

| Package name     | Example release version (stable x stable) | Example nightly version (stable x nightly) |
| ---------------- | ----------------------------------------- | ------------------------------------------ |
| jax-rocm7-pjrt   | `0.10.0+rocm7.14.0`                       | `0.10.2+rocm7.15.0a20260712`               |
| jax-rocm7-plugin | `0.10.0+rocm7.14.0`                       | `0.10.2+rocm7.15.0a20260712`               |

### Working with Python package versions

When working with versions please use these tools and avoid custom parsing
(such as regex) if possible:

- The `packaging.version` Python module: https://packaging.pypa.io/en/stable/version.html

  For example:

  ```python
  >>> from packaging.version import Version
  >>> v1 = Version("1.1.0")
  >>> v2 = Version("1.2.0+abc")
  >>> v2 > v1
  True
  >>> v2.base_version
  '1.2.0'
  ```

- [`packaging.specifiers.SpecifierSet`](https://packaging.pypa.io/en/stable/specifiers.html)
  for testing constraints written as
  [dependency specifiers](https://packaging.python.org/en/latest/specifications/dependency-specifiers/):

  ```python
  >>> from packaging.specifiers import SpecifierSet
  >>> from packaging.version import Version
  >>> same_minor = SpecifierSet("==7.14.*")
  >>> Version("7.14.0.post1") in same_minor
  True
  >>> Version("7.15.0") in same_minor
  False
  >>> same_major_from_7_14 = SpecifierSet("~=7.14")
  >>> Version("7.15.0") in same_major_from_7_14
  True
  >>> Version("8.0.0") in same_major_from_7_14
  False
  ```

- Existing Python scripts:

  - [`build_tools/compute_rocm_package_version.py`](/build_tools/compute_rocm_package_version.py)
  - [`build_tools/github_actions/determine_version.py`](/build_tools/github_actions/determine_version.py)
  - [`build_tools/github_actions/write_pytorch_versions.py`](/build_tools/github_actions/write_pytorch_versions.py)
  - [`build_tools/github_actions/generate_pytorch_source_manifest.py`](/build_tools/github_actions/generate_pytorch_source_manifest.py)
  - [`external-builds/pytorch/checkout_from_manifest.py`](/external-builds/pytorch/checkout_from_manifest.py)

#### Tip - installing prereleases

Python package installers like pip ignore pre-releases by default if a final
release exists unless explicitly requested with e.g.
`pip install rocm==7.10.0rc0` or `pip install --pre rocm`. See also
[Python Packaging User Guide - Versioning](https://packaging.python.org/en/latest/discussions/versioning/).

#### Tip - Upgrading and force reinstalling

The `--upgrade` and `--force-reinstall` options can also be useful when
switching between version types to ensure that the expected package versions
are used. See the documentation for
[pip install](https://pip.pypa.io/en/stable/cli/pip_install/).

#### Tip - checking package versions

A few ways to look up the version of an installed package are:

- [`pip show`](https://pip.pypa.io/en/stable/cli/pip_show/):

  ```console
  $ pip show torch | grep Version
  Version: 2.10.0a0+rocm7.11.0a20251209
  ```

- [`pip list`](https://pip.pypa.io/en/stable/cli/pip_list/):

  ```console
  $ pip list | grep torch
  torch                          2.10.0a0+rocm7.11.0a2025120
  ```

- [`pip freeze`](https://pip.pypa.io/en/stable/cli/pip_freeze/):

  ```console
  $ pip freeze | grep torch
  torch==2.10.0a0+rocm7.11.0a20251209
  ```

- The `__version__` module attribute:

  ```console
  $ python -c "import torch; print(torch.__version__)"
  2.10.0a0+rocm7.11.0a20251209
  ```

## Native Linux package versions

TheRock supports rpm and debian packages. Each has different versioning scheme as mentioned below.
Native package versions are handled by scripts:

- [`build_tools/compute_rocm_package_version.py`](/build_tools/compute_rocm_package_version.py)
  - [`build_tools/tests/compute_rocm_package_version_test.py`](/build_tools/tests/compute_rocm_package_version_test.py)

The script produces these versions for rpm packages for each release type:

| Release type | Version format                               | Version example                                                                                                                        |
| ------------ | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| stable       | `X.Y.Z`                                      | `7.10.0`                                                                                                                               |
| prerelease   | `X.Y.Z~rcN`                                  | `7.10.0~rc0`<br>(The first release candidate for that stable release)                                                                  |
| nightly      | `X.Y.Z~YYYYMMDD`                             | `7.10.0~20251124`<br>(The nightly release on 2025-11-24)                                                                               |
| nightly-bkc  | `X.Y.Z~BASEDATE.bkc.YYYYMMDD`                | `10.1.0~20260811.bkc.20260814`                                                                                                         |
| dev          | `X.Y.Z~YYYYMMDDg<git-hash>`                  | `7.10.0~20251124gefed3c3`<br>(For commit [`efed3c3`](https://github.com/ROCm/TheRock/commit/efed3c3b10a5cce8578f58f8eb288582c26d18c4)) |
| dev-bkc      | `X.Y.Z~YYYYMMDDg<git-hash>`<br>(same as dev) | `10.1.0~20260814gefed3c3`                                                                                                              |

The script produces these versions for debian packages for each release type:

| Release type | Version format                               | Version example                                                        |
| ------------ | -------------------------------------------- | ---------------------------------------------------------------------- |
| stable       | `X.Y.Z`                                      | `7.10.0`                                                               |
| prerelease   | `X.Y.Z~preN`                                 | `7.10.0~pre0`<br>(The first release candidate for that stable release) |
| nightly      | `X.Y.Z~YYYYMMDD`                             | `7.10.0~20251124`<br>(The nightly release on 2025-11-24)               |
| nightly-bkc  | `X.Y.Z~BASEDATE.bkc.YYYYMMDD`                | `10.1.0~20260811.bkc.20260814`                                         |
| dev          | `X.Y.Z~devYYYYMMDD`                          | `7.10.0~dev20251124`<br>(For dev build on 2025-11-24)                  |
| dev-bkc      | `X.Y.Z~devYYYYMMDD`<br>(same as regular dev) | `10.1.0~dev20260814`                                                   |

> [!WARNING]
> Deb package version sorting is currently different than rpm and python version
> sorting:
>
> | Package type | Sort order                            |
> | ------------ | ------------------------------------- |
> | Python       | `stable > prerelease > nightly > dev` |
> | rpm          | `stable > prerelease > nightly > dev` |
> | deb          | `stable > prerelease > dev > nightly` |
>
> This can be checked from Python using the
> [`python-debian` package](https://pypi.org/project/python-debian/):
>
> ```python
> >>> from debian.debian_support import NativeVersion
> >>> NativeVersion("7.10.0~20251124") > NativeVersion("7.10.0~dev20251124")
> False
> ```
>
> As a result, apt may prefer a dev package over a nightly package when both
> release indexes are configured.
>
> See https://github.com/ROCm/TheRock/issues/7638 for details.

### Working with Debian package versions

The `python-debian` package can be used to work with debian package versions:

- https://pypi.org/project/python-debian/
- https://salsa.debian.org/python-debian-team/python-debian
- https://python-debian-team.pages.debian.net/python-debian/html/api/debian.debian_support.html

## Native Windows package versions

TheRock ships Windows MSI installer packages. MSI versions are handled by the
same script as the Linux packages:

- [`build_tools/compute_rocm_package_version.py`](/build_tools/compute_rocm_package_version.py)
  (`package_type="msi"`)
  - [`build_tools/tests/compute_rocm_package_version_test.py`](/build_tools/tests/compute_rocm_package_version_test.py)

### ProductVersion

Windows Installer requires a numeric four-field `ProductVersion` (`#.#.#.#`) and
compares only the first three fields when deciding upgrades; the fourth field is
ignored and the third (build) field is capped at 65535. A PEP440 wheel version
such as `10.2.0.dev0+<git-sha>` is therefore rejected (WiX error WIX0108).

The MSI `ProductVersion` is instead:

| Field    | Value                                        | Source                         |
| -------- | -------------------------------------------- | ------------------------------ |
| major    | `X`                                          | `rocm-version` in version.json |
| minor    | `Y`                                          | `rocm-version` in version.json |
| build    | days since 2016-04-01 (ROCm 1.0, April 2016) | the build date                 |
| (fourth) | `0`                                          | constant                       |

Example: a build on 2026-10-16 of ROCm `10.2.x` produces ProductVersion
`10.2.3850.0`.

All release types (ci/dev/nightly/release) share this one shape — there is no
`~dev`/`~rc`-style suffix, because the version must stay numeric. The build field
increases by one per day, so a later build always outranks an earlier one. A
`release` is simply the highest build in its line because it is built last; no
further nightlies are produced for a `major.minor` once it releases.

The human-facing ROCm version (e.g. `10.2.0rc1` or `10.2.0.dev0+<sha>`) names the
MSI file (`amdrocm-runtime-10.2.0rc1.msi`; a dev build's `+<sha>` becomes
`-<short-sha>`) but is not written inside the package. Inside, only two
flavour-free values appear: the numeric `ProductVersion` and the release segment
`X.Y.Z` (`10.2.0` for every flavour of that release), which is used for the
summary Subject, the Add/Remove Programs `Comments`
(`ROCm 10.2.0 (build 10.2.3850.0)`), and the `Version` value of the shared
`HKLM\Software\AMD\ROCm\{X.Y}` discovery key. A release candidate and the release
promoted from it are therefore byte-identical, and promotion is a filename
rename.

Add/Remove Programs shows `ProductVersion` as the version. Windows Installer has
no property that overrides that field, so users and inventory tools (Intune,
SCCM, winget, vulnerability scanners) reading the Uninstall key's
`DisplayVersion` see the dated form, `10.2.3850.0`. The value orders correctly,
but a rule written in ROCm release terms ("older than 10.2.1") must be expressed
in the dated form instead.

### Coexistence of multiple major.minor versions

Different ROCm `major.minor` versions (e.g. 10.2 and 10.3) install side by side,
like the CUDA Toolkit. Each MSI package derives its Windows Installer
`UpgradeCode` per `major.minor`
(`uuid5(<package base GUID>, "major.minor")` in
[`generate_msi_wxs.py`](/build_tools/packaging/windows/generate_msi_wxs.py)), so:

- 10.2 and 10.3 have different UpgradeCodes → distinct products that coexist,
  each under its own `Program Files\AMD\ROCm\core-{X.Y}\` directory.
- Builds within one `major.minor` share an UpgradeCode → a newer build upgrades
  the older one in place (`MajorUpgrade` with `AllowSameVersionUpgrades="yes"` so
  two builds on the same day still replace rather than install side by side).

Because coexistence is handled by the per-`major.minor` UpgradeCode, the
`ProductVersion` only ever has to order builds *within* one line, never across
lines.
