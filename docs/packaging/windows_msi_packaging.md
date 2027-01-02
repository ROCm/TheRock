# ROCm Windows MSI Packaging via TheRock

Given ROCm artifact directories, selects a file set and generates WiX v4 source
(`.wxs`) that compiles into machine-scoped Windows MSI installers.

This process reuses the build system's own artifact manifests as the source of
truth for file selection, then emits the MSI-specific structure (WiX XML,
upgrade codes, PATH/registry configuration) on top.

## General Design

The generator (`build_tools/packaging/windows/generate_msi_wxs.py`) uses
`ArtifactCatalog` from `_therock_utils.artifacts` to read the
`artifact_manifest.txt` embedded in each artifact archive, and emits a WiX v4
`.wxs` file listing exactly those files. The artifact archives are the
authoritative packaging output; the MSI generator consumes that output rather
than reimplementing the packaging rules.

Each MSI package is defined by a `PackageDef` entry in the `PACKAGES` table,
which names the artifacts to include and, optionally, per-artifact file scoping
and the DLLs to offer as a legacy `System32` install. The set of packages is
expected to grow over time — adding one is a single `PackageDef` entry with no
WiX source authored and no file lists maintained. See
[Adding a New Package](/build_tools/packaging/windows/msi-generator-usage.md#adding-a-new-package).

Consequences of this approach:

- **No hand-maintained file lists.** File classification lives in the
  `artifact-{name}.toml` descriptors owned by each component team. When a
  component adds, removes, or renames a file, the descriptor is updated as part
  of that component's development and every MSI that includes that artifact
  picks up the change automatically — there is no second place to update. This
  is the same source of truth that drives the Linux `.deb`/`.rpm` and Python
  packaging, so file sets stay consistent across platforms.
- **Stage-scoped selection.** `ArtifactCatalog` enumerates files per artifact
  stage directory, so an artifact's `bin/**` only sees that artifact's `bin/`,
  not the merged distribution tree. Cross-artifact bleed is prevented by
  construction, with no explicit exclusion lists.
- **Runtime components only.** Every package currently takes only the `lib`
  component of its artifacts (`PACKAGE_COMPONENTS` in the generator). On
  Windows the runtime DLLs are classified as `lib`, while the `run` component
  also carries developer tools that do not belong in a redistributable. A future
  development package could additionally take `dev`.
- **Per-artifact scoping when needed.** `per_artifact_includes` on `PackageDef`
  narrows a single artifact to a subset of its files, for cases where a package
  wants only a specific DLL out of an otherwise-large artifact (the `runtime`
  package takes only `bin/amd_comgr.dll` from `amd-llvm`).

Each package installs to a directory scoped to the ROCm `major.minor` version,
`C:\Program Files\AMD\ROCm\core-<X.Y>\`. Different `major.minor` versions are
distinct products that install side by side, while builds within one
`major.minor` upgrade each other in place via WiX `MajorUpgrade`: the MSI
`UpgradeCode` is derived per `major.minor` from a fixed per-package base GUID
that must never change after first release. See
[versioning.md](/docs/packaging/versioning.md#native-windows-package-versions)
for the `ProductVersion` scheme and the coexistence rules.

Each installed package also registers:

- `InstallDir\bin` on the machine `PATH`, when installed to the default
  (admin-protected) `C:\Program Files` location;
- the shared SDK-discovery registry key `HKLM\Software\AMD\ROCm\<X.Y>`
  (`InstallDir`, `Version`), which tools use to locate ROCm. It follows the
  Windows packaging requirements RFC
  ([#3973](https://github.com/ROCm/TheRock/pull/3973), under review).

The currently defined packages are listed by `--list`; see the
[usage guide](/build_tools/packaging/windows/msi-generator-usage.md#available-packages)
for the up-to-date set.

## Building Packages

The generator runs from either remote CI artifacts or a local build and writes
one `.wxs` per requested package (`<output-stem>-<version>.wxs`); WiX then
compiles each into an MSI of the same name:

```bat
:: Generate WiX sources from a CI run's artifacts (set RELEASE_TYPE=nightly for
:: a nightly run, whose artifacts live in the nightly bucket). --list shows the
:: package names.
python build_tools\packaging\windows\generate_msi_wxs.py ^
    --packages <package>[,<package>...] ^
    --run-id <run-id> ^
    --output-dir msi-out

:: Compile each to MSI (requires WiX v4: dotnet tool install --global wix --version "4.*")
for %f in (msi-out\*.wxs) do wix build "%f" -arch x64 -o "%~dpnf.msi"
```

Packages that ship driver-supplied legacy DLLs (today, `runtime`) also need
files tracked with DVC in the `rocm-systems` submodule; see
[Prerequisites](/build_tools/packaging/windows/msi-generator-usage.md#prerequisites).

For the local-build workflow, all generator options, the file-collection
details, and package-authoring instructions, see the
[MSI generator usage guide](/build_tools/packaging/windows/msi-generator-usage.md).

## CI and Release Pipeline

| Step    | Where                                                                                                             | What it does                                                                                                                                                       |
| ------- | ----------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Build   | [`multi_arch_build_native_windows_packages.yml`](/.github/workflows/multi_arch_build_native_windows_packages.yml) | Fetches a run's Windows `lib` artifacts, pulls the `rocm-systems` DVC files, generates the `.wxs`, runs `wix build -arch x64`.                                     |
| Upload  | [`upload_package_repo.py`](/build_tools/packaging/windows/upload_package_repo.py)                                 | Uploads the `.msi` files to the run's artifacts-bucket prefix `{run_id}-windows/packages/msi/` (see [workflow_outputs.md](/docs/development/workflow_outputs.md)). |
| Publish | [`publish_rocm_to_release_buckets.py`](/build_tools/github_actions/publish_rocm_to_release_buckets.py)            | Copies the `.msi` files to `rocm/core/windows-installers/win11/` in the release repository (see below).                                                            |
| Test    | [`test_native_windows_packages_install.yml`](/.github/workflows/test_native_windows_packages_install.yml)         | Downloads a run's MSIs, installs, verifies, and uninstalls them, in both the default and `LEGACY_SYSTEM32_INSTALL=1` modes.                                        |

The build workflow is called from:

- **Multi-Arch CI** (`multi_arch_ci_windows.yml`): builds and uploads the MSIs as
  run outputs only; nothing is published. Controlled by the `build_native_windows`
  input and the `ci:build-native-windows` / `ci:skip-native-windows` PR labels
  (see [ci_behavior_manipulation.md](/docs/development/ci_behavior_manipulation.md)),
  and skipped automatically when the run does not have a complete artifact set.
- **Releases** (`multi_arch_release_windows.yml`): always builds the MSIs, then
  publishes them together with the tarballs and Python packages, and dispatches
  the install test against the build.

Which packages CI and release build is set by the comma-separated `packages`
input in `multi_arch_ci_windows.yml` and `multi_arch_release_windows.yml` (the
release lists it twice: for the build job and for the install-test dispatch);
today that is only `runtime`. Every other step works from the package table or
the `.msi` files present, so adding a package to CI and release means editing
those lists only; see
[Adding a New Package](/build_tools/packaging/windows/msi-generator-usage.md#adding-a-new-package).
The `ProductVersion`
and the human-facing ROCm version are computed once by
`build_tools/compute_rocm_package_version.py` during setup and passed to the build
workflow as `msi_version` and `rocm_version`.

Published locations (per
[RFC0012](/docs/rfcs/RFC0012-Repo-Structure.md)):

| Release type | Location                                                                           |
| ------------ | ---------------------------------------------------------------------------------- |
| Nightly      | `https://nightly.repo.amd.com/rocm/core/windows-installers/win11/<date>-<run-id>/` |
| Development  | `https://dev.repo.amd.com/rocm/core/windows-installers/win11/<date>-<run-id>/`     |
| Prerelease   | `https://rc.repo.amd.com/rocm/core/windows-installers/win11/`                      |

Stable releases are not published yet: promotion from prerelease
(`build_tools/packaging/promote_packages.py`) does not handle `.msi` files.

### Testing an MSI from a build run

The install test can be run against any build run's MSIs, either by dispatching
`test_native_windows_packages_install.yml` (works from forks, since the download
is anonymous) or locally from an elevated prompt:

```bat
python build_tools\packaging\windows\download_msi_packages.py ^
    --artifact-run-id <run-id> --release-type ci ^
    --rocm-version <rocm-version> --packages <packages> --dest-dir msis

python build_tools\packaging\windows\native_windows_package_install_test.py ^
    --rocm-version <rocm-version> --packages <packages> --msi-dir msis

python build_tools\packaging\windows\native_windows_package_uninstall_test.py ^
    --rocm-version <rocm-version> --packages <packages>
```

`<packages>` is a comma-separated list of the packages the run built (for
example `runtime`); all three scripts default to `runtime` when it is omitted.
`<run-id>` is the run that built the MSIs and `<rocm-version>` is the exact ROCm
version they were built with (for example `10.3.0.dev0+<sha>` for a CI run),
since it determines the MSI filename. Pass `--legacy-system32` to the install
and uninstall tests to cover the `LEGACY_SYSTEM32_INSTALL=1` mode.

## Using Packages

```bat
:: Silent install to the default location
msiexec /i amdrocm-<package>-<version>.msi /qn

:: Silent uninstall
msiexec /x amdrocm-<package>-<version>.msi /qn
```

Each package is installed, upgraded, and uninstalled independently. Packages of
the same ROCm version share the install directory and the discovery key; a file
carried by several packages stays until the last of them is uninstalled.

A default installation adds `InstallDir\bin` to the machine `PATH` (removed on
uninstall) so ROCm DLLs are discoverable without manual configuration. For
install/upgrade/uninstall/troubleshooting details, install-location overrides,
and the long-path and legacy-System32 options, see the
[Windows installer README](/build_tools/packaging/windows/README.md).

## Implementation Status

The generator, the CI and release build, publishing to the nightly, development,
and prerelease repositories, and the install test are in place. Remaining work,
tracked in [#1987](https://github.com/ROCm/TheRock/issues/1987):

- **Code signing** — neither the MSIs nor the DLLs they contain are signed yet.
- **Stable release promotion** — `promote_packages.py` has no `.msi` handling.
- **More packages** — only `runtime` is built by CI and release. The `core`
  package is defined, but because only the `lib` component is collected it
  currently adds just `OpenCL.dll` to the `runtime` payload (minus
  `amd_comgr.dll`); its other artifacts contribute nothing yet.
- **`dep:Requires` declarations** — inter-package dependencies (e.g. a `-dev`
  package depending on a runtime package) are not yet declared.
- **Upgrade code finalization** — the per-package base GUIDs are placeholders
  that must be replaced with random UUIDs before the first stable release, and
  never changed afterward.
- **RFC alignment** — the generator follows the in-review Windows packaging RFC
  ([#3973](https://github.com/ROCm/TheRock/pull/3973)) for the discovery key;
  install paths and other requirements will be reconciled once it lands.
- **GUI installer** — the MSIs have no UI; a graphical installer on top of them
  is planned.
