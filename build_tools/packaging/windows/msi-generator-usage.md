# generate_msi_wxs.py — Usage Guide

`build_tools/packaging/windows/generate_msi_wxs.py` reads the
`artifact_manifest.txt` of each extracted artifact to determine which files each
MSI should include, then produces a WiX v4 `.wxs` source file. The manifests are
written by the build system from the `artifact-{name}.toml` descriptors, so the
MSI file lists automatically track the build system's own packaging rules with
no separate manifest to maintain.

## Prerequisites

| Requirement                               | Notes                                                                     |
| ----------------------------------------- | ------------------------------------------------------------------------- |
| Python 3.11+                              | `pip install -r requirements.txt` from repo root                          |
| [WiX Toolset v4](https://wixtoolset.org/) | `dotnet tool install --global wix --version "4.*"`                        |
| Windows artifacts                         | A CI run id, already-extracted artifacts, or a local build's `artifacts/` |
| `rocm-systems` DVC files                  | Needed by packages that ship driver-supplied legacy DLLs (see below)      |

A package's `legacy_system32_dlls` may name DLLs that are not build outputs but
are supplied by the AMD driver; today the `runtime` package lists two,
`amdhip64_6.dll` and `amd_comgr_2.dll`. Such DLLs are tracked with DVC under
`rocm-systems/shared/amdgpu-windows-interop/legacy/`, and the generator fails if
one is missing. Materialize them with:

```bat
git submodule update --init --depth 1 rocm-systems
python build_tools\fetch_dvc_artifacts.py pull rocm-systems
```

Use WiX v4: v7 requires accepting the OSMF EULA on every command (error
WIX7015), which fails unattended builds.

## Quick Start

The examples generate the packages named by `--packages` (here `runtime` and
`core`; run `--list` for every defined package) into `msi-out\` and compile
each one. Pass `--package <name>` instead to generate a single package.

### From a CI run (recommended)

```bat
:: Generate the WiX sources from a CI run's artifacts. Artifacts are fetched
:: once via build_tools\artifact_manager.py; the S3 bucket is resolved from the
:: run id and public artifacts need no credentials. For a nightly run, set
:: RELEASE_TYPE=nightly first so the nightly artifacts bucket is used.
python build_tools\packaging\windows\generate_msi_wxs.py ^
    --packages runtime,core ^
    --run-id <run-id> ^
    --output-dir msi-out

:: Compile each .wxs to an MSI of the same name (x64: System64Folder ->
:: C:\Windows\System32)
for %f in (msi-out\*.wxs) do wix build "%f" -arch x64 -o "%~dpnf.msi"
```

### From a local build

```bat
:: Produce the artifact directories, then generate from build\artifacts\
ninja -C build artifacts
python build_tools\packaging\windows\generate_msi_wxs.py ^
    --packages runtime,core ^
    --output-dir msi-out

for %f in (msi-out\*.wxs) do wix build "%f" -arch x64 -o "%~dpnf.msi"
```

This produces `msi-out\amdrocm-runtime-10.4.0.msi`, `msi-out\amdrocm-core-10.4.0.msi`,
and so on. Without `--package-version` / `--display-version`, both versions
default to `rocm-version` in `version.json` (`10.4.0` here). CI passes the dated
`ProductVersion` and the full ROCm version instead; see [Versions](#versions).
(In a batch file, write `%%f` and `%%~dpnf` instead of `%f` and `%~dpnf`.)

## Available Packages

```bat
python build_tools\packaging\windows\generate_msi_wxs.py --list
```

| Package   | Output stem       | Artifacts                                                                               | Installed today                                                                   |
| --------- | ----------------- | --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `runtime` | `amdrocm-runtime` | `core-hip`, `core-kpack`, `amd-llvm` (`amd_comgr.dll` only)                             | HIP runtime and HIPRTC DLLs, `amd_comgr.dll`, `rocm_kpack.dll`, HIP version files |
| `core`    | `amdrocm-core`    | `core-runtime`, `core-hip`, `core-kpack`, `core-hipinfo`, `core-amdsmi`, `core-ocl-icd` | As `runtime`, without `amd_comgr.dll`, plus `OpenCL.dll`                          |

Only the `lib` component of each artifact is collected (see
[How File Collection Works](#how-file-collection-works)), so artifacts with no
`lib` files on Windows contribute nothing yet. CI and release build the
packages named in their workflows' `packages` inputs (see
[Adding a New Package](#adding-a-new-package)); today that is only `runtime`.

Generated files are named `<output stem>-<version>.wxs`, and the MSI compiled
from each takes the same stem. `<version>` is the `--display-version` value, so
for the `runtime` package a release produces `amdrocm-runtime-10.3.0.wxs`, a release candidate
`amdrocm-runtime-10.3.0rc1.wxs`, and a nightly `amdrocm-runtime-10.3.0a20261202.wxs`.
A developer version such as `10.3.0.dev0+57fb8b55d6ed…` becomes
`amdrocm-runtime-10.3.0.dev-57fb8b55.wxs`: the `+<git-sha>` tag is replaced by
`-<short-sha>` because `+` is unsafe in `msiexec` paths.

## Options

### Package selection

| Flag                       | Description                                                                                                                  |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `--package NAME`           | Package to generate. Use `--list` to see options.                                                                            |
| `--packages NAME[,NAME..]` | Comma-separated packages to generate in one run; artifacts are fetched once. Needs `--output-dir` for more than one package. |
| `--list`                   | Print available package names and descriptions, then exit.                                                                   |

Exactly one of `--package` and `--packages` is required.

### Artifact source

The first of these that is set wins: `--artifact-dir`, then `--run-id`, then
`--build-root`.

| Flag                         | Default                       | Description                                                                                                                                                 |
| ---------------------------- | ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--artifact-dir PATH`        | *(none)*                      | Directory of already-extracted artifacts (`{name}_{component}_{family}/` subdirectories). Nothing is fetched. CI fetches in a separate step and uses this.  |
| `--run-id RUN_ID`            | *(none)*                      | GitHub Actions run id to fetch artifacts from (via `artifact_manager.py`). The S3 bucket is resolved from the run id; public artifacts need no credentials. |
| `--run-github-repo O/R`      | `ROCm/TheRock`                | Repository that owns `--run-id` (for runs from other repositories or forks).                                                                                |
| `--artifacts-cache-dir PATH` | `<script-dir>/artifact-cache` | Cache directory for downloaded and extracted artifacts. Reuse across runs to avoid re-downloading.                                                          |
| `--build-root PATH`          | `build/`                      | CMake build directory; artifacts are read from `<build-root>/artifacts/` (populated by `ninja artifacts`).                                                  |
| `--repo-root PATH`           | the repository root           | Used to locate the `rocm-systems` checkout holding the driver-supplied DLLs.                                                                                |

### Output

| Flag               | Default                                    | Description                                                                             |
| ------------------ | ------------------------------------------ | --------------------------------------------------------------------------------------- |
| `--output PATH`    | `<script-dir>/<output-stem>-<version>.wxs` | Destination path for the generated `.wxs` file (single package only).                   |
| `--output-dir DIR` | *(none)*                                   | Directory to write `<output-stem>-<version>.wxs` files into; required for `--packages`. |

### Versions

| Flag                        | Default             | Description                                                                                                                                  |
| --------------------------- | ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `--package-version VERSION` | From `version.json` | The numeric MSI `ProductVersion`. CI passes `major.minor.<days-since-2016-04-01>.0` from `compute_rocm_package_version.py`.                  |
| `--display-version VERSION` | From `version.json` | The ROCm version (e.g. `10.3.0rc1`, `10.3.0.dev0+<sha>`). Names the output file; only its `X.Y.Z` release segment is written inside the MSI. |

See
[versioning.md](/docs/packaging/versioning.md#native-windows-package-versions)
for how the two versions are used.

### Install location

The default install path is assembled as:

```
[install-root] \ [product-dir] \ [version-dir] \ core-<major>.<minor> \
```

For example: `C:\Program Files\AMD\ROCm\core-10.4\`. The last segment comes from
the package's `install_subdir`; both current packages use `core-{major}.{minor}`
and therefore share one directory per ROCm `major.minor`.

| Flag                  | Default                | Description                                                                                                         |
| --------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `--install-root ROOT` | `ProgramFiles64Folder` | Root of the install tree. Accepts a Windows Installer standard-directory token or an absolute path (e.g. `C:\AMD`). |
| `--product-dir NAME`  | `AMD`                  | First subdirectory under `--install-root`.                                                                          |
| `--version-dir NAME`  | `ROCm`                 | Second subdirectory under `--product-dir`.                                                                          |

**Standard-directory tokens** resolve at install time on the target machine:

| Token                              | Resolves to                                          |
| ---------------------------------- | ---------------------------------------------------- |
| `ProgramFiles64Folder` *(default)* | `C:\Program Files\` (64-bit; correct for x64 ROCm)   |
| `ProgramFilesFolder`               | `C:\Program Files (x86)\` (32-bit; not for x64 ROCm) |

**Absolute paths** (e.g. `C:\AMD`) bake a fixed default into the MSI.

Only the default `ProgramFiles64Folder` root gets a machine `PATH` entry. Any
other root may be user-writable, and a user-writable directory on the machine
`PATH` is a binary-planting risk, so the entry is omitted; consumers locate ROCm
through the SDK-discovery registry key instead.

## How File Collection Works

For each package, the generator:

1. Resolves a directory of extracted artifacts (`--artifact-dir`, a fetch for
   `--run-id`, or `<build-root>/artifacts/`). When fetching, only the generic
   (host) Windows artifacts of the `lib` component are downloaded.
1. Uses `ArtifactCatalog` to read each artifact's `artifact_manifest.txt`,
   keeping only the package's artifacts and the `lib` component. On Windows the
   runtime DLLs are classified as `lib`; the `run` component also carries
   developer tools, so it is not packaged.
1. Applies `per_artifact_includes` globs to the artifacts that have them (for
   example, only `bin/amd_comgr.dll` from `amd-llvm`).
1. Resolves each `legacy_system32_dlls` name, first among the extracted
   artifacts and then in the `rocm-systems` DVC checkout. A missing DLL is a
   fatal error.

Files are installed relative to their artifact's stage directory, so `bin/`,
`lib/`, and `share/` are direct children of `InstallDir`, regardless of the
`basedir` path in the build tree. When two artifacts provide the same relative
path, the first one found is used.

## MSI Install Options

```bat
:: Silent install to default location
msiexec /i amdrocm-<package>-<version>.msi /qn

:: Override install directory at install time
msiexec /i amdrocm-<package>-<version>.msi /qn INSTALLFOLDER="C:\MyROCm"

:: Leave Windows long-path support untouched (it is enabled by default)
msiexec /i amdrocm-<package>-<version>.msi /qn ENABLE_LONG_PATHS=0

:: Also install the package's legacy DLLs into System32 (packages that declare
:: legacy_system32_dlls only; otherwise it has no effect)
msiexec /i amdrocm-<package>-<version>.msi /qn LEGACY_SYSTEM32_INSTALL=1

:: Silent install with a log file
msiexec /i amdrocm-<package>-<version>.msi /qn /l*v "%TEMP%\rocm-install.log"
```

Every package accepts the same properties. See the
[Windows installer README](README.md) for what each option does.

## Registry Entries

| Key                                                | Name               | Value        | Condition                                                                      |
| -------------------------------------------------- | ------------------ | ------------ | ------------------------------------------------------------------------------ |
| `HKLM\Software\AMD\ROCm\<X.Y>`                     | `InstallDir`       | Install path | Always (shared by all packages at `<X.Y>`; removed with the last one)          |
| `HKLM\Software\AMD\ROCm\<X.Y>`                     | `Version`          | `X.Y.Z`      | Always                                                                         |
| `HKLM\SYSTEM\CurrentControlSet\Control\FileSystem` | `LongPathsEnabled` | `1`          | Unless `ENABLE_LONG_PATHS=0` or it was already `1` (then it is left untouched) |
| `HKLM\Software\AMD\ROCm\LegacyCleanup`             | `Performed`        | `1`          | Packages with legacy System32 DLLs, unless `LEGACY_SYSTEM32_INSTALL=1`         |

All values are written in the 64-bit registry view. Standard MSI uninstall
entries are also written under
`HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\{ProductCode}`,
including `InstallLocation` and a `Comments` value of
`ROCm <X.Y.Z> (build <ProductVersion>)`.

## Upgrade Policy

The `UpgradeCode` is derived per ROCm `major.minor`, so the policy applies
within one `major.minor` line:

| Scenario                               | Behaviour                                                 |
| -------------------------------------- | --------------------------------------------------------- |
| No prior installation                  | Installs normally                                         |
| Older build present                    | Old build removed automatically, new build installs       |
| Same `ProductVersion`, different build | Replaces the installed build (`AllowSameVersionUpgrades`) |
| Newer build present                    | Blocked with an error message                             |
| Different `major.minor` present        | Installs side by side                                     |

## Adding a New Package

Packages are defined in one place, the `PACKAGES` dict in
`generate_msi_wxs.py`. The generator, `upload_package_repo.py`,
`download_msi_packages.py`, the install and uninstall tests, and the release
publish step all work from that table or from the `*.msi` files present, so
none of them needs changing for a new package.

1. Add an entry to `PACKAGES`:

   ```python
   "my-package": PackageDef(
       description="One-line description for --list",
       product_name="AMD ROCm My Package",
       artifacts=["artifact-name-1", "artifact-name-2"],
       output_stem="amdrocm-my-package",
       install_subdir="core-{major}.{minor}",
       upgrade_code="<new unique GUID>",        # never reuse or change it
       feature_id="MyPackage",
       feature_title="AMD ROCm My Package",
       # Optional:
       # per_artifact_includes={"artifact-name-2": ["bin/only_this.dll"]},
       # legacy_system32_dlls=["some.dll"],
   ),
   ```

   Each package must have a unique `upgrade_code` GUID, `feature_id`,
   `product_name`, and `output_stem`. `upgrade_code` is a base namespace from
   which the per-`major.minor` `UpgradeCode` is derived, so it must never change
   once a package has shipped. The install and uninstall tests find an installed
   package by its `product_name`.

   Keep `install_subdir="core-{major}.{minor}"` so the package shares the
   install directory with the other packages. Each file's component GUID is
   derived from its path relative to the install directory, which is what lets
   packages that carry the same file share it; two packages installing the same
   relative path into different directories would reuse one GUID for two
   locations, which Windows Installer does not support.

1. Confirm the package's artifacts have `lib` files on Windows (see
   [How File Collection Works](#how-file-collection-works)), for example by
   generating it from a recent CI run and checking the printed file list.

1. To build, publish, and test it in CI and releases, add its name to the
   comma-separated `packages` lists in:

   - `.github/workflows/multi_arch_ci_windows.yml` (`build_native_msi_packages`);
   - `.github/workflows/multi_arch_release_windows.yml`, in both the
     `build_native_msi_packages` job and the `packages` input of the
     `trigger_test_native_windows_install` dispatch, so the release tests every
     package it publishes.

## Running the Tests

```bat
python -m pytest build_tools\packaging\windows\tests -v
```
